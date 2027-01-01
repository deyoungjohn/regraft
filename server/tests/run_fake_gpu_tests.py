#!/usr/bin/env python3
"""Repeatable end-to-end test suite for regraft-server using server/tests/fake_cuda.c.

Tests:
  1. 10-session address test (test_address.py)
  2. All protocol messages (HELLO/WELCOME, LOAD, SET, PUT, COPY, RUN, GET, GET DIGEST, CHECKPOINT, SYNC)
  3. Bad PTX (.global -> non-fatal UNSUPPORTED_PTX) and CUDA load error (non-fatal)
  4. 1 MiB PUT behind a >10 s kernel queue with ALIVE heartbeats (no silence > 2 s)
  5. Half-frame mid-queue: ALIVE keeps arriving before the second half of the frame is sent
  6. Faulting kernel followed by LOAD -> fatal CUDA error 700 (not harmless load error), sticky on later calls
  7f. Clients without a secret hold no session and no GPU, and cannot keep real clients out, idle or in a flood
  7g. A wrong GPU address is tried again up to 5 times, and what the client sent after HELLO survives that
  7h. Killing the parent, the child or the session's process during GPU setup ends the connection at once
  7i. A session holds at most 4,096 modules and 256 MiB of PTX; one more fails as out of memory, and it goes on
  7j. 10,000 operations behind a slow kernel: the server stops reading, keeps saying ALIVE, and then runs them all
  7k. A server with a secrets file or key that others can read does not start
  7l. A first frame longer than HELLO is refused at its header, before the server takes in its payload
  7m. Module IDs must count up: a lower or repeated one is a BAD_ARGUMENT, also after a failed load
  7n. 300 connections without TLS add at most 10 lines to the server's log
  7o. The process that runs a client's GPU code holds no client's secret in memory, not even that client's
  7p. A server whose log cannot be written starts and serves clients
  7q. setup.sh leaves no second copy of a secret on the server, even if its last step fails
  7. Wrong secret (BAD_SECRET), child kill, parent kill (PR_SET_PDEATHSIG)
  8. (--long) 66 kernels of 1 s each followed by SYNC -> stays open past 60 s and completes

Usage:
    cargo build -p regraft-server
    python3 server/tests/run_fake_gpu_tests.py [--long]
"""

import argparse
import hashlib
import os
import signal
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

ARENA_BASE = 0x300000000000
ARENA_LEN = 256 * 1024 * 1024
SEQ_UNKNOWN = 0xFFFFFFFFFFFFFFFF
SECRET_HEX = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
WRONG_SECRET_HEX = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"


def is_pid_alive(pid: int) -> bool:
    """Return False if pid does not exist or is a zombie ('Z') / dead ('X')."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        state = stat.rsplit(")", 1)[1].split()[0]
        return state not in ("Z", "X")
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False


class Client:
    def __init__(self, port: int, ca_path: str):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.maximum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_verify_locations(cafile=ca_path)
        raw = socket.create_connection(("127.0.0.1", port), timeout=10)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.tls = ctx.wrap_socket(raw, server_hostname="regraft-server")
        self.tls.settimeout(10)
        self.seq = 0
        self.chain = 0

    def build_frame(self, kind: int, payload: bytes = b"") -> tuple[bytes, int, int]:
        seq = self.seq
        hdr = struct.pack("<IHHQII", len(payload), kind, 0, seq, 0, 0)
        frame = hdr + payload
        self.chain = zlib.crc32(frame, self.chain) & 0xFFFFFFFF
        self.seq += 1
        return frame, seq, self.chain

    def send(self, kind: int, payload: bytes = b"") -> tuple[int, int]:
        frame, seq, ch = self.build_frame(kind, payload)
        self.tls.sendall(frame)
        return seq, ch

    def recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.tls.recv(n - len(buf))
            if not chunk:
                raise EOFError("unexpected EOF")
            buf.extend(chunk)
        return bytes(buf)

    def recv_frame(self) -> tuple[int, int, int, bytes]:
        hdr = self.recv_exact(24)
        length, kind, r1, seq, chain, r2 = struct.unpack("<IHHQII", hdr)
        assert r1 == 0 and r2 == 0, f"non-zero reserved fields: {r1}, {r2}"
        payload = self.recv_exact(length) if length else b""
        return kind, seq, chain, payload

    def recv_reply(self, expect_seq: int, expect_chain: int) -> tuple[int, bytes, int, float]:
        alives = 0
        last_rx = time.monotonic()
        max_gap = 0.0
        while True:
            kind, seq, chain, payload = self.recv_frame()
            now = time.monotonic()
            max_gap = max(max_gap, now - last_rx)
            last_rx = now
            if kind == 0x8E:
                assert chain == 0, f"ALIVE chain must be 0, got {chain:#x}"
                alives += 1
                continue
            assert seq == expect_seq, f"seq mismatch {seq} != {expect_seq}"
            assert chain == expect_chain, f"chain mismatch {chain:#x} != {expect_chain:#x}"
            return kind, payload, alives, max_gap

    def close(self) -> None:
        self.tls.close()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def setup_tls_and_driver(tmp: Path, repo_root: Path) -> tuple[Path, Path, Path, Path, Path]:
    fake_c = repo_root / "server" / "tests" / "fake_cuda.c"
    libcuda = tmp / "libcuda.so.1"
    libnvml = tmp / "libnvidia-ml.so.1"
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-O2", "-pthread", str(fake_c), "-o", str(libcuda)],
        check=True,
    )
    os.symlink(libcuda, libnvml)

    ca_key, ca_pem = tmp / "ca.key", tmp / "ca.pem"
    srv_key, srv_csr, srv_pem = tmp / "server.key", tmp / "server.csr", tmp / "server.pem"
    ext_cnf = tmp / "ext.cnf"
    ext_cnf.write_text("subjectAltName=DNS:regraft-server\n", encoding="utf-8")
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(ca_key), "-out", str(ca_pem), "-days", "1", "-subj", "/CN=Regraft Test CA"],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["openssl", "req", "-newkey", "rsa:2048", "-nodes", "-keyout", str(srv_key), "-out", str(srv_csr), "-subj", "/CN=regraft-server"],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["openssl", "x509", "-req", "-in", str(srv_csr), "-CA", str(ca_pem), "-CAkey", str(ca_key), "-CAcreateserial", "-out", str(srv_pem), "-days", "1", "-extfile", str(ext_cnf)],
        check=True,
        stderr=subprocess.DEVNULL,
    )

    secrets = tmp / "secrets.txt"
    secrets.write_text(SECRET_HEX + "\n", encoding="utf-8")
    secrets.chmod(0o600)  # the server refuses a file that others can read
    srv_key.chmod(0o600)
    wrong_secret = tmp / "wrong_secret.txt"
    wrong_secret.write_text(WRONG_SECRET_HEX + "\n", encoding="utf-8")
    return ca_pem, srv_pem, srv_key, secrets, wrong_secret


def start_server(bin_path: Path, lib_dir: Path, port: int, cert: Path, key: Path, secrets: Path, out_path: Path, err_path: Path, **mock):
    env = os.environ.copy() | mock
    env["LD_LIBRARY_PATH"] = str(lib_dir)
    out_f = open(out_path, "w", encoding="utf-8")
    err_f = open(err_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(bin_path), "--listen", f"127.0.0.1:{port}", "--cert", str(cert), "--key", str(key), "--secrets", str(secrets)],
        env=env,
        stdout=out_f,
        stderr=err_f,
    )
    time.sleep(0.25)
    return proc, out_f, err_f


def hello(secret: bytes) -> bytes:
    return struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, secret, ARENA_BASE, ARENA_LEN)


def open_session(port: int, ca_pem: str, secret: bytes) -> tuple[Client, int, bytes]:
    c = Client(port, ca_pem)
    kind, payload, _, _ = c.recv_reply(*c.send(0x01, hello(secret)))
    return c, kind, payload


def descendants(pid: int) -> list[int]:
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout
    return [p for child in map(int, out.split()) for p in (child, *descendants(child))]


def wait_until(what: str, condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"not within {seconds} s: {what}"
        time.sleep(0.02)


def has_cuda(pid: int) -> bool:
    try:
        return "libcuda" in Path(f"/proc/{pid}/maps").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False


def strangers_cannot_keep_clients_out(server: int, port: int, ca_pem: str, secret: bytes) -> None:
    def welcomed() -> float:
        start = time.monotonic()
        c, kind, _ = open_session(port, ca_pem, secret)
        assert kind == 0x81, f"expected WELCOME, got {kind:#x}"
        c.close()
        return time.monotonic() - start

    wait_until("earlier sessions end", lambda: not descendants(server))
    idle = [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(200)]
    wait_until("only 64 are left", lambda: len(descendants(server)) == 64)
    assert not any(map(has_cuda, descendants(server))), "a stranger's process loaded CUDA"
    slowest = max(welcomed() for _ in range(5))
    for sock in idle:
        sock.close()
    wait_until("their children end", lambda: not descendants(server))
    print(f"PASS 7f: 200 idle strangers leave 64 children without CUDA, a client gets WELCOME in {slowest:.2f} s")

    # All sessions taken by clients with the secret. The next one is told so.
    clients = [open_session(port, ca_pem, secret) for _ in range(9)]
    codes = [struct.unpack_from("<I", p, 12)[0] for _, kind, p in clients if kind == 0x8F]
    assert codes == [6], f"expected one BUSY, got {codes}"
    for c, _, _ in clients:
        c.close()
    wait_until("the sessions end", lambda: not descendants(server))

    # A flood in processes of its own, from another address and then from the client's own.
    flood = """
import socket, sys, time
held, count, end = [], 0, time.monotonic() + 6
while time.monotonic() < end:
    try:
        held.append(socket.create_connection(("127.0.0.1", int(sys.argv[1])), 1, (sys.argv[2], 0)))
        count += 1
    except OSError:
        pass
    if len(held) > 300:
        held.pop(0).close()
print(count)
"""
    for source in ("127.0.0.2", "127.0.0.1"):
        attacker = subprocess.Popen([sys.executable, "-c", flood, str(port), source], stdout=subprocess.PIPE, text=True)
        time.sleep(1)
        took, failed = [], 0
        while attacker.poll() is None and len(took) + failed < 10:
            try:
                took.append(welcomed())
            except (OSError, EOFError):
                failed += 1
        most = len(descendants(server))
        count = int(attacker.communicate()[0])
        line = f"flood of {count // 6}/s from {source}: {len(took)} of {len(took) + failed} clients got WELCOME"
        assert took and most <= 140, f"{line}, {most} children"
        assert source == "127.0.0.1" or not failed, line
        print(f"PASS 7f: {line}, slowest {max(took):.2f} s, {most} children")
        wait_until("its children end", lambda: not descendants(server), 15)


def wrong_addresses_are_tried_again(bin_path, tmp, ca_pem, cert, key, secrets, secret) -> None:
    left = tmp / "wrong_addresses"
    port = find_free_port()
    log = tmp / "retry.err"
    proc, *files = start_server(
        bin_path, tmp, port, cert, key, secrets, tmp / "retry.out", log, MOCK_WRONG_ADDR_FILE=str(left)
    )
    try:
        for wrong in (0, 1, 4, 5):
            left.write_text(f"{wrong}\n")
            c = Client(port, ca_pem)
            first, seq, chain = c.build_frame(0x01, hello(secret))
            second, seq2, chain2 = c.build_frame(0x09)
            c.tls.sendall(first + second)  # SYNC arrives together with HELLO, before the processes are forked
            kind, payload, _, _ = c.recv_reply(seq, chain)
            if wrong == 5:
                assert kind == 0x8F and struct.unpack_from("<I", payload, 12)[0] == 4, "expected NO_ADDRESS"
            else:
                assert kind == 0x81
                assert c.recv_reply(seq2, chain2)[0] == 0x89, "the SYNC sent with HELLO was lost"
                assert log.read_text().rstrip().endswith(f"tries {wrong + 1}")
            c.close()
        print("PASS 7g: Wrong GPU address 0, 1 and 4 times -> WELCOME and early SYNC answered, 5 times -> NO_ADDRESS")
    finally:
        proc.kill()
        proc.wait()
        for f in files:
            f.close()


def kills_during_setup(bin_path, tmp, ca_pem, cert, key, secrets, secret) -> None:
    for victim in ("session", "child", "parent"):
        port = find_free_port()
        proc, *files = start_server(
            bin_path, tmp, port, cert, key, secrets, tmp / "k.out", tmp / "k.err", MOCK_SETUP_MS="3000"
        )
        try:
            c = Client(port, ca_pem)
            c.send(0x01, hello(secret))
            wait_until("setup begins", lambda: any(map(has_cuda, descendants(proc.pid))))
            child, session = descendants(proc.pid)
            os.kill({"session": session, "child": child, "parent": proc.pid}[victim], signal.SIGKILL)
            start = time.monotonic()
            try:
                c.recv_exact(1)
                raise AssertionError("the server answered")
            except (OSError, EOFError):
                took = time.monotonic() - start
            assert took < 0.5, f"{took:.2f} s until the connection ended after killing the {victim}"
            if victim == "parent":
                proc.wait()
            wait_until("all its processes end", lambda: not is_pid_alive(child) and not is_pid_alive(session))
        finally:
            proc.kill()
            proc.wait()
            for f in files:
                f.close()
    print("PASS 7h: Killing the session, the child or the parent during GPU setup ends the connection at once")


def load(c: Client, module: int, ptx: bytes) -> tuple[int, bytes]:
    kind, payload, _, _ = c.recv_reply(*c.send(0x02, struct.pack("<I", module) + ptx))
    return kind, payload


def unread(port: int) -> int:
    """Bytes that the server on `port` has not read. Linux keeps them on both ends: some still wait at the client."""
    rows = [line.split() for line in Path("/proc/net/tcp").read_text().splitlines()[1:]]
    at = f":{port:04X}"
    received = sum(int(r[4].split(":")[1], 16) for r in rows if r[1].endswith(at) and r[3] == "01")
    unsent = sum(int(r[4].split(":")[0], 16) for r in rows if r[2].endswith(at) and r[3] == "01")
    return received + unsent


def sessions_have_limits(port: int, ca_pem: str, secret: bytes) -> None:
    ptx = b".version 8.0\n.visible .entry alpha_add(.param .u64 .ptr .global a){}\n"

    def refused(answer: tuple[int, bytes]) -> bool:
        return answer[0] == 0x8F and struct.unpack_from("<QHHI", answer[1], 0)[1:] == (1, 0, 2)

    c, _, _ = open_session(port, ca_pem, secret)
    for module in range(1, 4097):
        assert load(c, module, ptx)[0] == 0x82, f"module {module}"
    assert refused(load(c, 4097, ptx))
    c.send(0x03, struct.pack("<QQII", ARENA_BASE, 1, 10, 4))
    c.send(0x06, struct.pack("<II3I3III", 4096, 0, 1, 1, 1, 1, 1, 1, 0, 16) + struct.pack("<QII", ARENA_BASE, 5, 1))
    seq, chain = c.send(0x07, struct.pack("<QQII", ARENA_BASE, 4, 0, 0))
    assert c.recv_reply(seq, chain)[1][8:] == struct.pack("<I", 15)
    c.recv_reply(seq, chain)
    c.close()

    c, _, _ = open_session(port, ca_pem, secret)
    big = ptx + b"/" * ((16 << 20) - len(ptx))
    for module in range(1, 17):
        assert load(c, module, big)[0] == 0x82, f"16 MiB module {module}"
    assert refused(load(c, 17, ptx))
    c.close()
    print("PASS 7i: Module 4,097, and PTX over 256 MiB, fail as out of memory, and the session goes on")

    c, _, _ = open_session(port, ca_pem, secret)
    assert load(c, 1, ptx)[0] == 0x82
    c.send(0x03, struct.pack("<QQII", ARENA_BASE, 1, 0, 4))
    c.send(0x06, struct.pack("<II3I3III", 1, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 4000))
    for _ in range(10_000):
        c.send(0x06, struct.pack("<II3I3III", 1, 0, 1, 1, 1, 1, 1, 1, 0, 16) + struct.pack("<QII", ARENA_BASE, 1, 1))
    seq, chain = c.send(0x07, struct.pack("<QQII", ARENA_BASE, 4, 0, 0))
    time.sleep(1)
    assert unread(port) > 100_000, f"the server left only {unread(port)} bytes unread"
    kind, payload, alives, gap = c.recv_reply(seq, chain)
    assert (kind, payload[8:]) == (0x87, struct.pack("<I", 10_000)), f"{kind:#x} {payload[:64]!r}"
    assert alives >= 2 and gap < 2.0, f"alives={alives} gap={gap:.2f}"
    c.recv_reply(seq, chain)
    c.close()
    print(f"PASS 7j: 10,000 operations behind a 4 s kernel all ran (alives={alives}, max_gap={gap:.2f}s)")


def open_files_are_refused(bin_path, tmp, cert, key, secrets) -> None:
    for path in (secrets, key):
        path.chmod(0o644)
        err = tmp / "open.err"
        proc, *files = start_server(bin_path, tmp, find_free_port(), cert, key, secrets, tmp / "open.out", err)
        try:
            assert proc.wait(timeout=5) != 0 and "open to other users" in err.read_text()
        finally:
            proc.kill()
            path.chmod(0o600)
            for f in files:
                f.close()
    print("PASS 7k: A server with a secrets file or key that others can read does not start")


def long_first_frames_are_refused(port: int, ca_pem: str) -> None:
    for kind, length in ((0x01, 65), (0x01, 16 << 20), (0x02, 16 << 20)):
        c = Client(port, ca_pem)
        # Only the header. A server that waits for the payload does not answer.
        c.tls.sendall(struct.pack("<IHHQII", length, kind, 0, 0, 0, 0))
        c.tls.settimeout(3)
        answer, _, _, payload = c.recv_frame()
        assert answer == 0x8F and struct.unpack_from("<QHHI", payload, 0) == (SEQ_UNKNOWN, 2, 1, 1), f"{answer:#x}"
        c.close()
    print("PASS 7l: A first frame longer than HELLO -> BAD_FRAME, without waiting for its payload")


def module_ids_count_up(port: int, ca_pem: str, secret: bytes) -> None:
    good = b".version 8.0\n.visible .entry alpha_add(.param .u64 .ptr .global a){}\n"
    bad = b".version 8.0\n.visible .global .u32 g[4];\n"
    # A rebuild leaves out the IDs of failed and unloaded modules, so gaps are fine.
    for ptx, then in ((good, 5), (good, 3), (bad, 5), (bad, 3), (good, 0)):
        c, _, _ = open_session(port, ca_pem, secret)
        assert load(c, 2, good)[0] == 0x82
        assert load(c, 5, ptx)[0] == (0x82 if ptx is good else 0x8F)
        kind, payload = load(c, then, good)
        assert kind == 0x8F and struct.unpack_from("<QHHI", payload, 0)[1:] == (2, 1, 8), f"module {then}: {kind:#x}"
        c.close()
    print("PASS 7m: Module IDs 2, 5, then 5, 3 or 0 -> BAD_ARGUMENT, also when loading 5 failed")


def strangers_cannot_fill_the_log(bin_path, tmp, cert, key, secrets) -> None:
    port, err = find_free_port(), tmp / "strangers.err"
    proc, *files = start_server(bin_path, tmp, port, cert, key, secrets, tmp / "strangers.out", err)
    try:
        before = len(err.read_text().splitlines())
        for _ in range(300):
            with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
                sock.sendall(b"not TLS\n")
        wait_until("their children end", lambda: not descendants(proc.pid))
        lines = err.read_text().splitlines()[before:]
        assert 1 <= len(lines) <= 10 and all("TLS handshake failed" in line for line in lines), lines[:12]
    finally:
        proc.kill()
        proc.wait()
        for f in files:
            f.close()
    print(f"PASS 7n: 300 connections without TLS -> {len(lines)} lines in the log")


def memory(pid: int) -> bytes:
    """What the process can read, except mappings as large as the arena."""
    found = []
    with open(f"/proc/{pid}/mem", "rb", 0) as mem:
        for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
            span, mode = line.split()[:2]
            start, end = (int(x, 16) for x in span.split("-"))
            if mode[0] == "r" and end - start < ARENA_LEN and "[v" not in line:
                mem.seek(start)
                found.append(mem.read(end - start))
    return b"|".join(found)


def secrets_are_gone(bin_path, tmp, ca_pem, cert, key, secret) -> None:
    others = [os.urandom(32) for _ in range(32)]
    listed = tmp / "many_secrets.txt"
    listed.write_text("\n".join([secret.hex(), *(other.hex() for other in others)]) + "\n")
    listed.chmod(0o600)
    port = find_free_port()
    proc, *files = start_server(bin_path, tmp, port, cert, key, listed, tmp / "many.out", tmp / "many.err")
    try:
        c, kind, _ = open_session(port, ca_pem, secret)
        assert kind == 0x81
        session = next(filter(has_cuda, descendants(proc.pid)))
        held = memory(session)
        left = [i for i, other in enumerate(others) if other in held or other.hex().encode() in held]
        assert not left, f"secrets {left} of 32 other clients are still in the session's memory"
        own = held.count(secret) + held.count(secret.hex().encode())
        assert not own, f"the client's own secret is still in the session's memory, {own} times"
        # The scan does find what the process holds: here, the last thing it received.
        marker = os.urandom(32)
        c.send(0x04, struct.pack("<Q", ARENA_BASE) + marker)
        s, ch = c.send(0x09)
        assert c.recv_reply(s, ch)[0] == 0x89
        assert marker in memory(session), "the scan does not find what the session has just received"
        c.close()
    finally:
        proc.kill()
        proc.wait()
        for f in files:
            f.close()
    print("PASS 7o: Neither the client's secret nor 32 others are in the memory of a session's process")


def a_full_disk_stops_nobody(bin_path, tmp, ca_pem, cert, key, secrets, secret) -> None:
    port, full = find_free_port(), Path("/dev/full")
    proc, *files = start_server(bin_path, tmp, port, cert, key, secrets, full, full)
    try:
        for _ in range(80):
            with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
                sock.sendall(b"not TLS\n")
        c, kind, _ = open_session(port, ca_pem, secret)
        assert kind == 0x81 and c.recv_reply(*c.send(0x09))[0] == 0x89
        c.close()
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()
        for f in files:
            f.close()
    print("PASS 7p: A server whose log is on a full disk starts, and a client gets WELCOME and SYNCED")


def setup_leaves_no_copy_of_a_secret(tmp: Path, repo: Path) -> None:
    """Runs the last step of setup.sh, the GPU address test, which fails here because no server listens."""
    script = (repo / "deploy/gpu-server/setup.sh").read_text()
    last = script[script.index('echo "== GPU address test') :]
    home = tmp / "setup"
    home.mkdir()
    (home / "secrets").write_text(SECRET_HEX + "\n")
    (home / "server.log").write_text("the log\n")
    (home / "ca.pem").write_bytes((tmp / "ca.pem").read_bytes())
    last = last.replace("127.0.0.1:7443", f"127.0.0.1:{find_free_port()}")
    start = 'set -euo pipefail; fail() { echo "setup: $*" >&2; exit 1; }; src=$1; home=$2\n'
    done = subprocess.run(["bash", "-c", start + last, "setup", str(repo), str(home)], capture_output=True, text=True)
    assert done.returncode == 1 and "the GPU address test failed" in done.stderr, done.stderr
    holders = [f.name for f in home.iterdir() if SECRET_HEX in f.read_text()]
    assert holders == ["secrets"], f"after a failed test, these files hold the secret: {holders}"
    print("PASS 7q: setup.sh leaves no second copy of a secret when its last step fails")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true", help="Also run the 66 x 1 s kernel queue (>60 s) test")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    bin_path = repo_root / "target" / "debug" / "regraft-server"
    if not bin_path.exists():
        print(f"error: {bin_path} not found; run `cargo build -p regraft-server` first", file=sys.stderr)
        return 2

    secret = bytes.fromhex(SECRET_HEX)

    with tempfile.TemporaryDirectory(prefix="regraft_fake_gpu_") as td:
        tmp = Path(td)
        ca_pem, srv_pem, srv_key, secrets, wrong_secret = setup_tls_and_driver(tmp, repo_root)
        port = find_free_port()
        out_path, err_path = tmp / "srv.out", tmp / "srv.err"
        proc, out_f, err_f = start_server(bin_path, tmp, port, srv_pem, srv_key, secrets, out_path, err_path)
        try:
            # 1. Address test (10 sessions)
            subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "server" / "scripts" / "test_address.py"),
                    "--server",
                    f"127.0.0.1:{port}",
                    "--ca",
                    str(ca_pem),
                    "--secret-file",
                    str(secrets),
                    "--sessions",
                    "10",
                    "--server-log",
                    str(err_path),
                ],
                check=True,
            )
            print("PASS 1: 10-session address test")

            # 2. Wrong secret
            c = Client(port, str(ca_pem))
            s, ch = c.send(0x01, struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, bytes.fromhex(WRONG_SECRET_HEX), ARENA_BASE, ARENA_LEN))
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F and struct.unpack_from("<QHHI", p, 0)[1:] == (2, 1, 3)
            c.close()
            print("PASS 2: Wrong secret -> BAD_SECRET")

            # 3. Core messages + 1 MiB PUT behind >10 s queue + half-frame ALIVE
            c = Client(port, str(ca_pem))
            s, ch = c.send(0x01, struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, secret, ARENA_BASE, ARENA_LEN))
            k, _, _, _ = c.recv_reply(s, ch)
            assert k == 0x81

            # Bad PTX -> non-fatal UNSUPPORTED_PTX
            s, ch = c.send(0x02, struct.pack("<I", 1) + b".version 8.0\n.visible .global .u32 g[4];\n")
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F and struct.unpack_from("<QHHI", p, 0)[1:] == (2, 0, 7)

            # CUDA load error -> non-fatal CUDA error
            s, ch = c.send(0x02, struct.pack("<I", 2) + b".version 8.0 // TRIGGER_CUDA_LOAD_ERR\n")
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F and struct.unpack_from("<QHHI", p, 0)[1:] == (1, 0, 200)

            # Valid LOAD
            s, ch = c.send(0x02, struct.pack("<I", 3) + b".version 8.0\n.visible .entry alpha_add(.param .u64 .ptr .global a){}\n")
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x82

            # SET, RUN, COPY, GET, DIGEST, CHECKPOINT
            c.send(0x03, struct.pack("<QQII", ARENA_BASE, 16, 10, 4))
            args_bytes = struct.pack("<QII", ARENA_BASE, 5, 16)
            c.send(0x06, struct.pack("<II3I3III", 3, 0, 1, 1, 1, 16, 1, 1, 0, len(args_bytes)) + args_bytes)
            c.send(0x05, struct.pack("<QQQ", ARENA_BASE + 256, ARENA_BASE, 64))
            s, ch = c.send(0x07, struct.pack("<QQII", ARENA_BASE + 256, 64, 0, 0))
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x87 and p[8:] == struct.pack("<16I", *([15] * 16))
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x88
            expected_sha = hashlib.sha256(struct.pack("<16I", *([15] * 16))).digest()
            assert struct.unpack("<Q32s", p) == (64, expected_sha)
            s, ch = c.send(0x07, struct.pack("<QQII", ARENA_BASE + 256, 64, 1, 0))
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x88 and struct.unpack("<Q32s", p) == (64, expected_sha)
            print("PASS 3: LOAD, SET, COPY, RUN, GET, GET(DIGEST)")

            # T1-002 item 3: 1 MiB PUT behind a 12 s kernel queue -> no silence over 2 s!
            for _ in range(12):
                c.send(0x06, struct.pack("<II3I3III", 3, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 1000))
            blob = b"Z" * (1024 * 1024)
            c.send(0x04, struct.pack("<Q", ARENA_BASE) + blob)
            s, ch = c.send(0x09)  # SYNC
            k, _, alives, max_gap = c.recv_reply(s, ch)
            assert k == 0x89, f"expected SYNCED, got {k:#x}"
            assert alives >= 10 and max_gap < 2.0, f"expected >=10 ALIVEs and max_gap < 2s, got alives={alives} max_gap={max_gap:.2f}s"
            # Verify the 1 MiB PUT landed intact via CHECKPOINT
            s, ch = c.send(0x08, struct.pack("<Q", 1024 * 1024))
            k1, p1, _, _ = c.recv_reply(s, ch)
            k2, p2, _, _ = c.recv_reply(s, ch)
            assert k1 == 0x87 and p1[8:] == blob
            assert k2 == 0x88 and struct.unpack("<Q32s", p2) == (1024 * 1024, hashlib.sha256(blob).digest())
            print(f"PASS 4: 1 MiB PUT behind 12 s queue (alives={alives}, max_gap={max_gap:.2f}s) + CHECKPOINT")

            # T1-002 item 6: Half a frame while a 3.5 s kernel is running -> ALIVE still arrives mid-frame!
            c.send(0x06, struct.pack("<II3I3III", 3, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 3500))
            sync_frame, sync_seq, sync_ch = c.build_frame(0x09)
            c.tls.sendall(sync_frame[:10])  # send only first 10 bytes of the 24-byte SYNC header
            # Expect at least 2 ALIVE frames while the remaining 14 bytes have not been sent yet
            mid_alives = 0
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 2.6:
                k, _, ch_a, _ = c.recv_frame()
                assert k == 0x8E and ch_a == 0, f"expected ALIVE mid-frame, got {k:#x}"
                mid_alives += 1
                if mid_alives >= 2:
                    break
            assert mid_alives >= 2, f"expected >=2 ALIVEs during half-frame, got {mid_alives}"
            c.tls.sendall(sync_frame[10:])  # finish the SYNC frame
            k, _, _, _ = c.recv_reply(sync_seq, sync_ch)
            assert k == 0x89
            print(f"PASS 5: Half-frame mid-queue received {mid_alives} ALIVEs before second half, then SYNCED")

            # T1-002 item 2 (--long): 66 kernels of 1 s each, then SYNC -> must stay open past 60 s!
            if args.long:
                t0 = time.monotonic()
                for _ in range(66):
                    c.send(0x06, struct.pack("<II3I3III", 3, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 1000))
                s, ch = c.send(0x09)
                k, _, alives66, max_gap66 = c.recv_reply(s, ch)
                dt = time.monotonic() - t0
                assert k == 0x89, f"expected SYNCED after 66 s queue, got {k:#x}"
                assert dt >= 60.0 and max_gap66 < 2.0, f"dt={dt:.2f}s max_gap={max_gap66:.2f}s"
                print(f"PASS 6: 66 x 1 s queue ({dt:.2f}s) stayed open with {alives66} ALIVEs (max_gap={max_gap66:.2f}s)")

            # T1-002 item 4 & T1-004 item 1: Faulting kernel followed immediately by LOAD -> fatal CUDA 700,
            # blaming fault_k because it is the sole unfinished op.
            fault_seq, _ = c.send(0x06, struct.pack("<II3I3III", 3, 1, 1, 1, 1, 1, 1, 1, 0, 0))  # fault_k
            s, ch = c.send(0x02, struct.pack("<I", 4) + b".version 8.0\n.visible .entry after_fault(){}\n")
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F, f"expected ERROR, got {k:#x}"
            fseq, dom, fatal, err_code = struct.unpack_from("<QHHI", p, 0)
            assert (fseq, dom, fatal, err_code) == (fault_seq, 1, 1, 700), f"got {(fseq, dom, fatal, err_code)}"
            # Subsequent SYNC must return the exact same sticky ERROR
            s2, ch2 = c.send(0x09)
            k2, p2, _, _ = c.recv_reply(s2, ch2)
            assert k2 == 0x8F and p2 == p
            c.close()
            print("PASS 7a: Single unfinished fault_k + LOAD -> fatal CUDA 700 blamed on fault_k (sticky)")

            # T1-004 item 1: Helper to open a session with module 1 loaded
            def open_with_mod():
                cl = Client(port, str(ca_pem))
                sq, chq = cl.send(0x01, struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, secret, ARENA_BASE, ARENA_LEN))
                kk, _, _, _ = cl.recv_reply(sq, chq)
                assert kk == 0x81
                sq, chq = cl.send(0x02, struct.pack("<I", 1) + b".version 8.0\n.visible .entry alpha_add(.param .u64 .ptr .global a){}\n")
                kk, _, _, _ = cl.recv_reply(sq, chq)
                assert kk == 0x82
                return cl

            # 7b: Multiple unfinished ops (slow + fault_k) -> poll_progress reports SEQ_UNKNOWN
            c = open_with_mod()
            c.send(0x06, struct.pack("<II3I3III", 1, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 80))
            c.send(0x06, struct.pack("<II3I3III", 1, 1, 1, 1, 1, 1, 1, 1, 0, 0))
            s, ch = c.send(0x09)
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F
            fseq, dom, fatal, err_code = struct.unpack_from("<QHHI", p, 0)
            assert (fseq, dom, fatal, err_code) == (SEQ_UNKNOWN, 1, 1, 700), f"7b got {(fseq, dom, fatal, err_code)}"
            c.close()

            # 7c: Multiple unfinished ops + fault, then PUT -> must keep SEQ_UNKNOWN (not blame PUT)
            c = open_with_mod()
            c.send(0x06, struct.pack("<II3I3III", 1, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 50))
            c.send(0x06, struct.pack("<II3I3III", 1, 1, 1, 1, 1, 1, 1, 1, 0, 0))
            time.sleep(0.15)  # let fault_k finish and poison driver before PUT arrives
            c.send(0x04, struct.pack("<Q", ARENA_BASE) + b"hello")
            s, ch = c.send(0x09)
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F
            fseq, dom, fatal, err_code = struct.unpack_from("<QHHI", p, 0)
            assert (fseq, dom, fatal, err_code) == (SEQ_UNKNOWN, 1, 1, 700), f"7c got {(fseq, dom, fatal, err_code)}"
            c.close()

            # 7d: Multiple unfinished ops + fault, then RUN -> must keep SEQ_UNKNOWN (not blame later RUN)
            c = open_with_mod()
            c.send(0x06, struct.pack("<II3I3III", 1, 2, 1, 1, 1, 1, 1, 1, 0, 4) + struct.pack("<I", 50))
            c.send(0x06, struct.pack("<II3I3III", 1, 1, 1, 1, 1, 1, 1, 1, 0, 0))
            time.sleep(0.15)  # let fault_k poison driver before next RUN arrives
            c.send(0x06, struct.pack("<II3I3III", 1, 0, 1, 1, 1, 1, 1, 1, 0, 16) + struct.pack("<QII", ARENA_BASE, 1, 1))
            s, ch = c.send(0x09)
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F
            fseq, dom, fatal, err_code = struct.unpack_from("<QHHI", p, 0)
            assert (fseq, dom, fatal, err_code) == (SEQ_UNKNOWN, 1, 1, 700), f"7d got {(fseq, dom, fatal, err_code)}"
            c.close()

            # 7e: Bad launch (bx=2048) by itself -> must still blame that RUN's own seq
            c = open_with_mod()
            bad_seq, _ = c.send(
                0x06, struct.pack("<II3I3III", 1, 0, 1, 1, 1, 2048, 1, 1, 0, 16) + struct.pack("<QII", ARENA_BASE, 1, 1)
            )
            s, ch = c.send(0x09)
            k, p, _, _ = c.recv_reply(s, ch)
            assert k == 0x8F
            fseq, dom, fatal, err_code = struct.unpack_from("<QHHI", p, 0)
            assert (fseq, dom, fatal, err_code) == (bad_seq, 1, 1, 1), f"7e got {(fseq, dom, fatal, err_code)}"
            c.close()
            print("PASS 7b-7e: Fault blame attribution (SEQ_UNKNOWN for multi-op/PUT/RUN, self-blame for bad launch)")

            strangers_cannot_keep_clients_out(proc.pid, port, str(ca_pem), secret)
            wrong_addresses_are_tried_again(bin_path, tmp, str(ca_pem), srv_pem, srv_key, secrets, secret)
            kills_during_setup(bin_path, tmp, str(ca_pem), srv_pem, srv_key, secrets, secret)
            sessions_have_limits(port, str(ca_pem), secret)
            open_files_are_refused(bin_path, tmp, srv_pem, srv_key, secrets)
            long_first_frames_are_refused(port, str(ca_pem))
            module_ids_count_up(port, str(ca_pem), secret)
            strangers_cannot_fill_the_log(bin_path, tmp, srv_pem, srv_key, secrets)
            secrets_are_gone(bin_path, tmp, str(ca_pem), srv_pem, srv_key, secret)
            a_full_disk_stops_nobody(bin_path, tmp, str(ca_pem), srv_pem, srv_key, secrets, secret)
            setup_leaves_no_copy_of_a_secret(tmp, repo_root)

            # 8. Kill child directly (parent survives), then kill parent (active child dies)
            c = Client(port, str(ca_pem))
            s, ch = c.send(0x01, struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, secret, ARENA_BASE, ARENA_LEN))
            k, _, _, _ = c.recv_reply(s, ch)
            assert k == 0x81
            time.sleep(0.1)
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            child_pid = int(lines[-1].split()[-1])
            os.kill(child_pid, signal.SIGKILL)
            time.sleep(0.15)
            c.close()
            assert is_pid_alive(proc.pid), "parent should still be alive after child SIGKILL"

            c2 = Client(port, str(ca_pem))
            s, ch = c2.send(0x01, struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, secret, ARENA_BASE, ARENA_LEN))
            k, _, _, _ = c2.recv_reply(s, ch)
            assert k == 0x81
            time.sleep(0.1)
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            child2_pid = int(lines[-1].split()[-1])
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            deadline = time.monotonic() + 2.0
            while is_pid_alive(child2_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not is_pid_alive(child2_pid), f"child {child2_pid} survived parent SIGKILL"
            c2.close()
            print("PASS 8: Child kill (parent survived) + Parent kill (child died via PR_SET_PDEATHSIG)")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            out_f.close()
            err_f.close()

    print("\nALL FAKE-GPU TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
