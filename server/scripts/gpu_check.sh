#!/usr/bin/env bash
# Self-contained localhost GPU check for regraft-server.
#
# Runs with no interactive input: locates an existing regraft-server binary (or builds
# one if none exists), generates a temporary CA/server certificate and random secret in
# a temp dir, runs four checks over localhost TLS 1.3, prints GPU/driver/CUDA info plus
# PASS/WARN/FAIL per check, dumps the last 40 lines of server logs on any failure, and
# cleans up on exit.
#
# Usage:
#   bash server/scripts/gpu_check.sh
#   REGRAFT_SERVER_BIN=/path/to/regraft-server bash server/scripts/gpu_check.sh
#   LD_LIBRARY_PATH=/path/to/fake_cuda bash server/scripts/gpu_check.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# 1. Check prerequisites explicitly so we never fail silently.
if ! command -v openssl >/dev/null 2>&1; then
    echo "FAIL: openssl is not installed or not in PATH" >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "FAIL: python3 (3.10+) is not installed or not in PATH" >&2
    exit 1
fi

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY_VER="$(python3 -V 2>&1 || echo unknown)"
    echo "FAIL: Python 3.10 or newer is required (found $PY_VER)" >&2
    exit 1
fi

# 2. Locate regraft-server: REGRAFT_SERVER_BIN -> repo build -> /opt/regraft/regraft-server -> build.
SERVER_BIN=""
if [ -n "${REGRAFT_SERVER_BIN:-}" ]; then
    if [ ! -x "$REGRAFT_SERVER_BIN" ]; then
        echo "FAIL: REGRAFT_SERVER_BIN is not executable: $REGRAFT_SERVER_BIN" >&2
        exit 1
    fi
    SERVER_BIN="$REGRAFT_SERVER_BIN"
elif [ -x "$REPO_ROOT/target/release/regraft-server" ]; then
    SERVER_BIN="$REPO_ROOT/target/release/regraft-server"
elif [ -x "$REPO_ROOT/target/debug/regraft-server" ]; then
    SERVER_BIN="$REPO_ROOT/target/debug/regraft-server"
elif [ -x "/opt/regraft/regraft-server" ]; then
    SERVER_BIN="/opt/regraft/regraft-server"
else
    if ! command -v cargo >/dev/null 2>&1; then
        echo "FAIL: no prebuilt regraft-server found and cargo is not in PATH" >&2
        exit 1
    fi
    echo "Building regraft-server (release)..."
    cargo build --release -p regraft-server --manifest-path "$REPO_ROOT/Cargo.toml"
    SERVER_BIN="$REPO_ROOT/target/release/regraft-server"
fi

echo "Using server binary: $SERVER_BIN"

TMPDIR_WORK="$(mktemp -d "${TMPDIR:-/tmp}/regraft_gpu_check.XXXXXX")"
SERVER_PID=""

dump_server_log() {
    echo "--- server stderr (last 40 lines) ---" >&2
    if [ -s "$TMPDIR_WORK/server.err" ]; then
        tail -n 40 "$TMPDIR_WORK/server.err" >&2
    else
        echo "(empty)" >&2
    fi
    if [ -s "$TMPDIR_WORK/server.out" ]; then
        echo "--- server stdout (last 40 lines) ---" >&2
        tail -n 40 "$TMPDIR_WORK/server.out" >&2
    fi
}

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -9 "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    rm -rf "$TMPDIR_WORK"
}
trap cleanup EXIT

# Generate temporary private CA, server certificate for DNS:regraft-server, and 32-byte secret.
# The secret is written directly to a 0600 file and never printed.
openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$TMPDIR_WORK/ca.key" -out "$TMPDIR_WORK/ca.pem" \
    -days 1 -subj "/CN=Regraft Local Check CA" 2>/dev/null
openssl req -newkey rsa:2048 -nodes \
    -keyout "$TMPDIR_WORK/server.key" -out "$TMPDIR_WORK/server.csr" \
    -subj "/CN=regraft-server" 2>/dev/null
printf "subjectAltName=DNS:regraft-server\n" > "$TMPDIR_WORK/ext.cnf"
openssl x509 -req -in "$TMPDIR_WORK/server.csr" \
    -CA "$TMPDIR_WORK/ca.pem" -CAkey "$TMPDIR_WORK/ca.key" -CAcreateserial \
    -out "$TMPDIR_WORK/server.pem" -days 1 -extfile "$TMPDIR_WORK/ext.cnf" 2>/dev/null

(umask 077 && python3 -c 'import secrets; print(secrets.token_hex(32))' > "$TMPDIR_WORK/secrets.txt")

PORT="$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"

"$SERVER_BIN" \
    --listen "127.0.0.1:$PORT" \
    --cert "$TMPDIR_WORK/server.pem" \
    --key "$TMPDIR_WORK/server.key" \
    --secrets "$TMPDIR_WORK/secrets.txt" \
    >"$TMPDIR_WORK/server.out" 2>"$TMPDIR_WORK/server.err" &
SERVER_PID=$!

# Wait up to 5 s for server to listen, reporting clearly if it exits or times out.
if ! python3 - "$PORT" "$SERVER_PID" <<'PY'
import os, socket, sys, time
port = int(sys.argv[1])
pid = int(sys.argv[2])
deadline = time.monotonic() + 5.0
while time.monotonic() < deadline:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        sys.exit(2)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            sys.exit(0)
    except OSError:
        time.sleep(0.05)
sys.exit(1)
PY
then
    echo "FAIL: regraft-server did not start listening on 127.0.0.1:$PORT" >&2
    dump_server_log
    exit 1
fi

set +e
python3 - "$PORT" "$TMPDIR_WORK" "$REPO_ROOT" <<'PY'
import hashlib
import re
import socket
import ssl
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

port = int(sys.argv[1])
tmp = Path(sys.argv[2])
repo_root = Path(sys.argv[3])

ARENA_BASE = 0x300000000000
ARENA_LEN = 256 * 1024 * 1024
SEQ_UNKNOWN = 0xFFFFFFFFFFFFFFFF

# Warn if 100,000 kernels after 2,000 warm-up kernels grow VmRSS by more than 4 MiB.
# With periodic event reaping (REAP_EVERY_OPS = 256, capped pool of 1,024 events),
# steady-state growth is < 1 MiB, while leaking 100,000 events adds > 5 MiB even on
# the fake driver and significantly more on NVIDIA's driver.
RSS_WARN_KIB = 4096

PTX_SOURCE = b"""\
.version 7.0
.target sm_50
.address_size 64

.visible .entry alpha_add(
    .param .u64 .ptr .global .align 4 ptr,
    .param .u32 add_val,
    .param .u32 count
) {
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    mov.u32 %r1, %tid.x;
    ld.param.u32 %r2, [count];
    setp.ge.u32 %p1, %r1, %r2;
    @%p1 bra DONE;
    ld.param.u64 %rd1, [ptr];
    ld.param.u32 %r3, [add_val];
    mul.wide.u32 %rd2, %r1, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r4, [%rd3];
    add.u32 %r5, %r4, %r3;
    st.global.u32 [%rd3], %r5;
DONE:
    ret;
}

.visible .entry fault_k() {
    .reg .b32 %r1;
    .reg .b64 %rd1;
    mov.u64 %rd1, 0;
    mov.u32 %r1, 42;
    st.global.u32 [%rd1], %r1;
    ret;
}
"""


def load_secret(path: Path) -> bytes:
    return bytes.fromhex(path.read_text(encoding="utf-8").strip())


def read_str(buf: bytes, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<H", buf, off)
    off += 2
    return buf[off : off + n].decode("utf-8"), off + n


def read_rss_kib(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except OSError:
        return None
    return None


def find_session_pid(out_path: Path, session_hex: str) -> int | None:
    pat = re.compile(rf"^session\s+{re.escape(session_hex)}\s+pid\s+(\d+)\s*$", re.MULTILINE)
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            m = pat.search(out_path.read_text(encoding="utf-8", errors="replace"))
            if m:
                return int(m.group(1))
        except OSError:
            pass
        time.sleep(0.02)
    return None


class Client:
    def __init__(self, port: int, ca_path: Path):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.maximum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_verify_locations(cafile=str(ca_path))
        raw = socket.create_connection(("127.0.0.1", port), timeout=10)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.tls = ctx.wrap_socket(raw, server_hostname="regraft-server")
        self.tls.settimeout(20)
        self.seq = 0
        self.chain = 0

    def pack_frame(self, kind: int, payload: bytes = b"") -> tuple[bytes, int, int]:
        seq = self.seq
        hdr = struct.pack("<IHHQII", len(payload), kind, 0, seq, 0, 0)
        frame = hdr + payload
        self.chain = zlib.crc32(frame, self.chain) & 0xFFFFFFFF
        self.seq += 1
        return frame, seq, self.chain

    def send(self, kind: int, payload: bytes = b"") -> tuple[int, int]:
        frame, seq, ch = self.pack_frame(kind, payload)
        self.tls.sendall(frame)
        return seq, ch

    def send_runs(self, run_payload: bytes, count: int) -> None:
        batch = bytearray()
        for _ in range(count):
            frame, _, _ = self.pack_frame(0x06, run_payload)
            batch.extend(frame)
            if len(batch) >= 64 * 1024:
                self.tls.sendall(batch)
                batch.clear()
        if batch:
            self.tls.sendall(batch)

    def recv_exact(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self.tls.recv(n - len(buf))
            if not chunk:
                raise EOFError("connection closed")
            buf.extend(chunk)
        return bytes(buf)

    def recv_reply(self, expect_seq: int, expect_chain: int) -> tuple[int, bytes]:
        while True:
            hdr = self.recv_exact(24)
            length, kind, r1, seq, chain, r2 = struct.unpack("<IHHQII", hdr)
            if r1 != 0 or r2 != 0:
                raise ValueError("non-zero reserved header field")
            payload = self.recv_exact(length) if length else b""
            if kind == 0x8E:  # ALIVE
                continue
            if seq != expect_seq or chain != expect_chain:
                raise ValueError(f"reply mismatch: got seq={seq} chain={chain:#x}, expected seq={expect_seq} chain={expect_chain:#x}")
            return kind, payload

    def hello(self, secret: bytes) -> dict:
        s, ch = self.send(0x01, struct.pack("<8sII32sQQ", b"REGRAFT\x00", 1, 0, secret, ARENA_BASE, ARENA_LEN))
        k, p = self.recv_reply(s, ch)
        if k != 0x81:
            raise RuntimeError(f"HELLO failed with reply type {k:#x}")
        version, cuda_ver, base, arena_len, sess_bytes = struct.unpack_from("<IIQQ16s", p, 0)
        gpu, off = read_str(p, 40)
        driver, _ = read_str(p, off)
        return {
            "version": version,
            "cuda_version": cuda_ver,
            "base": base,
            "arena_len": arena_len,
            "session_hex": sess_bytes.hex(),
            "gpu": gpu,
            "driver": driver,
        }

    def load_ptx(self, mod_id: int, ptx: bytes) -> dict[str, int]:
        s, ch = self.send(0x02, struct.pack("<I", mod_id) + ptx)
        k, p = self.recv_reply(s, ch)
        if k != 0x82:
            raise RuntimeError(f"LOAD failed with reply type {k:#x}")
        _, count = struct.unpack_from("<II", p, 0)
        off = 8
        kernels: dict[str, int] = {}
        for idx in range(count):
            name, off = read_str(p, off)
            _, n_args = struct.unpack_from("<II", p, off)
            off += 8 + 8 * n_args
            kernels[name] = idx
        return kernels

    def close(self) -> None:
        self.tls.close()


secret = load_secret(tmp / "secrets.txt")
ca_pem = tmp / "ca.pem"
secrets_file = tmp / "secrets.txt"
server_out = tmp / "server.out"
server_err = tmp / "server.err"

# (name, status_tag, detail) where status_tag is "PASS", "WARN", or "FAIL"
results: list[tuple[str, str, str]] = []
gpu_info = {"gpu": "unknown", "driver": "unknown", "cuda_version": 0}

# Check 1: 10 sessions via test_address.py
try:
    cp = subprocess.run(
        [
            sys.executable,
            str(repo_root / "server" / "scripts" / "test_address.py"),
            "--server",
            f"127.0.0.1:{port}",
            "--ca",
            str(ca_pem),
            "--secret-file",
            str(secrets_file),
            "--sessions",
            "10",
            "--server-log",
            str(server_err),
        ],
        capture_output=True,
        text=True,
    )
    print(cp.stdout.rstrip())
    if cp.stderr.strip():
        print(cp.stderr.rstrip(), file=sys.stderr)
    ok1 = cp.returncode == 0
    results.append(("address_10_sessions", "PASS" if ok1 else "FAIL", "10/10 at 0x300000000000" if ok1 else f"exit code {cp.returncode}"))
except Exception as e:
    results.append(("address_10_sessions", "FAIL", str(e)))

# Check 2: Load PTX, run alpha_add kernel, verify bytes read back
try:
    c = Client(port, ca_pem)
    try:
        info = c.hello(secret)
        gpu_info = info
        kernels = c.load_ptx(1, PTX_SOURCE)
        add_idx = kernels["alpha_add"]
        n_elems = 32
        initial = struct.pack(f"<{n_elems}I", *range(1, n_elems + 1))
        expected = struct.pack(f"<{n_elems}I", *(i + 7 for i in range(1, n_elems + 1)))
        c.send(0x04, struct.pack("<Q", ARENA_BASE) + initial)
        args_bytes = struct.pack("<QII", ARENA_BASE, 7, n_elems)
        c.send(0x06, struct.pack("<II3I3III", 1, add_idx, 1, 1, 1, n_elems, 1, 1, 0, len(args_bytes)) + args_bytes)
        s, ch = c.send(0x07, struct.pack("<QQII", ARENA_BASE, len(initial), 0, 0))
        k1, p1 = c.recv_reply(s, ch)
        k2, p2 = c.recv_reply(s, ch)
        if k1 != 0x87 or k2 != 0x88:
            raise RuntimeError(f"unexpected GET replies {k1:#x}, {k2:#x}")
        got = p1[8:]
        done_len, sha = struct.unpack("<Q32s", p2)
        if got != expected or done_len != len(expected) or sha != hashlib.sha256(expected).digest():
            raise RuntimeError("readback bytes or SHA-256 did not match expected output")
        results.append(("ptx_kernel_readback", "PASS", f"{len(got)} bytes matched expected SHA-256"))
    finally:
        c.close()
except Exception as e:
    results.append(("ptx_kernel_readback", "FAIL", str(e)))

# Check 3: Real kernel fault (null write outside arena), print error number, failed_seq, and later call reply
try:
    c = Client(port, ca_pem)
    try:
        info = c.hello(secret)
        gpu_info = info
        kernels = c.load_ptx(1, PTX_SOURCE)
        fault_idx = kernels["fault_k"]
        fault_seq, _ = c.send(0x06, struct.pack("<II3I3III", 1, fault_idx, 1, 1, 1, 1, 1, 1, 0, 0))
        s1, ch1 = c.send(0x09)
        k1, p1 = c.recv_reply(s1, ch1)
        if k1 != 0x8F:
            raise RuntimeError(f"expected ERROR after fault_k, got {k1:#x}")
        fseq1, dom1, fatal1, code1 = struct.unpack_from("<QHHI", p1, 0)
        msg1, _ = read_str(p1, 16)
        s2, ch2 = c.send(0x09)
        k2, p2 = c.recv_reply(s2, ch2)
        if k2 != 0x8F:
            raise RuntimeError(f"expected sticky ERROR on later SYNC, got {k2:#x}")
        fseq2, dom2, fatal2, code2 = struct.unpack_from("<QHHI", p2, 0)
        fseq1_str = "SEQ_UNKNOWN" if fseq1 == SEQ_UNKNOWN else str(fseq1)
        fseq2_str = "SEQ_UNKNOWN" if fseq2 == SEQ_UNKNOWN else str(fseq2)
        ok3 = dom1 == 1 and fatal1 == 1 and code1 != 0 and p1 == p2
        detail = (
            f"error={code1} domain={dom1} fatal={fatal1} failed_seq={fseq1_str} (fault_seq={fault_seq}) "
            f"later_call=(error={code2} fatal={fatal2} failed_seq={fseq2_str}) msg={msg1!r}"
        )
        results.append(("kernel_fault", "PASS" if ok3 else "FAIL", detail))
    finally:
        c.close()
except Exception as e:
    results.append(("kernel_fault", "FAIL", str(e)))

# Check 4: 2,000 warm-up kernels + 100,000 small kernels without a read; warn if RSS grows over RSS_WARN_KIB
try:
    c = Client(port, ca_pem)
    try:
        info = c.hello(secret)
        gpu_info = info
        kernels = c.load_ptx(1, PTX_SOURCE)
        add_idx = kernels["alpha_add"]
        child_pid = find_session_pid(server_out, info["session_hex"])

        args_bytes = struct.pack("<QII", ARENA_BASE, 0, 0)
        run_payload = struct.pack("<II3I3III", 1, add_idx, 1, 1, 1, 1, 1, 1, 0, len(args_bytes)) + args_bytes

        # Warm up 2,000 kernels so one-time driver allocations settle before measuring RSS.
        c.send_runs(run_payload, 2_000)
        ws, wch = c.send(0x09)
        wk, _ = c.recv_reply(ws, wch)
        if wk != 0x89:
            raise RuntimeError(f"expected SYNCED after warm-up, got {wk:#x}")

        rss_before = read_rss_kib(child_pid) if child_pid else None

        t0 = time.monotonic()
        c.send_runs(run_payload, 100_000)
        s, ch = c.send(0x09)
        k, _ = c.recv_reply(s, ch)
        elapsed = time.monotonic() - t0
        rss_after = read_rss_kib(child_pid) if child_pid else None
        if k != 0x89:
            raise RuntimeError(f"expected SYNCED after 100,000 kernels, got {k:#x}")

        before_str = f"{rss_before} KiB" if rss_before is not None else "unknown"
        after_str = f"{rss_after} KiB" if rss_after is not None else "unknown"
        if rss_before is not None and rss_after is not None:
            delta = rss_after - rss_before
            if delta > RSS_WARN_KIB:
                tag = "WARN"
                detail = (
                    f"time={elapsed:.2f}s rss_before={before_str} rss_after={after_str} "
                    f"delta=+{delta} KiB (exceeds {RSS_WARN_KIB} KiB warning threshold)"
                )
            else:
                tag = "PASS"
                detail = f"time={elapsed:.2f}s rss_before={before_str} rss_after={after_str} delta={delta:+d} KiB"
        else:
            tag = "PASS"
            detail = f"time={elapsed:.2f}s rss_before={before_str} rss_after={after_str}"
        results.append(("100k_kernels", tag, detail))
    finally:
        c.close()
except Exception as e:
    results.append(("100k_kernels", "FAIL", str(e)))

print(f"\nGPU: {gpu_info['gpu']} | Driver: {gpu_info['driver']} | CUDA: {gpu_info['cuda_version']}")
any_failed = False
for name, tag, detail in results:
    if tag == "FAIL":
        any_failed = True
    print(f"{tag} {name}: {detail}")

sys.exit(1 if any_failed else 0)
PY
CHECK_RC=$?
set -e

if [ "$CHECK_RC" -ne 0 ]; then
    dump_server_log
    exit "$CHECK_RC"
fi
