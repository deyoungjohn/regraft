#!/usr/bin/env python3
"""G1 test 1: open 10 sessions in a row against a running regraft-server and report the GPU address and tries.

Usage:
    python3 server/scripts/test_address.py \
        --server 127.0.0.1:7443 \
        --ca ca.pem \
        --secret-file secret.hex \
        [--sessions 10] \
        [--server-log server.stderr.log]
"""

import argparse
import re
import socket
import ssl
import struct
import sys
import zlib

MAGIC = b"REGRAFT\x00"
VERSION = 1
ARENA_BASE = 0x300000000000
ARENA_LEN = 256 * 1024 * 1024
TLS_NAME = "regraft-server"

MSG_HELLO = 0x01
MSG_WELCOME = 0x81
MSG_ERROR = 0x8F


def load_secret(path: str) -> bytes:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            raw = bytes.fromhex(s)
            if len(raw) != 32:
                raise ValueError("secret must be 64 hex digits (32 bytes)")
            return raw
    raise ValueError(f"no secret found in {path}")


def recv_exact(sock: ssl.SSLSocket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed before full frame arrived")
        buf.extend(chunk)
    return bytes(buf)


def read_str(payload: bytes, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<H", payload, offset)
    offset += 2
    text = payload[offset : offset + length].decode("utf-8")
    return text, offset + length


def open_one_session(host: str, port: int, ssl_ctx: ssl.SSLContext, secret: bytes) -> dict:
    payload = struct.pack("<8sII32sQQ", MAGIC, VERSION, 0, secret, ARENA_BASE, ARENA_LEN)
    header = struct.pack("<IHHQII", len(payload), MSG_HELLO, 0, 0, 0, 0)
    frame = header + payload
    expected_chain = zlib.crc32(frame) & 0xFFFFFFFF

    with socket.create_connection((host, port), timeout=10) as raw:
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with ssl_ctx.wrap_socket(raw, server_hostname=TLS_NAME) as tls:
            tls.settimeout(20)
            tls.sendall(frame)
            resp_hdr = recv_exact(tls, 24)
            resp_len, resp_kind, r1, resp_seq, resp_chain, r2 = struct.unpack("<IHHQII", resp_hdr)
            if r1 != 0 or r2 != 0:
                raise ValueError("non-zero reserved field in reply header")
            resp_payload = recv_exact(tls, resp_len) if resp_len else b""

            if resp_kind == MSG_WELCOME:
                if resp_chain != expected_chain:
                    raise ValueError(f"chain mismatch: got {resp_chain:#x}, expected {expected_chain:#x}")
                version, cuda_ver, base, arena_len, sess_bytes = struct.unpack_from("<IIQQ16s", resp_payload, 0)
                gpu, off = read_str(resp_payload, 40)
                driver, _ = read_str(resp_payload, off)
                return {
                    "ok": True,
                    "version": version,
                    "cuda_version": cuda_ver,
                    "base": base,
                    "arena_len": arena_len,
                    "session_id": sess_bytes.hex(),
                    "gpu": gpu,
                    "driver": driver,
                }
            elif resp_kind == MSG_ERROR:
                failed_seq, domain, fatal, code = struct.unpack_from("<QHHI", resp_payload, 0)
                msg, _ = read_str(resp_payload, 16)
                return {
                    "ok": False,
                    "failed_seq": failed_seq,
                    "domain": domain,
                    "fatal": bool(fatal),
                    "code": code,
                    "message": msg,
                }
            else:
                raise ValueError(f"unexpected reply type {resp_kind:#x}")


def parse_server_tries(log_path: str) -> dict[str, int]:
    """Parse `regraft-server: session <id> pid <pid> base 0x... tries <N>` lines from server stderr."""
    tries: dict[str, int] = {}
    pattern = re.compile(r"session\s+([0-9a-f]{32})\s+pid\s+\d+\s+base\s+0x[0-9a-f]+\s+tries\s+(\d+)")
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                m = pattern.search(line)
                if m:
                    tries[m.group(1)] = int(m.group(2))
    except OSError:
        pass
    return tries


def main() -> int:
    parser = argparse.ArgumentParser(description="Regraft G1 test 1: 10-session GPU address check")
    parser.add_argument("--server", required=True, help="host:port of running regraft-server")
    parser.add_argument("--ca", required=True, help="CA certificate PEM file")
    parser.add_argument("--secret-file", required=True, help="File containing 64-hex-digit secret")
    parser.add_argument("--sessions", type=int, default=10, help="Number of sessions to open (default 10)")
    parser.add_argument("--server-log", help="Optional path to server stderr log to report exact server-side tries")
    args = parser.parse_args()

    if ":" not in args.server:
        print("error: --server must be host:port", file=sys.stderr)
        return 2
    host, port_s = args.server.rsplit(":", 1)
    port = int(port_s)

    secret = load_secret(args.secret_file)
    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ssl_ctx.maximum_version = ssl.TLSVersion.TLSv1_3
    ssl_ctx.load_verify_locations(cafile=args.ca)

    passed = 0
    for i in range(1, args.sessions + 1):
        try:
            res = open_one_session(host, port, ssl_ctx, secret)
        except (OSError, ssl.SSLError, EOFError, ValueError, struct.error) as e:
            print(f"session {i:2d}/{args.sessions}: FAIL error={e}", flush=True)
            continue

        server_tries = parse_server_tries(args.server_log) if args.server_log else {}
        if res["ok"]:
            exact = res["base"] == ARENA_BASE
            if exact:
                passed += 1
            status = "OK  " if exact else "FAIL"
            tries_val = server_tries.get(res["session_id"])
            tries_str = str(tries_val) if tries_val is not None else "<=5 (1 client connect)"
            print(
                f"session {i:2d}/{args.sessions}: {status} address={res['base']:#x} "
                f"tries={tries_str} gpu={res['gpu']!r} driver={res['driver']} cuda={res['cuda_version']}",
                flush=True,
            )
        else:
            tries_str = "5 (NO_ADDRESS)" if (res["domain"] == 2 and res["code"] == 4) else "1"
            print(
                f"session {i:2d}/{args.sessions}: FAIL tries={tries_str} "
                f"domain={res['domain']} code={res['code']} msg={res['message']}",
                flush=True,
            )

    print(f"\nSummary: {passed}/{args.sessions} sessions received {ARENA_BASE:#x}", flush=True)
    return 0 if passed == args.sessions else 1


if __name__ == "__main__":
    sys.exit(main())
