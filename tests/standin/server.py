#!/usr/bin/env python3
"""A small GPU server for developing tests. NOT Regraft's server, which is in server/.

Written from PROTOCOL.md sections 1 to 7 alone, with the same command line. It runs on whatever
libcuda.so.1 the loader finds: NVIDIA's, or the CPU stand-in in this folder.
"""
import argparse
import ctypes as C
import hashlib
import hmac
import os
import re
import secrets
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import zlib

BASE, LENGTH, MIB = 0x300000000000, 256 << 20, 1 << 20
HELLO, LOAD, SET, PUT, COPY, RUN, GET, CHECKPOINT, SYNC = range(1, 10)
WELCOME, LOADED, DATA, DONE, SYNCED, ALIVE, ERROR = 0x81, 0x82, 0x87, 0x88, 0x89, 0x8E, 0x8F
SILENT = {SET, PUT, COPY, RUN}
BAD_FRAME, BAD_VERSION, BAD_SECRET, NO_ADDRESS, NO_GPU, BUSY, UNSUPPORTED_PTX, BAD_ARGUMENT, INTERNAL = range(1, 10)
CLOSES = {BAD_FRAME, BAD_VERSION, BAD_SECRET, NO_ADDRESS, NO_GPU, BUSY, INTERNAL}
NOT_READY = 600
RETRY, TRIES = 17, 5


class Failure(Exception):
    def __init__(self, domain, code, message, fatal=True):
        super().__init__(message)
        self.domain, self.code, self.fatal = domain, code, fatal


def refuse(code, message, fatal=True):
    raise Failure(2, code, message, fatal)


def text(s):
    s = s.encode() if isinstance(s, str) else s
    return struct.pack("<H", len(s)) + s


def outside_the_arena(ptx):
    """Why the PTX needs memory outside the arena, or None. A directive may follow the word before it without a space."""
    if re.search(rb"[\x00-\x08\x0b\x0e-\x1f\x7f]", ptx):
        return "a control character"
    plain = re.sub(rb'"[^"]*"|//[^\n]*|/\*.*?\*/', b" ", ptx, flags=re.S)
    # Instructions such as ld.global.f32 start a statement, or follow a guard or the numbers of .loc.
    plain = re.sub(rb"([;{}:]|[@!][\w$%]+\s|\b\d+\s)\s*[A-Za-z][\w$%.]*", rb"\1", plain)
    plain = re.sub(rb"\s+", b" ", plain)
    if re.search(rb"(?<!\.ptr)(?<!\.ptr )\.(global|common)(?![\w$%])", plain):
        return "a variable outside the arena"
    function = rb"\.func ?(\([^)]*\))? ?"
    if re.search(rb"\.extern(?![\w$%])(?! ?" + function + rb"__assertfail(?![\w$%]))", plain):
        return "an external function"
    if re.search(function + rb"((malloc|free|vprintf)(?![\w$%])|__cuda_syscall)", plain):
        return "a function that keeps state"


class Gpu:
    """The CUDA driver, on one stream, with the arena at its fixed address."""

    def __init__(self):
        try:
            self.lib, nvml = C.CDLL("libcuda.so.1"), C.CDLL("libnvidia-ml.so.1")
        except OSError as e:
            refuse(NO_GPU, str(e))
        self.modules = {}
        self.call("cuInit", 0)
        version, device, name = C.c_int(), C.c_int(), C.create_string_buffer(256)
        self.call("cuDriverGetVersion", C.byref(version))
        self.version = version.value
        if self.version < 12040:
            refuse(NO_GPU, "CUDA 12.4 or later is needed")
        self.call("cuDeviceGet", C.byref(device), 0)
        self.call("cuDeviceGetName", name, 256, device)
        self.name = name.value
        if nvml.nvmlInit_v2() or nvml.nvmlSystemGetDriverVersion(name, 80):
            refuse(NO_GPU, "NVML does not work")
        self.driver = name.value
        context, self.stream = C.c_void_p(), C.c_void_p()
        self.call("cuCtxCreate_v2", C.byref(context), 0, device)
        self.call("cuStreamCreate", C.byref(self.stream), 0)

        at = C.c_uint64()
        self.call("cuMemAddressReserve", C.byref(at), C.c_size_t(LENGTH), C.c_size_t(0), C.c_uint64(BASE), C.c_uint64(0))
        self.base = at.value
        if self.base != BASE:
            return
        # CUmemAllocationProp: pinned memory on device 0. Then CUmemAccessDesc: read and write.
        prop = C.create_string_buffer(struct.pack("<iiiiQQ", 1, 0, 1, 0, 0, 0))
        access = C.create_string_buffer(struct.pack("<iii", 1, 0, 3))
        handle = C.c_uint64()
        self.call("cuMemCreate", C.byref(handle), C.c_size_t(LENGTH), prop, C.c_uint64(0))
        self.call("cuMemMap", at, C.c_size_t(LENGTH), C.c_size_t(0), handle, C.c_uint64(0))
        self.call("cuMemSetAccess", at, C.c_size_t(LENGTH), access, C.c_size_t(1))
        self.call("cuMemsetD8_v2", at, C.c_ubyte(0), C.c_size_t(LENGTH))
        self.call("cuCtxSynchronize")

    def call(self, name, *args, fatal=True):
        result = getattr(self.lib, name)(*args)
        if result:
            raise Failure(1, result, f"{name} failed", fatal)

    def busy(self):
        result = self.lib.cuStreamQuery(self.stream)
        if result not in (0, NOT_READY):
            raise Failure(1, result, "a kernel failed")
        return result == NOT_READY

    def load(self, module, ptx):
        if why := outside_the_arena(ptx):
            refuse(UNSUPPORTED_PTX, why, False)
        handle, count = C.c_void_p(), C.c_uint()
        self.call("cuModuleLoadData", C.byref(handle), C.c_char_p(ptx), fatal=False)
        self.call("cuModuleGetFunctionCount", C.byref(count), handle)
        functions = (C.c_void_p * count.value)()
        self.call("cuModuleEnumerateFunctions", functions, count, handle)
        kernels = []
        for f in functions:
            name, params = C.c_char_p(), []
            self.call("cuFuncGetName", C.byref(name), C.c_void_p(f))
            while True:
                offset, size = C.c_size_t(), C.c_size_t()
                result = self.lib.cuFuncGetParamInfo(C.c_void_p(f), C.c_size_t(len(params)), C.byref(offset), C.byref(size))
                if result == 1:
                    break
                if result:
                    raise Failure(1, result, "cuFuncGetParamInfo failed")
                params.append((offset.value, size.value))
            kernels.append((name.value, max((o + s for o, s in params), default=0), params, C.c_void_p(f)))
        kernels.sort(key=lambda k: k[0])
        self.modules[module] = kernels
        out = struct.pack("<II", module, len(kernels))
        for name, size, params, _ in kernels:
            out += text(name) + struct.pack("<II", size, len(params)) + b"".join(struct.pack("<II", *p) for p in params)
        return out

    def run(self, payload):
        if len(payload) < 40:
            refuse(BAD_FRAME, "short RUN")
        module, index, *sizes, shared, length = struct.unpack_from("<10I", payload)
        kernels = self.modules.get(module, [])
        if index >= len(kernels) or kernels[index][1] != length or len(payload) != 40 + length:
            refuse(BAD_ARGUMENT, "unknown kernel or wrong argument size")
        args, size = C.create_string_buffer(payload[40:], length + 1), C.c_size_t(length)
        extra = (C.c_void_p * 5)(1, C.addressof(args), 2, C.addressof(size), 0)
        self.call("cuLaunchKernel", kernels[index][3], *map(C.c_uint, [*sizes, shared]), self.stream, None, extra if length else None)


class Session:
    def __init__(self, sock, tls, allowed, gpu, failure):
        sock.settimeout(10)
        self.sock = tls.wrap_socket(sock, server_side=True)
        self.allowed, self.gpu, self.failure = allowed, gpu, failure
        self.buffer, self.chain, self.next, self.seq = b"", 0, 0, 0
        self.sent, self.unfinished, self.finished = time.monotonic(), False, 0

    def send(self, kind, payload=b"", chain=None, seq=None):
        header = struct.pack("<IHHQII", len(payload), kind, 0, self.seq if seq is None else seq,
                             self.chain if chain is None else chain, 0)
        self.sock.sendall(header + payload)
        self.sent = time.monotonic()

    def tick(self):
        """Send ALIVE when due. Called while waiting for the GPU and for the next request."""
        if self.unfinished and time.monotonic() - self.sent >= 1:
            self.send(ALIVE, chain=0, seq=self.finished)

    def read(self, n, waiting=False):
        while len(self.buffer) < n:
            self.sock.settimeout(0.2 if self.unfinished else None)
            try:
                got = self.sock.recv(MIB)
            except (TimeoutError, ssl.SSLWantReadError):
                if self.unfinished and not self.failure and not self.gpu.busy():
                    self.unfinished, self.finished = False, max(self.next - 1, 0)
                self.tick()
                continue
            self.sock.settimeout(30)
            if not got:
                sys.exit(0)
            self.buffer += got
        out, self.buffer = self.buffer[:n], self.buffer[n:]
        return out

    def frame(self):
        header = self.read(24)
        length, kind, zero, self.seq, chain, zero2 = struct.unpack("<IHHQII", header)
        if zero or zero2 or chain or length > 16 * MIB + 64 or not HELLO <= kind <= SYNC or self.seq != self.next:
            self.chain = 0
            refuse(BAD_FRAME, "bad header")
        payload = self.read(length)
        self.chain = zlib.crc32(payload, zlib.crc32(header, self.chain))
        self.next += 1
        self.tick()
        return kind, payload

    def wait(self):
        pause = 0.00002
        while self.gpu.busy():
            self.tick()
            time.sleep(pause)
            pause = min(pause * 1.5, 0.002)

    def error(self, e):
        self.send(ERROR, struct.pack("<QHHI", self.seq, e.domain, int(e.fatal), e.code) + text(str(e)))
        if e.domain == 2 and e.code in CLOSES:
            sys.exit(1)

    def hello(self):
        self.sock.settimeout(10)
        kind, payload = self.frame()
        if kind != HELLO or len(payload) != 64 or payload[:8] != b"REGRAFT\0":
            refuse(BAD_FRAME, "HELLO expected")
        version, _, secret, base, length = struct.unpack_from("<II32sQQ", payload, 8)
        if version != 1:
            refuse(BAD_VERSION, "only version 1")
        if not sum(hmac.compare_digest(secret, s) for s in self.allowed):
            refuse(BAD_SECRET, "unknown secret")
        if self.failure:
            raise self.failure
        if (base, length) != (BASE, LENGTH):
            refuse(NO_ADDRESS, "only the standard arena")
        self.send(WELCOME, struct.pack("<IIQQ", 1, self.gpu.version, self.gpu.base, LENGTH) + self.id
                  + text(self.gpu.name) + text(self.gpu.driver))

    def serve(self, session_id):
        self.id = session_id
        try:
            self.hello()
        except Failure as e:
            e.fatal = True
            self.error(e)
        while True:
            try:
                kind, payload = self.frame()
            except Failure as e:
                if e.domain == 2:
                    self.error(e)
                self.failure = self.failure or e
                continue
            if self.failure:
                if kind not in SILENT:
                    self.error(self.failure)
                continue
            try:
                self.handle(kind, payload)
            except Failure as e:
                if e.fatal:
                    self.failure = e
                if kind not in SILENT:
                    self.error(e)

    def area(self, payload, layout):
        if len(payload) != struct.calcsize(layout):
            refuse(BAD_FRAME, "wrong payload length")
        return struct.unpack(layout, payload)

    @staticmethod
    def inside(at, length):
        if not 0 < length <= LENGTH or not BASE <= at <= BASE + LENGTH - length:
            refuse(BAD_ARGUMENT, "outside the arena")

    def handle(self, kind, payload):
        gpu, was_silent = self.gpu, kind in SILENT
        self.unfinished = True
        if kind == LOAD:
            if len(payload) < 5 or b"\0" in payload[4:]:
                refuse(BAD_FRAME, "bad PTX")
            self.send(LOADED, gpu.load(struct.unpack_from("<I", payload)[0], payload[4:]))
        elif kind == SET:
            at, count, value, width = self.area(payload, "<QQII")
            if width not in (1, 4) or at % width:
                refuse(BAD_ARGUMENT, "bad width")
            self.inside(at, count * width)
            if width == 1:
                gpu.call("cuMemsetD8Async", C.c_uint64(at), C.c_ubyte(value & 255), C.c_size_t(count), gpu.stream)
            else:
                gpu.call("cuMemsetD32Async", C.c_uint64(at), C.c_uint(value), C.c_size_t(count), gpu.stream)
        elif kind == PUT:
            at, = struct.unpack_from("<Q", payload)
            if len(payload) - 8 > MIB:
                refuse(BAD_FRAME, "PUT is too long")
            self.inside(at, len(payload) - 8)
            self.wait()
            gpu.call("cuMemcpyHtoD_v2", C.c_uint64(at), C.c_char_p(payload[8:]), C.c_size_t(len(payload) - 8))
        elif kind == COPY:
            to, source, length = self.area(payload, "<QQQ")
            self.inside(to, length)
            self.inside(source, length)
            if abs(to - source) < length:
                refuse(BAD_ARGUMENT, "ranges overlap")
            gpu.call("cuMemcpyDtoDAsync_v2", C.c_uint64(to), C.c_uint64(source), C.c_size_t(length), gpu.stream)
        elif kind == RUN:
            gpu.run(payload)
        elif kind == SYNC:
            self.wait()
            self.send(SYNCED)
        elif kind in (GET, CHECKPOINT):
            if kind == GET:
                at, length, flags, zero = self.area(payload, "<QQII")
                if flags > 1 or zero:
                    refuse(BAD_FRAME, "unknown flags")
                self.inside(at, length)
            else:
                at, flags = BASE, 0
                length, = self.area(payload, "<Q")
                if length > LENGTH:
                    refuse(BAD_ARGUMENT, "outside the arena")
            self.wait()
            digest, piece = hashlib.sha256(), C.create_string_buffer(MIB)
            for offset in range(0, length, MIB):
                size = min(MIB, length - offset)
                gpu.call("cuMemcpyDtoH_v2", piece, C.c_uint64(at + offset), C.c_size_t(size))
                data = piece.raw[:size]
                digest.update(data)
                if not flags:
                    self.send(DATA, struct.pack("<Q", offset) + data)
                self.tick()
            self.send(DONE, struct.pack("<Q", length) + digest.digest())
        else:
            refuse(BAD_FRAME, "unexpected message")
        if not was_silent:
            self.unfinished, self.finished = False, self.seq


def die_with_parent():
    C.CDLL(None).prctl(1, signal.SIGKILL)


def child(args):
    session_id = secrets.token_bytes(16)
    gpu = failure = None
    try:
        gpu = Gpu()
        if gpu.base != BASE:
            if args.attempt < TRIES:
                sys.exit(RETRY)
            failure = Failure(2, NO_ADDRESS, "the arena could not be placed")
    except Failure as e:
        failure = Failure(2, NO_GPU, str(e))
    if args.full:
        failure = Failure(2, BUSY, "too many sessions")
    with open(args.secrets) as f:
        allowed = [bytes.fromhex(l) for l in map(str.strip, f) if l and l[0] != "#"]
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_3
    tls.load_cert_chain(args.cert, args.key)
    sock = socket.socket(fileno=args.child)
    print(f"session {session_id.hex()} pid {os.getpid()}", flush=True)
    try:
        Session(sock, tls, allowed, gpu, failure).serve(session_id)
    except OSError as e:
        print(f"session {session_id.hex()} ended: {type(e).__name__}", file=sys.stderr, flush=True)


def attend(sock, live, limit):
    with sock:
        full = len(live) >= limit
        live.add(sock)
        for attempt in range(1, TRIES + 1):
            command = [sys.executable, *sys.argv, "--child", str(sock.fileno()), "--attempt", str(attempt)]
            run = subprocess.run(command + ["--full"] * full, pass_fds=[sock.fileno()], preexec_fn=die_with_parent)
            if run.returncode != RETRY:
                break
        live.discard(sock)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--listen", default="0.0.0.0:7443")
    p.add_argument("--max-sessions", type=int, default=8)
    for name in ("--cert", "--key", "--secrets"):
        p.add_argument(name, required=True)
    p.add_argument("--child", type=int, help=argparse.SUPPRESS)
    p.add_argument("--attempt", type=int, help=argparse.SUPPRESS)
    p.add_argument("--full", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.child is not None:
        return child(args)
    host, port = args.listen.rsplit(":", 1)
    listener = socket.create_server((host, int(port)))
    print(f"stand-in server on {args.listen}, for tests only", file=sys.stderr, flush=True)
    live = set()
    while True:
        sock, _ = listener.accept()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # A child dies with the thread that started it, so each thread stays until its child ends.
        threading.Thread(target=attend, args=(sock, live, args.max_sessions), daemon=True).start()


if __name__ == "__main__":
    main()
