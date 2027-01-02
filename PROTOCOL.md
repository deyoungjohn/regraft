# Regraft protocol, version 1

This file is the contract between the shim (`libcuda.so.1`), the GPU server, the guest service and the tests. Each can be built from this file alone. **Must** marks a requirement.

The `proto/` crate implements sections 2 to 4, and `proto/vectors.txt` holds one example of every message as hex. If the crate and this file disagree, this file wins and the crate has a bug.

| Constant | Value |
| --- | --- |
| Protocol version | `1` |
| Arena base address | `0x300000000000` |
| Arena length | 256 MiB (`0x10000000`) |
| Default port | 7443 |
| Dead-server timeout | **10 s of silence** (section 6) |
| Oldest accepted CUDA version | 12.4 (`cuDriverGetVersion` returns `12040` or more) |

## 1. Connection

- TCP with `TCP_NODELAY` on both sides, then TLS 1.3 only.
- The server's certificate is signed by a private CA. The shim trusts only the CA file it was given, and always checks the certificate against the DNS name `regraft-server`, whatever address it dialled. All servers have that name, so the CA file says which CA belongs to which server: for an address in a line `# server HOST:PORT`, written as in `REGRAFT_SERVERS`, the shim trusts only the next certificate. For any other address it trusts all in the file.
- The secret is 32 random bytes, sent in `HELLO` inside TLS. The server must compare it in constant time and must never print it.
- **One connection is one session.** There is no resume message. When a connection ends, the server process for it exits and its GPU state is gone.
- The shim ends a session by closing the connection. There is no goodbye message.
- Take TLS randomness from the operating system for each connection. Forked machines share the memory of any random generator that lives in the process, so a process-local generator would repeat itself.

## 2. Frames

Every message is one frame: a 24-byte header, then the payload. All integers are little-endian and unsigned. There is no padding except the reserved fields shown.

| Offset | Size | Field | Meaning |
| --- | --- | --- | --- |
| 0 | 4 | `length` | Payload bytes, header not included |
| 4 | 2 | `type` | Message type, section 3 |
| 6 | 2 | `reserved` | 0 |
| 8 | 8 | `seq` | See below |
| 16 | 4 | `chain` | See below |
| 20 | 4 | `reserved` | 0 |

**`seq`.** The shim numbers its frames 0, 1, 2 and so on, starting again at 0 with `HELLO` in every session. A reply carries the `seq` of the request it answers. The server must reject a frame whose `seq` is not the next one.

**`chain`.** The shim sends 0. In every reply, the server puts the CRC-32 (the zlib and IEEE one, starting at 0) of all shim frames in this session, headers included, from `HELLO` up to and including the request being answered. The shim keeps the same running value. If they differ, the server has not seen what this shim sent, so the shim must drop the connection and rebuild. This catches a machine and its fork both using one old connection.

**Strings** (`str` below) are a 2-byte length followed by that many UTF-8 bytes, with no terminator.

| Limit | Value |
| --- | --- |
| Data in one `PUT` or `DATA` | 1 MiB (1,048,576 bytes) |
| PTX in one `LOAD` | 16 MiB |
| Any payload | 16 MiB + 64 bytes. Check `length` before allocating. Until the server has checked the secret, it takes in at most the 64 bytes of `HELLO`, and answers a longer first frame with `BAD_FRAME` as soon as it has the header |
| Packed kernel arguments | 32,764 bytes |
| Requests waiting for a reply | 64 digest reads, or 1 of anything else |
| Modules in one session | 4,096, with 256 MiB of PTX in total. For one more, `LOAD` fails with the non-fatal CUDA error 2, out of memory. The server keeps every module until the session ends |

## 3. Messages

| Type | Name | From | Reply |
| --- | --- | --- | --- |
| `0x01` | `HELLO` | Shim | `WELCOME` |
| `0x02` | `LOAD` | Shim | `LOADED` |
| `0x03` | `SET` | Shim | None |
| `0x04` | `PUT` | Shim | None |
| `0x05` | `COPY` | Shim | None |
| `0x06` | `RUN` | Shim | None |
| `0x07` | `GET` | Shim | `DATA` frames, then `DONE` |
| `0x08` | `CHECKPOINT` | Shim | `DATA` frames, then `DONE` |
| `0x09` | `SYNC` | Shim | `SYNCED` |
| `0x81` | `WELCOME` | Server | |
| `0x82` | `LOADED` | Server | |
| `0x87` | `DATA` | Server | |
| `0x88` | `DONE` | Server | |
| `0x89` | `SYNCED` | Server | |
| `0x8E` | `ALIVE` | Server | |
| `0x8F` | `ERROR` | Server | Replaces the reply |

The server handles requests strictly in order, on one CUDA stream. Every address range must be non-empty and lie inside the arena, except where noted.

### HELLO, 64 bytes

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Magic: `REGRAFT` and a zero byte |
| 8 | 4 | Protocol version |
| 12 | 4 | Reserved, 0 |
| 16 | 32 | Secret |
| 48 | 8 | Wanted base address |
| 56 | 8 | Wanted arena length |

`HELLO` must be the first frame, and is sent once. The shim waits for `WELCOME` before sending more. The magic and version keep these offsets in every future version.

### WELCOME

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Protocol version |
| 4 | 4 | CUDA version, from `cuDriverGetVersion` |
| 8 | 8 | Base address received |
| 16 | 8 | Arena length |
| 24 | 16 | Session ID, random, for logs only |
| 40 | `str` | GPU model, from `cuDeviceGetName` |
| | `str` | NVIDIA driver version, such as `580.82.07`, from `nvmlSystemGetDriverVersion` |

Before sending `WELCOME`, the server must have the whole arena mapped at the wanted address **and set to zero**. Without that, memory the program never wrote would differ between servers.

### LOAD

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Module ID |
| 4 | rest | PTX text, with no zero byte. The server adds the terminator |

### LOADED

| Size | Field |
| --- | --- |
| 4 | Module ID |
| 4 | Number of kernels, then for each kernel: |
| `str` | Name |
| 4 | Packed argument size: the end of the last argument, or 0 |
| 4 | Number of arguments, then for each: 4-byte offset, 4-byte size |

- Kernels must be sorted by the bytes of their names. A kernel's position in this list, from 0, is its **kernel index**.
- Names come from `cuModuleGetFunctionCount`, `cuModuleEnumerateFunctions` and `cuFuncGetName`. Offsets and sizes come from `cuFuncGetParamInfo`, called with rising indexes until it returns `CUDA_ERROR_INVALID_VALUE`.
- The shim compares the sizes with the ones in the PTX, because it copies that many bytes out of the program's memory. If they differ, it stops with `PROTOCOL_BUG`. If it cannot read a kernel's arguments in the PTX, `cuModuleGetFunction` returns `CUDA_ERROR_NOT_SUPPORTED` for that kernel.
- After a rebuild, the reply must equal the first one byte for byte. If not, the shim stops with `REPLAY_DIVERGED`.

The server must refuse PTX with `UNSUPPORTED_PTX` in these cases, after removing comments:

| PTX contains | Why |
| --- | --- |
| A module variable in `.global` or `.common` | It lives outside the arena, so a checkpoint would silently lose it |
| `.extern`, except the function `__assertfail` | `malloc` and `vprintf` keep state outside the arena |
| `.func` with the name `malloc`, `free` or `vprintf` | The same. NVIDIA's compiler finds these functions without `.extern` too |
| A control character other than tab, line feed, form feed and carriage return, also in a comment | NVIDIA's compiler takes 0x1A for a space. A check that does not would read other words |
| `.func` with a name that starts with `__cuda_syscall` | NVIDIA's compiler leaves any such name to the driver, so the function may keep state too |

For the first case, look for the directive `.global` or `.common` where the word before it is not `.ptr`. Instructions such as `ld.global.f32` and arguments such as `.param .u64 .ptr .global .align 4 x` are allowed. NVIDIA's compiler needs no space around a directive, so `.visible.global.u32 x` and `.align 0x4.global .u32 x` must be refused too. In a string, a backslash does not stop a quote from ending it. This also refuses constant tables in `.global`, which is stricter than necessary but safe.

### SET, 24 bytes

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Address |
| 8 | 8 | Count, in elements |
| 16 | 4 | Value |
| 20 | 4 | Element width: 1 (`cuMemsetD8`) or 4 (`cuMemsetD32`, address must be a multiple of 4) |

### PUT

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Address |
| 8 | rest | 1 byte to 1 MiB of data |

### COPY, 24 bytes

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Destination |
| 8 | 8 | Source |
| 16 | 8 | Length. The two ranges must not overlap |

### RUN

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Module ID |
| 4 | 4 | Kernel index |
| 8 | 12 | Grid size x, y, z |
| 20 | 12 | Block size x, y, z |
| 32 | 4 | Shared memory bytes (`sharedMemBytes`) |
| 36 | 4 | Argument length. Must equal the kernel's packed argument size |
| 40 | rest | Arguments, each at its offset from `LOADED`, with gaps set to zero |

### GET, 24 bytes

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Address |
| 8 | 8 | Length |
| 16 | 4 | Flags: bit 0 is `DIGEST`. Other bits are 0 |
| 20 | 4 | Reserved, 0 |

With `DIGEST`, the server sends only `DONE`. Replay uses this to check old reads without downloading them again.

### CHECKPOINT, 8 bytes

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | Used length. The server returns the arena from its base to here. 0 is allowed |

### DATA and DONE

| Message | Offset | Size | Field |
| --- | --- | --- | --- |
| `DATA` | 0 | 8 | Offset from the start of the requested range |
| | 8 | rest | Data |
| `DONE` | 0 | 8 | Total length of the range |
| | 8 | 32 | SHA-256 of the whole range |

Pieces arrive in order without gaps. All are exactly 1 MiB, except that the last may be shorter. The shim must check the SHA-256 before using the data.

### SYNC, SYNCED and ALIVE

All three have an empty payload. For `GET`, `CHECKPOINT` and `SYNC`, the server must wait for all earlier GPU work and check it for errors before it replies.

`ALIVE` is not a reply. Its `chain` is 0 and is not checked, and its `seq` is the last request the server finished. The shim may receive it at any time after `WELCOME`, even between `DATA` frames, and only uses it to reset the timeout.

### ERROR

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | `seq` of the request that failed, or `0xFFFFFFFFFFFFFFFF` if unknown |
| 8 | 2 | Domain: 1 is CUDA, 2 is Regraft |
| 10 | 2 | 1 if fatal, 0 if not |
| 12 | 4 | Code: the `CUresult` number, or a code from section 5 |
| 16 | `str` | Message for people |

## 4. IDs and addresses

| ID | Chosen by | Rule |
| --- | --- | --- |
| Module ID | Shim | Counts up from 1. Never reused in the program's life, even after a failed load. The same after every rebuild, which leaves out modules that are gone. The server refuses an ID that is not higher than the last one with `BAD_ARGUMENT` |
| Kernel index | Server | Position in the sorted `LOADED` list |
| GPU address | Shim | Absolute, inside the arena, aligned to at least 256 bytes. `cuMemAlloc` and `cuMemFree` send nothing |
| Log index | Shim | Counts up from 0 and never restarts. Not sent |
| Handles the program sees | Shim | `CUcontext`, `CUmodule`, `CUfunction` and `CUstream` values are the shim's own and never reach the server |

**Used length** is the highest end address ever allocated, minus the base. It must never shrink, even after a free, because freed memory can be reused and read.

`cuModuleUnload` sends nothing. The module stays loaded on the server, and the shim stops reloading it once no log entry refers to it.

## 5. Errors

**An error in a request with no reply is reported on the next request that has one.** After the first fatal error, the server runs nothing more in that session. It ignores requests that have no reply, and answers all others with that same `ERROR`.

| Error from CUDA in | Fatal |
| --- | --- |
| `LOAD` | No. The module does not exist, and the session continues |
| Anything else | Yes |

| Code | Regraft error | Fatal | What the shim does |
| --- | --- | --- | --- |
| 1 | `BAD_FRAME`: broken framing, order, `seq` or limit | Yes, and the server closes | Stops with `PROTOCOL_BUG` |
| 2 | `BAD_VERSION` | Yes, closes | Tries the next server |
| 3 | `BAD_SECRET` | Yes, closes | Tries the next server |
| 4 | `NO_ADDRESS`: the arena could not be placed | Yes, closes | Tries the next server |
| 5 | `NO_GPU`: no usable GPU, or CUDA older than 12.4 | Yes, closes | Tries the next server |
| 6 | `BUSY`: too many sessions | Yes, closes | Tries the next server |
| 7 | `UNSUPPORTED_PTX` | No | Returns `CUDA_ERROR_NOT_SUPPORTED` from `cuModuleLoadData` |
| 8 | `BAD_ARGUMENT`: range outside the arena, unknown module or kernel, wrong size | Yes | Stops with `PROTOCOL_BUG`. The shim checks all of these first |
| 9 | `INTERNAL`: a fault in the server itself | Yes, closes | Treats the server as dead |

`BAD_FRAME` may be sent without a request. Its `chain` is 0 and is not checked.

### What the program sees

| Event | Result |
| --- | --- |
| Fatal CUDA error from a live server | That `CUresult`, from the call that received it and from every later call. **No failover** |
| Dead server | Nothing. The call takes longer |
| Shim stops | `CUDA_ERROR_UNKNOWN` (999) from that call and every later one, and one line on stderr |
| Unsupported CUDA call | `CUDA_ERROR_NOT_SUPPORTED` (801), and `regraft: unsupported call: NAME` on stderr the first time |

When the shim stops, the stderr line is exactly `regraft: stopped: REASON: details`. Tests match on the reason:

| Reason | Meaning |
| --- | --- |
| `REPLAY_DIVERGED` | A replayed result differs from what the program already saw |
| `CHECKPOINT_DAMAGED` | The stored checkpoint no longer matches its SHA-256 |
| `LOG_DAMAGED` | A log entry is missing or altered |
| `NO_SERVER` | No usable server was found within the limits in section 6, or a setting in section 8 is missing or refused |
| `PROTOCOL_BUG` | The two sides disagree about this file |

## 6. Timeouts

| Timer | Value | Kept by |
| --- | --- | --- |
| **Dead server** | **10 s** without receiving a byte while a reply is due, or, while sending, without receiving a byte or the socket accepting one | Shim |
| `ALIVE` | Send when 1 s has passed since the last frame sent and any request is unfinished | Server |
| TCP connect | 5 s | Shim |
| From TCP connected to `WELCOME` | 20 s | Shim |
| From TCP accepted to a full `HELLO` | 10 s | Server |
| Client does not read | 60 s for one `DATA` frame, 10 s for any other, then close the connection | Server |
| Stuck GPU | 60 s with no GPU work finishing, then close the connection | Server |
| Rebuild attempts | 10 in a row without completing one, then `NO_SERVER`. Pause 1 s after each pass through the server list | Shim |

A closed connection, a TLS failure or a wrong `chain` counts as a dead server at once.

**Why 10 s is safe.** The timeout must be longer than the slowest demo kernel, but the shim may also queue many kernels before one read, and the whole queue can take longer than any fixed limit. `ALIVE` solves this: silence then means a dead server, however long the queue is. The server must wait by polling (`cuEventQuery` or `cuStreamQuery`) so that it can send `ALIVE`, and must also check the timer between requests.

One blocking driver call can still delay `ALIVE`. So **no single kernel in the demos may run longer than 2 s, and no single module may take longer than 5 s to compile.**

There is no limit on how long an idle session may stay open.

**When queues are full.** With 4,096 GPU operations unfinished, or 16 `PUT`s, the server reads no more until one finishes. It keeps sending `ALIVE`, so the shim waits instead of dropping the connection.

## 7. Server behaviour

1. A parent process accepts connections and starts one child per connection, passing it the socket. It reads nothing from the socket itself.
2. The child does the TLS handshake and checks `HELLO`, with the secret. **Until then it uses no GPU and no session.**
3. It then asks the parent for a session. If all are taken, it answers `BUSY`.
4. It forks a process that sets up CUDA, reserves the arena with `cuMemAddressReserve`, maps it with `cuMemCreate`, `cuMemMap` and `cuMemSetAccess`, and clears it. That process inherits the connection, sends `WELCOME` and serves the session. The child closes its own copy of the connection and waits.
5. If the new process was given another address, it exits without having used the connection, and the child forks again, up to five times in total. The fifth answers `NO_ADDRESS`. Before each new try, a mapping of random size moves the process's other memory.
6. If the parent or the child dies, the processes below it must die too (`PR_SET_PDEATHSIG`). Killing the parent then behaves like losing the server.
7. For each session it prints `session ID pid PID` to stdout, with the process from step 4, so that tests can kill either that or the parent.
8. It writes no session data to disk.
9. At most 64 connections may wait at steps 1 and 2. For one more, the server closes the oldest one of the address that has the most, where all IPv6 addresses of a /64 count as one. No address is refused as such, because forks may share one.
10. It refuses to start if other users can read the `--key` or `--secrets` file, or if its group can write to it. It overwrites the secrets in memory once `HELLO` is checked, before it runs any GPU code for the client. That includes the secret that the client sent. It issues no TLS session tickets.
11. It logs at most 10 lines a minute about connections that have not shown a secret, whatever address they come from, and counts the rest. Otherwise anyone who reaches the port could fill the disk.

```
regraft-server --listen 0.0.0.0:7443 --cert FILE --key FILE --secrets FILE [--max-sessions 8]
```

The secrets file has one secret per line, as 64 hex digits. Blank lines and lines starting with `#` are ignored. The server finds the driver with `dlopen("libcuda.so.1")`.

## 8. Shim behaviour

**Normal work**

1. Check the arguments locally. Then add the entry to the log, and only then send it.
2. For a read, check the SHA-256 and store it in the log before returning data to the program.
3. Record which log entries are **confirmed**, meaning a later successful reply covers them.
4. A host-to-GPU copy over 1 MiB becomes several `PUT` entries. A zero-length call succeeds without sending anything.
5. Each log entry holds its log index and a checksum of its contents. Both are checked on replay, so a missing entry is always caught, even if no result would change.

**Checkpoint,** when the log reaches 64 MiB, or earlier if the shim chooses: send `CHECKPOINT`, write into the unused slot, check the SHA-256, switch slots, then cut the log. If anything fails before the switch, the old slot and the full log still stand.

**Rebuild,** after a dead server, starting from the next server in the list and wrapping round:

1. Connect, send `HELLO`, and compare GPU model, driver version and CUDA version with those of the first session. All three must be equal. If not, try the next server.
2. Send `LOAD` for every kept module, in ID order, and compare the replies. If one is an `ERROR`, such as out of memory, try the next server.
3. Check the stored checkpoint's SHA-256. Send it with `PUT`. Then `GET` the same range with `DIGEST` and compare again.
4. Replay the log in order. Send each logged read as a `GET` with `DIGEST` and compare it with the stored hash.
5. Send any unanswered request again, then continue.

If the server dies during a rebuild, start again at step 1 with the next server. A CUDA error during replay means `REPLAY_DIVERGED` if the failed entry was confirmed. Otherwise, the program receives it as a normal error.

**Settings**

| Variable | Meaning |
| --- | --- |
| `REGRAFT_SERVERS` | `host:port`, separated by commas, in order of preference |
| `REGRAFT_CA_FILE` | CA certificates, PEM. A line `# server HOST:PORT` before one ties it to that server, section 1 |
| `REGRAFT_SECRET_FILE` | This machine's secret, 64 hex digits. Its file mode matters, see below |
| `REGRAFT_LOG_LIMIT_MIB` | Default 64 |
| `REGRAFT_CHECKPOINT_SECS` | Default 30. After a read or sync, take a checkpoint if the oldest log entry is at least this old and 20 times as old as the last checkpoint took. 0 leaves only the size limit |
| `REGRAFT_STANDBY` | `on` keeps a second server ready, section 12. Default `off` |
| `REGRAFT_LOG` | `off` disables the log and recovery, for measurements only |
| `REGRAFT_STATS` | File that receives one JSON object per line, below |
| `REGRAFT_RUN_DIR` | Default `/run/regraft` |
| `REGRAFT_FAULT` | Only with the Cargo feature `fault-injection`: `drop-log-entry` or `damage-checkpoint`, applied once, at the next rebuild |

The shim connects at the first call that needs a server, not when it is loaded.

**The secret file's mode.** The shim refuses the file, like the server its own, if other users have any access to it or if its group can write to it, as with `0644` or `0660`. The program then gets `CUDA_ERROR_UNKNOWN` (999) from its first call and every later one, and one line on stderr, `regraft: stopped: NO_SERVER: ` and the reason. The shim contacts no server. With `0640` or `0440`, where the group can only read the file, it prints a warning and goes on. `0600` and `0400` are right.

**Stats lines** have `event` and `t_ms` (monotonic clock), plus:

| `event` | Other fields |
| --- | --- |
| `checkpoint_begin` | `bytes`. Written just before `CHECKPOINT` is sent, once queued kernels have finished. Written again if the connection is lost and the transfer starts over |
| `checkpoint_end` | `bytes`, `ms`: only the transfer that succeeded, without waiting for queued kernels or rebuilding |
| `server_lost` | `reason` |
| `rebuilt` | `server`, `connect_ms`, `restore_ms`, `replay_ms`, `entries`. With `"standby":1`, a second server took over: there was no rebuild, `replay_ms` is the wait and `entries` is what it still had to do |
| `moved` | `server`, `pause_ms`, `entries`: what the new server still had to do when the program stopped for it |
| `standby_ready` | `server`, `ms` since the connection began |
| `standby_lost` | `server`, `reason`. The program goes on without it |

## 9. Points, forks and hibernation

The shim listens on a Unix socket, `$REGRAFT_RUN_DIR/PID.sock`. If another user has taken that name, it is `PID-RANDOM.sock`, with 16 random hex digits. From the moment the socket exists, only root and the program's own user can connect to it, whatever the program's umask is. The socket of `regraft-guest` itself, on which Virtax's init calls it, is private in the same way. `regraft-guest` connects to every socket there at once, sends one line and waits for the line `ok`. Sockets that refuse the connection belong to dead processes and are skipped. So are links of both kinds, even if a file is swapped for one at the last moment, and sockets that another user than the file's owner listens on. For users other than root and the one `regraft-guest` runs as, it asks at most 64 sockets each and 256 in all, and waits at most 1 s, and one that fails is logged and does not fail the hook. So they cannot use up the 2 s hold of root's shims, below.

| Line | What the shim does before answering `ok` |
| --- | --- |
| `before-capture` | Finish sending the current frame, but wait at most 3 s, close the connection, and start a **hold** |
| `after-start-from-point` | End the hold, drop any connection, and allow a rebuild |
| `after-wake` | The same |

The socket also takes two lines that are not hooks, section 12: `move HOST:PORT` and `move-status`.

**The hold.** For 2 s after `before-capture`, the shim must not open a connection. A program that needs a reply waits. Without a hold, the program's next call would reconnect before the capture happens, and the copy would contain a live connection after all. The original machine gets no hook when a capture ends, so for it the hold ends by time.

`ok` after a start or wake means the shim will rebuild. It does not mean the rebuild is finished. Virtax waits 5 s for each hook answer, so the shim must answer within 4 s.

**If a hook is lost,** two copies may hold the same connection. The shim is still protected: TLS rejects bytes from two diverging senders, `chain` rejects a reply to someone else's request, and the timeout ends a connection that no longer leads anywhere. In all three cases the shim rebuilds.

## 10. Known limits

- A kernel that writes past its own allocations but inside the arena may touch memory above the used length. A checkpoint does not save that memory.
- A replay difference is caught only if it changes a result that the program has read.
- `cuLaunchKernel` returns before the server has seen the launch. A launch that NVIDIA's driver would reject at once, such as one with too large a block, is reported later and ends the session. The shim catches what it can locally: a zero grid or block size returns `CUDA_ERROR_INVALID_VALUE` and sends nothing.
- Any client with the secret can run any GPU code on the server.
- Without the secret, nobody gets a session or GPU memory. A flood of new connections can still cost the server's CPU time and slow down or break off new sessions. It takes many addresses, or more connections per second than the server can start processes for. Sessions that already run keep their connections. Let only known addresses reach the port where the provider allows it.
- On Linux with HMM (NVIDIA's open kernel modules, driver 535 or later), GPU code can read and write all memory of the process that runs it. Then a client with the secret needs no flaw to take the server's key and act as the server's user. The server logs a warning in each such session. `options nvidia_uvm uvm_disable_hmm=1` in `/etc/modprobe.d/` turns HMM off, but only whoever controls the computer can set it, which a rented container does not.
- `deploy/gpu-server/` runs the server as a user of its own, not as root. A flaw in the server or in NVIDIA's compiler, used by someone with the secret, could still reach the server's key, the other clients' secrets and other sessions, which all belong to that user.
- Any user in a machine can delay its hooks by 1 s, with a socket that never answers, but cannot make them fail that way. Hundreds of thousands of files in `$REGRAFT_RUN_DIR` delay them too, because `regraft-guest` reads the whole folder first: 500,000 took about 1 s. Millions could make a hook fail. For the same reason, a hook succeeds although a real program of such a user did not answer. That program is still protected as in section 9, under "If a hook is lost".
- The shim trusts its server to be honest about being alive. `ALIVE` keeps a call waiting for as long as it arrives, because a long queue of kernels is normal and a limit would end programs that work. So a hostile server can make a call wait for ever. It could also return wrong results.
- The shim keeps its secret in memory, because every rebuild needs it. So a point of a running machine holds the secret, like the rest of the program's memory.

## 11. Changing this file

Any change to bytes on the wire needs a new protocol version. The server accepts exactly one version.

## 12. A second server that follows the program

With `REGRAFT_STANDBY=on`, or after `move HOST:PORT`, a thread in the shim keeps a copy of the GPU state on a second server while the program runs. On the wire this is an ordinary session, so the protocol version stays the same.

1. It connects and compares GPU model, driver and CUDA version, as for a rebuild.
2. At the program's next call, it gets the modules, the checkpoint and the log. It restores them as for a rebuild. The checkpoint is shared, not copied.
3. From then on, the shim hands it a copy of every log entry, and it repeats each one. It compares every read, as a `GET` with `DIGEST`, with the hash of what the program saw. At each checkpoint it compares the hash of the whole used memory too.
4. Once it has caught up, the second server is ready.

**A move** goes through at a call of the program, once the copy is close behind: at most 1 MiB and 1,000 entries, with its last `SYNC` answered within 0.5 s. A copy on a busy GPU may never get there, so after 15 s the move takes it as it is. The program then waits until the new server has done every entry and answered one more `SYNC`. Only then does the shim close the old session. If that takes over 15 s, or anything goes wrong before, the program stays where it is. A move that is not through after 10 minutes has failed.

**A lost server** is replaced in the same way, if the second one follows the program by then. If that one gets nothing done for 15 s, or there is none, the shim closes the second session, which frees it, and rebuilds as in section 8.

**The second server is never trusted more than a rebuild.** It is dropped if it is lost, if a hash differs, if more than twice the log limit waits for it, or if it still reads a checkpoint whose memory is needed for the next one. So at most two checkpoints are in memory, as without it. While it reads one, the shim postpones those that are only due by age. The program does not notice. The log and the checkpoint are kept as always, so a rebuild stays possible at any time. After 5 s, the shim starts again with the next server in the list.

**Hooks** close both connections (section 9). Each fork makes a second session of its own, once its program has its own server again.

**To move,** run `regraft-guest move HOST:PORT` in the machine. It sends `move HOST:PORT` to every shim of root and of its own user, asks `move-status` until each says `moved` or `failed`, and prints that. The server does not have to be in `REGRAFT_SERVERS`. The shim adds it to its list after the move, or when the old server is lost before. It still needs a certificate from the same CA and the machine's secret.

**What it costs:** the second server does all the work too, each call is sent twice, and every program takes two sessions.

**Limits:** a program that makes no GPU call does not move until its next one. A program that computes other results on each run cannot be followed. Programs that take more sessions than the servers have may keep each other from getting a second one.
