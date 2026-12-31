# Regraft

A virtual GPU for [Virtax](https://virtax.dev) machines that survives losing its physical GPU.

A Virtax machine has no GPU. Regraft gives it one over the network, on a server you rent. If that server dies in the middle of a job, Regraft rebuilds the same GPU state on another server. The program sees a pause, not an error, and its final results are the same, byte for byte.

Everything needed for the rebuild is in the machine's own memory, so a Virtax point includes it, and so does every fork made from that point.

```
Virtax machine, no GPU                          GPU server A (dies)
  program -> Regraft's libcuda.so.1 --- TLS --->  regraft-server
             checkpoint + log of calls    \
  regraft-guest (Virtax guest service)     \--->  GPU server B (rebuilds, carries on)
```

**Check it yourself:** [REPRODUCE.md](REPRODUCE.md) repeats these results without a GPU, on one free GPU, or on three rented ones. [`results/`](results/README.md) has the raw logs and shows which one is behind each number here.

## What has been shown, and where

| | On real GPUs | On a CPU stand-in for the GPU |
| --- | --- | --- |
| Random server kills, moving between two servers | **Passed** on two physical GPUs. The program ran directly on one of the two servers, not in a Virtax machine | Passed |
| A program in a Virtax machine trains on a remote GPU | **Passed** | Passed |
| A point is taken during training, and the original and a fork both finish with the right weights | **Passed**, with the GPU server still running | Passed |
| The server is killed while a program in a Virtax machine uses it | **Passed.** Training went on on a second server 5 s after the loss | Passed |
| Four forks of one point carry on after both original servers are gone | **Passed.** The original and all four forks finished on a third server, each in its own session | Passed |
| The same with Virtax's hooks turned off | **Passed** | Passed |
| Hooks off, and the original still uses the connection that two forks copied | All three finished with the right weights. The log says `FAILED` because [a check gave a false alarm](#a-false-alarm-in-the-log) | Passed |

The results on real GPUs are from [before the final security changes](#test-results). The last four rows ran on three rented RTX 3090s, from Virtax machines on a GitHub runner ([log](results/2026-12-31-virtax-three-3090s/run-52925301753.log)).

The stand-in runs the same shim, server and Virtax, with a driver that computes on the CPU. It shows how points and forks behave. It does not show that a real GPU does the same.

"Right weights" always means the same bytes as a run that nothing interrupted.

## How it works

- **The shim** is a `libcuda.so.1` that takes the place of NVIDIA's driver library. It writes every call to a log, then sends it to the GPU server. From time to time it copies the used GPU memory back into the machine, checks its SHA-256, and cuts the log.
- **The GPU server** starts one process for each connection and keeps nothing that is needed later.
- **After a loss,** the shim connects to the next server with the same GPU model, driver and CUDA version. It restores the checkpoint and replays the log.
- **Addresses stay valid** because every session gets its GPU memory at the same fixed address, and the shim hands out the addresses inside it.
- **Replay is checked.** The shim keeps a hash of every result the program has read. If a replayed result differs, it stops with a clear error and does not continue with wrong data.

### What it does with Virtax

- **`regraft-guest` is a Virtax guest service.** Before a capture, it has the shim finish its message and close the connection, so no copy starts with a live one. After a fork or a wake, the shim opens its own session and rebuilds.
- **There is a backup for a lost hook.** If two copies do share a connection, TLS, a checksum over all requests and a timeout are there to make the shim drop it and rebuild. In our tests, every such fork gave up its copy after the 10 s timeout and rebuilt.
- **Virtax itself is not modified.** Everything here ran on the released version 0.1.27, on x86_64.

[`PROTOCOL.md`](PROTOCOL.md) has the details.

## Try it without a GPU

This runs the kill and fault tests on the CPU stand-in, in about 5 to 10 minutes. It needs Linux on x86_64, `rustup`, a C compiler, `make`, `curl`, `openssl`, `patch` and Python 3.10 or later.

```
tests/reproduce.sh --stand-in
```

It trains a small transformer directly, then through Regraft, then through Regraft with 10 random server kills, and compares the weights. Then it checks that a kernel with varying results, a missing log entry and a damaged checkpoint are all caught. [REPRODUCE.md](REPRODUCE.md#1-without-a-gpu) has the install commands and the expected output.

## Run it with GPUs

1. **Set up the servers.** You need two with the same GPU model and driver version, CUDA 12.4 or later, and root access over SSH. Run this once for each. It prints the settings the shim needs, for all servers so far:

   ```
   deploy/gpu-server/up.sh root@203.0.113.7 -p 22011 -i ~/.ssh/id_ed25519
   ```

2. **Start a Virtax machine** with the shim and the guest service. [`deploy/README.md`](deploy/README.md) has the images, the options for `vx machine create`, and a GitHub workflow that trains on your GPU server from a Virtax machine on a GitHub runner.

3. **Run your program.** It needs no changes if it uses only the [supported calls](#supported-calls). Outside Virtax, run `cargo build --release --locked`, install `target/release/libcuda.so` in a folder as `libcuda.so.1` and point `LD_LIBRARY_PATH` at it.

Choose servers close to the machine. [The measurements](#over-the-internet) show why.

[`tests/README.md`](tests/README.md) explains the kill, fault and speed tests, on one GPU or on two servers.

## Supported calls

23 calls of the CUDA driver API, for one GPU, one context and one stream. GPU programs must be PTX text. Any other call returns `CUDA_ERROR_NOT_SUPPORTED` and its name is printed once.

<details>
<summary>The list</summary>

`cuInit`, `cuDriverGetVersion`, `cuDeviceGetCount`, `cuDeviceGet`, `cuDeviceGetName`, `cuCtxCreate_v2`, `cuCtxSetCurrent`, `cuCtxDestroy_v2`, `cuMemAlloc_v2`, `cuMemFree_v2`, `cuMemsetD8_v2`, `cuMemsetD32_v2`, `cuMemcpyHtoD_v2`, `cuMemcpyDtoH_v2`, `cuMemcpyDtoD_v2`, `cuModuleLoadData`, `cuModuleGetFunction`, `cuLaunchKernel`, `cuModuleUnload`, `cuCtxSynchronize`, `cuStreamCreate`, `cuStreamSynchronize`, `cuStreamDestroy_v2`

</details>

## Demo programs

- **A transformer** written for this project directly on the driver API. It has 1.26 million parameters and uses 37.6 MB of GPU memory.
- **[tinygrad](https://github.com/tinygrad/tinygrad) 0.10.0,** a framework we did not write, training a small convolutional network. **This is patched tinygrad, not the original.** [`cuda.patch`](demo/tinygrad/cuda.patch) replaces the CUDA calls that Regraft does not support, for example how kernel arguments are passed and how data is copied to the GPU. [`demo/README.md`](demo/README.md#second-program-patched-tinygrad) lists every change.

## Test results

Measured on 30 and 31 December 2026, before the final security changes, at the commits listed in [`results/README.md`](results/README.md). Since then, sessions start in another way and the GPU server runs as its own user. The kill, fork and fault tests passed again on the CPU stand-in at `f128126`. The tests on real GPUs have not been repeated yet.

| Test | GPUs | Result |
| --- | --- | --- |
| Transformer on one server, 10 random kills, sessions moving between that server and one in another country | Two RTX 3090s | Same weights. A second run gave the same result |
| Transformer in a Virtax machine, two kills and a point between them, then the original and four forks. Once with the hooks and once without | Three RTX 3090s | All 10 copies had the same weights |
| Transformer, 100 random kills, 50 of them during a checkpoint | One Tesla T4 | 10 of 10 runs had the same weights |
| Patched tinygrad, 40 random kills, 19 during a checkpoint | One Tesla T4 | 4 of 4 runs had the same weights |
| Random valid calls, 100 kills, 62 during a checkpoint | One Tesla T4 | 10 of 10 runs had the same output |
| A kernel whose results vary, with a kill | Two RTX 3090s | Caught 5 of 5 times |
| A log entry removed, or a checkpoint damaged, on purpose | One Tesla T4 | Each caught 20 of 20 times |

On the single T4, both servers shared one GPU.

The transformer's weights also came out the same on the T4, the RTX 3090s and the CPU stand-in, wherever we compared the same options ([table](REPRODUCE.md#what-should-be-the-same-and-what-will-not)). Its GPU code uses only operations that round in one way. Regraft does not promise this for other programs.

## Measurements

All with the transformer above, which reads one result from the GPU every 10 steps. They too are from before the security changes. "Connect" under [Recovery](#recovery) includes the start of a session, which has changed since.

### Time per training step

Median of three runs of 1,000 steps each.

| | Direct GPU | Remote, no log | Remote, log and checkpoints |
| --- | --- | --- | --- |
| Same computer (Tesla T4) | 32.6 ms | 32.6 ms | 32.6 ms |
| Over the internet, 125 ms round trip (RTX 3090) | 12.8 ms | 25.6 ms | 25.4 ms |

The log and the checkpoints cost nothing measurable here. An earlier run on a T4 was 1% slower through Regraft. The distance costs much more: the extra time is about one round trip for each read. A program that reads more often loses more.

### Checkpoints

| Size | Same computer (Tesla T4) | Over the internet (RTX 3090) |
| --- | --- | --- |
| 15.2 MB | 0.18 s, 684 Mbit/s | 1.8 s, 69 Mbit/s |
| 25.2 MB | 0.45 s, 445 Mbit/s | 2.3 s, 87 Mbit/s |
| 37.6 MB | 0.63 s, 478 Mbit/s | 3.0 s, 100 Mbit/s |

Medians of three checkpoints on the same computer. Over the internet, each size is a single checkpoint.

### Recovery

"Restore" includes loading the GPU program again.

**From a Virtax machine,** over the internet, between rented RTX 3090s. Medians of three recoveries for each row:

| Checkpoint restored | Log entries replayed | Connect | Restore | Replay | In all |
| --- | --- | --- | --- | --- | --- |
| 37.6 MB | 4,606 to 7,086 | 0.43 s | 0.66 s | 0.69 s | 1.8 s |
| None | 14,180 to 15,361 | 0.44 s | 0.06 s | 1.8 s | 2.3 s |
| None | 33,076 to 34,257 | 0.45 s | 0.06 s | 3.8 s | 4.4 s |
| None | 67,325 to 69,687 | 0.44 s | 0.06 s | 7.7 s | 8.2 s |

**Many forks at once are slower.** When the original and four forks all rebuilt on one GPU at the same time, each needed 26 to 41 s for 55,507 log entries.

**To a server on the program's own computer** (RTX 3090). One recovery for each row:

| Checkpoint restored | Log entries replayed | Connect | Restore | Replay | In all |
| --- | --- | --- | --- | --- | --- |
| 37.6 MB | 1,181 | 0.22 s | 0.08 s | 0.14 s | 0.44 s |
| None | 8,275 | 0.21 s | 0 s | 0.93 s | 1.1 s |
| None | 24,809 | 0.22 s | 0 s | 2.7 s | 3.0 s |
| None | 60,239 | 0.24 s | 0 s | 6.6 s | 6.9 s |

Replay takes longer on a slower computer. With a Tesla T4 in Colab, the first row took 1.4 s and the last 16.8 s.

### Over the internet

Recoveries over a longer distance, with a round trip of 125 ms. These are all six to the distant server in the two kill tests with RTX 3090s:

| Checkpoint restored | Log entries replayed | Connect | Restore | Replay |
| --- | --- | --- | --- | --- |
| None | 18,329 | 0.65 s | 0.58 s | 4.1 s |
| 37.6 MB | 11,820 | 0.62 s | **52 s** | 1.7 s |
| 37.6 MB | 63,828 | 0.65 s | **112 s** | 12.8 s |
| None | 18,329 | 0.64 s | 0.25 s | 3.8 s |
| 37.6 MB | 11,820 | 0.58 s | 6.5 s | 1.6 s |
| 37.6 MB | 78,603 | 0.59 s | 4.3 s | 8.8 s |

**We do not know why two restores were so slow.** The second test repeated the first with the same random seed, and it did not happen again. Every recovery ended with the right data.

### A false alarm in the log

In the case `shared`, the hooks are off and no server is killed, so two forks start with a copy of a connection that the original still uses. All three machines finished with the right weights, and the original kept its connection. The run was still marked as failed, because the kernel of each fork had counted at least one sent TCP segment on the copied connection. Neither fork received anything on it.

A [separate test](results/2026-12-31-virtax-three-3090s/copied-connection.txt) with four forks and a program that never stops sending showed what happens to such packets. Each fork got two packets out in its first moments, and Virtax's host dropped them, so they did not reach the server. After that, the fork's own kernel refused to send, but still counted each try. The check is corrected since, and `deploy/virtax/copied.sh` repeats the separate test.

This protection comes from Virtax, not from Regraft. We tested it with Virtax 0.1.27 on one Virtax server, and not with a fork that starts on another one.

## Limits

- Regraft is for one trusted user. GPU servers run whatever GPU code they are sent, so everyone who has the secret must be trusted. The server runs as its own user, not as root, but a flaw in it or in NVIDIA's compiler could still reach its key, the secrets and other sessions.
- Without the secret, nobody gets a session or GPU memory. A flood of connections can still slow down or break off new sessions. Let only known addresses reach port 7443 if your provider allows it.
- One session holds at most 4,096 modules and 256 MiB of PTX. One more fails with CUDA's "out of memory".
- Another user in a Virtax machine can delay Regraft's hooks by up to 4.5 seconds, but cannot make them fail.
- A point of a running machine contains Regraft's secret, like everything else in its memory. Share points only with people who may use your GPU servers.
- It protects against losing the GPU server. If the machine dies, work since its last point is lost.
- Replay differences are caught only if they change something the program has already read.
- Matching results are promised only on the same GPU model and driver version.
- PyTorch does not work.
- GPU code cannot use `.global` variables, `malloc` or `printf`, and a program gets at most 256 MiB of GPU memory.
- After a point is taken, the original machine also reconnects and rebuilds, so its GPU work can pause for about 2 seconds plus one rebuild.

## What is new

An unmodified Virtax machine continues on another GPU server, using only what the machine itself holds. We found no other entry in the Virtax Holiday Hackathon that recovers from sudden GPU server loss. [The first table](#what-has-been-shown-and-where) says what has run on real GPUs.

Everything in this repository was built during the hackathon, from 30 December 2026. tinygrad is not part of it: a script downloads it and applies our patch.

## Related work

Regraft did not invent GPU failover, and it is not the first GPU support for Virtax. It contains no code from these projects.

| Project | What it does |
| --- | --- |
| [`virtax-gpu`](https://github.com/wezn/virtax-gpu) | GPU forks, fixed GPU addresses and PyTorch, on a modified ARM64 Virtax |
| [`vxgpu`](https://github.com/iulio/vxgpu) | GPU virtualization for Virtax machines, with copy-on-write GPU memory |
| [PhoenixOS](https://arxiv.org/abs/2405.12079) | Checkpoints and restores GPU programs while they run |
| [`cuda-checkpoint`](https://github.com/NVIDIA/cuda-checkpoint) | NVIDIA's tool to checkpoint and restore the CUDA state of a process |
| [Cricket](https://github.com/RWTH-ACS/cricket) | Runs CUDA programs on remote GPUs, with checkpoint and restart |

## Repository

| Folder | Contents |
| --- | --- |
| [`PROTOCOL.md`](PROTOCOL.md) | The contract between all parts |
| `proto/` | Message encoding, shared by shim and server |
| `shim/` | `libcuda.so.1`: log, checkpoint, replay |
| `server/` | GPU server, one process per connection |
| `guest/` | `regraft-guest`, the Virtax guest service |
| `demo/` | Demo programs |
| `tests/` | Kill, replay and fault tests |
| [`results/`](results/README.md) | Raw logs of the runs on real GPUs |
| `deploy/` | Machine image, GPU server setup, CI |

## Licence

[MIT](LICENSE)
