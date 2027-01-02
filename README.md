# Regraft

A remote GPU runtime for [Virtax](https://virtax.dev) machines that survives losing the GPU server.

Built for the [Virtax Holiday Hackathon](https://virtax.dev/hackathon/).

**[Watch the demo video](https://youtu.be/ZDqzEhM5MQo):** we kill two GPU servers, and the original machine and four forks finish on a third with the same weights. The [log of that run](results/2027-01-02-film/run-53293109484.log) is in this repository.

A Virtax machine has no GPU. Regraft gives a program in it a small part of CUDA over the network, on a server you rent. If that server dies in the middle of a job, Regraft rebuilds the same GPU state on a matching server and the program carries on, with the same final results, byte for byte.

| | |
| --- | --- |
| **What runs** | Programs that use [23 calls of the CUDA driver API](#supported-calls), one GPU and at most 256 MiB of its memory. We ran our own transformer and a [patched tinygrad](#demo-programs). PyTorch does not work |
| **What it costs** | One network round trip for each result that the program reads. With a read every 10 steps, our transformer took 2 to 2.9 times as long over the internet, and no longer on the same computer |
| **How long a loss takes** | In our last runs, 3 to 30 seconds for one program over the internet, and 10 more if the server just goes silent. With five copies recovering at once, [up to 10 minutes](#many-forks-at-once) |
| **Changing servers on purpose** | [One command](#move-a-running-program) moves a running program to another GPU server. New on 2 January, and so far tried on one real GPU only |
| **When it stops** | If no matching server is left, or if the GPU does not give the same results again. The program then gets a CUDA error, not wrong data |

Everything needed for the rebuild is in the machine's own memory, so a Virtax point includes it, and so does every fork made from that point.

```
Virtax machine, no GPU                          GPU server A (dies)
  program -> Regraft's libcuda.so.1 --- TLS --->  regraft-server
             checkpoint + log of calls    \
  regraft-guest (Virtax guest service)     \--->  GPU server B (rebuilds, carries on)
```

**Try it now, in about 10 minutes:** [open this notebook in Google Colab](https://colab.research.google.com/github/deyoungjohn/regraft/blob/main/results/2027-01-01-colab-t4-after-audits/notebook.ipynb), choose a T4 GPU, and run all cells. It kills GPU servers 100 times under running programs, on a free GPU. You need only a Google account.

**Check it yourself:** [REPRODUCE.md](REPRODUCE.md) repeats these results without a GPU, on one free GPU, or on three rented ones. [`results/`](results/README.md) has the raw logs and shows which one is behind each number here.

## What has been tested

On rented GPUs, with the code of 1 January. Moves and the standby came after that, and [have their own tests](#move-a-running-program). Both are off unless you ask for them. "Same" means the same bytes as a run that nothing interrupted.

| Claim | Evidence on real GPUs | Keep in mind |
| --- | --- | --- |
| Training survives random server kills | 10 kills, moving between two RTX 3090s in different cities: same weights ([log](results/2027-01-01-three-3090s-after-audits/server1/g1.txt)) | The program ran on one of the servers, not in a Virtax machine |
| It works from a Virtax machine | The server was killed during training, and training went on on a second one 6 to 7 s later ([log](results/2027-01-01-three-3090s-after-audits/run-53184190097.log)). A day later, **a person stopped the server by hand,** and it took 12 s, with 100,385 logged calls to replay ([log](results/2027-01-02-film/run-53293109484.log)) | |
| Forks outlive every server they used | One server was killed before a point and one after it. The original and four forks finished on a third: same weights, with Virtax's hooks and without (the first log). With the hooks, it worked again when a person stopped both servers (the second log) | Some of these copies took [minutes to recover](#many-forks-at-once) |
| It holds at any moment, also during a checkpoint | Random valid calls, 100 kills, 65 during a checkpoint: same output in 10 of 10 runs ([log](results/2027-01-01-colab-t4-after-audits/soak_stress.txt)) | Two servers on one Tesla T4, one commit before the other rows |
| It works with a framework we did not write | Patched tinygrad, 6 kills: same weights in 2 of 2 runs ([log](results/2027-01-01-three-3090s-after-audits/server1/soak-tinygrad.txt)) | It needs our [patch](demo/tinygrad/cuda.patch) |
| Wrong replays are caught | A kernel with varying results was stopped 5 of 5 times ([log](results/2027-01-01-three-3090s-after-audits/server1/g1.txt)) | Only if the program had already read a result that changed |

**Tested only without a GPU,** on a [stand-in](REPRODUCE.md#1-without-a-gpu) that runs the GPU code on the CPU: a server that goes silent instead of closing its connections, as after a power cut. All 10 runs had the same weights, and went on 10.1 s after the silence began (`tests/silent.py`).

**Longer tests** with 100 kills of the transformer and 40 of tinygrad, and with damaged logs and checkpoints, passed on a real GPU before our security audits, but were not repeated there since. [`results/`](results/README.md) lists every run with its commit, also those that failed.

## How it works

- **The shim** is a `libcuda.so.1` that takes the place of NVIDIA's driver library. It writes every call to a log, then sends it to the GPU server. When the log is at least 30 seconds old, it copies the used GPU memory back into the machine at the next read, checks its SHA-256, and cuts the log. Large checkpoints come less often, and a log that grows too large brings one sooner.
- **The GPU server** starts one process for each connection and keeps nothing that is needed later.
- **After a loss,** the shim connects to the next server with the same GPU model, driver and CUDA version. It restores the checkpoint and replays the log. It notices a closed connection at once, and a silent server after 10 seconds.
- **Without a matching server,** it goes through its list again, with a pause of a second. After 10 failed attempts in a row, the program gets a CUDA error. A server with another GPU model, driver or CUDA version is never used.
- **Addresses stay valid** because every session gets its GPU memory at the same fixed address, and the shim hands out the addresses inside it.
- **Replay is checked.** The shim keeps a hash of every result the program has read. If a replayed result differs, it stops with a clear error and does not continue with wrong data.

### What it does with Virtax

- **`regraft-guest` is a Virtax guest service.** Before a capture, it has the shim finish its message and close the connection, so no copy starts with a live one. After a fork or a wake, the shim opens its own session and rebuilds.
- **There is a backup for a lost hook.** If two copies do share a connection, TLS, a checksum over all requests and a timeout are there to make the shim drop it and rebuild. In our tests, every such fork gave up its copy after the 10 s timeout and rebuilt.
- **Virtax itself is not modified.** Everything here ran on the released version 0.1.27, on x86_64.

[`PROTOCOL.md`](PROTOCOL.md) has the details.

## Move a running program

```
regraft-guest move 203.0.113.9:7443
```

Run in the machine, this moves its programs to another GPU server while they run. The server may be one that you rented a minute ago: it does not have to be in the settings. It needs the same GPU model, driver and CUDA version, a certificate from your CA, and the machine's secret.

- **The new server catches up first.** It restores the checkpoint while the program goes on, and then repeats each call that the program makes. Every result the program has read is compared, and at each checkpoint the whole GPU memory.
- **The program waits only for what is left,** and then the old connection is closed. If anything goes wrong before that, or the wait would be over 15 s, the program stays where it is.
- **With `REGRAFT_STANDBY=on`, a second server always follows.** If the first one dies, the program goes on with the second and needs no rebuild. It costs a second GPU, because the second server does all the work too. If it is not ready, or its results differ, the usual rebuild is still there.

| Tested | Where | Result |
| --- | --- | --- |
| 5 moves, and 5 kills with a second server ready | One Tesla T4, two servers on it | Same weights, no rebuild ([log](results/2027-01-02-live-colab-t4-after-reviews)) |
| Kills of either server at any moment | The same | Same output in 2 of 2 runs, 8 takeovers and 3 rebuilds |
| The older tests: random kills, a kernel that varies, damaged logs and checkpoints | The same | All passed |
| Move a machine and two forks, and lose two servers with one ready | Virtax machines, with GPU servers on the CPU stand-in | Same weights in all of them (`deploy/virtax/forks.sh --stand-in move standby`) |

**This is new, and the numbers are from one shared GPU.** The program waited 1.3 s for a move and 2.3 s for a takeover (medians), and at most 9.1 s. That is no faster than a rebuild there, because the second server did all its work on the same GPU and lagged behind. **Not tested yet: two physical GPUs, and the internet between them.** Two reviews found eight faults in the first version, and these tests ran after they were fixed. [Before that](results/README.md), the same tests had passed in longer runs, and [a first try](results/2027-01-02-live-colab-t4-first) had failed because kills came faster than a rebuild.

## Try it without a GPU

This runs the kill and fault tests on the CPU stand-in, in about 5 to 10 minutes. It needs Linux on x86_64, `rustup`, a C compiler, `make`, `curl`, `openssl`, `patch` and Python 3.10 or later.

```
tests/reproduce.sh --stand-in
```

It trains a small transformer three times and compares the weights: without Regraft, with Regraft, and with Regraft while 10 server kills happen at random moments. Then it checks that a kernel with varying results, a missing log entry and a damaged checkpoint are all caught. [REPRODUCE.md](REPRODUCE.md#1-without-a-gpu) has the install commands and the expected output.

## Run it with GPUs

1. **Set up the servers.** You need two with the same GPU model and driver version, CUDA 12.4 or later, and root access over SSH. Run this once for each. It prints the settings the shim needs, for all servers so far:

   ```
   deploy/gpu-server/up.sh root@203.0.113.7 -p 22011 -i ~/.ssh/id_ed25519
   ```

2. **Start a Virtax machine** with the shim and the guest service. [`deploy/README.md`](deploy/README.md) has the images, the options for `vx machine create`, and a GitHub workflow that trains on your GPU server from a Virtax machine on a GitHub runner.

3. **Run your program.** It needs no changes if it uses only the [supported calls](#supported-calls). Outside Virtax, run `cargo build --release --locked`, install `target/release/libcuda.so` in a folder as `libcuda.so.1` and point `LD_LIBRARY_PATH` at it.

Choose servers close to the machine. [The measurements](#many-forks-at-once) show why.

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

## Same bytes, and when

Regraft promises the same results only on the same GPU model and driver version, and for a program that gives the same results each time. Our transformer's weights came out the same on a T4, on RTX 3090s and on the CPU stand-in ([table](REPRODUCE.md#what-should-be-the-same-and-what-will-not)), because its GPU code uses only operations that round in one way.

## Measurements

All with the transformer above, which reads one result from the GPU every 10 steps. Those marked "31 December" are from before the security audits.

### Time per training step

Median of three runs of 1,000 steps each.

| | Direct GPU | Remote, no log | Remote, log and checkpoints |
| --- | --- | --- | --- |
| Same computer (Tesla T4), 31 December | 32.6 ms | 32.6 ms | 32.6 ms |
| Over the internet, 125 ms round trip (RTX 3090), 31 December | 12.8 ms | 25.6 ms | 25.4 ms |
| Over the internet, 232 ms round trip (RTX 3090), 1 January | 12.5 ms | 36.4 ms | 36.0 ms |

**The distance is what costs time:** over the internet, a step took 2 to 2.9 times as long. The extra time is about one round trip for each read, and this program reads only every 10 steps. By that rule, one that reads every step would wait a whole round trip in each: about 20 times as long as directly, at 232 ms. We have not measured that, nor a program that uses close to 256 MiB.

The log and the checkpoints add nothing measurable to that. An earlier run on a T4 was 1% slower through Regraft.

### Checkpoints

| Size | Same computer (Tesla T4), 31 December | 125 ms round trip (RTX 3090), 31 December | 232 ms round trip (RTX 3090), 1 January |
| --- | --- | --- | --- |
| 15.2 MB | 0.18 s, 684 Mbit/s | 1.8 s, 69 Mbit/s | 2.5 s, 48 Mbit/s |
| 25.2 MB | 0.45 s, 445 Mbit/s | 2.3 s, 87 Mbit/s | 2.9 s, 70 Mbit/s |
| 37.6 MB | 0.63 s, 478 Mbit/s | 3.0 s, 100 Mbit/s | 3.4 s, 89 Mbit/s |

Medians of three checkpoints on the same computer. Over the internet, each size is a single checkpoint.

### Recovery

"Restore" includes loading the GPU program again.

**From a Virtax machine,** over the internet, between rented RTX 3090s, on 1 January. Medians of three recoveries for each row:

| Checkpoint restored | Log entries replayed | Connect | Restore | Replay | In all |
| --- | --- | --- | --- | --- | --- |
| 37.6 MB | 6,968 to 8,149 | 0.40 s | 2.1 s | 0.93 s | 3.4 s |
| None | 15,361 to 16,542 | 0.39 s | 0.10 s | 2.2 s | 2.7 s |
| None | 34,257 | 0.40 s | 0.10 s | 4.1 s | 4.6 s |
| None | 68,506 to 69,687 | 0.39 s | 0.10 s | 7.8 s | 8.3 s |

With other servers on 31 December, the first row took 1.8 s, and the others about the same as here.

**To a server on the program's own computer** (RTX 3090), on 31 December. One recovery for each row:

| Checkpoint restored | Log entries replayed | Connect | Restore | Replay | In all |
| --- | --- | --- | --- | --- | --- |
| 37.6 MB | 1,181 | 0.22 s | 0.08 s | 0.14 s | 0.44 s |
| None | 8,275 | 0.21 s | 0 s | 0.93 s | 1.1 s |
| None | 24,809 | 0.22 s | 0 s | 2.7 s | 3.0 s |
| None | 60,239 | 0.24 s | 0 s | 6.6 s | 6.9 s |

Replay takes longer on a slower computer. With a Tesla T4 in Colab, the first row took 1.4 s and the last 16.8 s.

### Many forks at once

**This is the slowest case, and it can take minutes.** After a point, the original and four forks all rebuild on the third server at the same time, each with a 37.6 MB checkpoint and 50,000 to 100,000 log entries. Seconds until each could go on:

| Third server | With the hooks | Without the hooks |
| --- | --- | --- |
| Nevada, 31 December | 27, 28, 36, 40, 41 | 7.7, 29, 29, 29, 38 |
| North Macedonia, 1 January | 53, 55, 55, **251**, **577** | 15, 23, 23, **218**, **470** |
| Another rented server, 2 January | 47, 60, 60, 61, 61 | Not run |

On 2 January, nearly all of it was replay: five logs of about 100,000 calls at once, on one GPU. On 1 January, most of the extra time went into restoring the checkpoint, up to 486 s. On 31 December, two restores from Bulgaria to Quebec took 52 and 112 s, and the same test later took 4 to 7 s. **We do not know why some restores are so slow.** Every one ended with the right data. [`results/README.md`](results/README.md#restores-that-took-minutes) has the details.

### If two copies share a connection

With the hooks off and the server still running, a fork starts with a copy of a connection that the original still uses. In our runs, both forks gave up their copy and rebuilt, and the original kept its connection. A [separate test](results/2026-12-31-virtax-three-3090s/copied-connection.txt) showed that Virtax's host drops what a fork sends on such a connection, so it does not reach the server. `deploy/virtax/copied.sh` repeats it.

This protection comes from Virtax, not from Regraft. We tested it with Virtax 0.1.27 on one Virtax server, and not with a fork that starts on another one.

## Limits

- Regraft is for one trusted user. GPU servers run whatever GPU code they are sent, so everyone who has the secret must be trusted. The server runs as its own user, not as root, but a flaw in it or in NVIDIA's compiler could still reach its key, the secrets and other sessions.
- Without the secret, nobody gets a session or GPU memory. A flood of connections can still slow down or break off new sessions. Let only known addresses reach port 7443 if your provider allows it.
- One session holds at most 4,096 modules and 256 MiB of PTX. One more fails with CUDA's "out of memory".
- Another user in a Virtax machine can delay Regraft's hooks by about 1 second, and could make one fail by filling its folder with millions of files.
- A point of a running machine contains Regraft's secret, like everything else in its memory. Share points only with people who may use your GPU servers.
- A program that makes no GPU call moves only at its next one. Every program with a second server takes two sessions.
- If a server cannot load the program's GPU code during a rebuild, for example because its GPU memory is full, the program stops, although another server could do it.
- Servers trust every secret they were given, and the machine trusts every server's certificate at any address. Delete old secrets from `/opt/regraft/secrets` by hand, and old certificates from `ca.pem`, above all after giving a rented server back.
- Recovery over the internet can take minutes, above all with [many forks at once](#many-forks-at-once).
- It protects against losing the GPU server. If the machine dies, work since its last point is lost.
- Replay differences are caught only if they change something the program has already read.
- Matching results are promised only on the same GPU model and driver version.
- PyTorch does not work.
- GPU code cannot use `.global` variables, `malloc` or `printf`, and a program gets at most 256 MiB of GPU memory.
- After a point is taken, the original machine also reconnects and rebuilds, so its GPU work can pause for about 2 seconds plus one rebuild.

## What is new

An unmodified Virtax machine continues on another GPU server, using only what the machine itself holds. [This table](#what-has-been-tested) says what has run on real GPUs.

Everything in this repository was built during the hackathon, from 30 December 2026. tinygrad is not part of it: a script downloads it and applies our patch.

## Related work

Research projects and NVIDIA have worked on saving and moving GPU state before. Regraft contains none of their code.

| Project | What it does |
| --- | --- |
| [PhoenixOS](https://arxiv.org/abs/2405.12079) | Checkpoints and restores GPU programs while they run |
| [`cuda-checkpoint`](https://github.com/NVIDIA/cuda-checkpoint) | NVIDIA's tool to checkpoint and restore the CUDA state of a process |
| [Cricket](https://github.com/RWTH-ACS/cricket) | Runs CUDA programs on remote GPUs, with checkpoint and restart |

## Repository

| Folder | Contents |
| --- | --- |
| [`REPRODUCE.md`](REPRODUCE.md) | Four ways to repeat the results, from no GPU to three |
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
