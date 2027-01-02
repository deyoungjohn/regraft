# Reproduce the results

Four ways, from free and quick to the full run on three GPUs. None needs anything from us but this repository.

| | You need | Time | Cost | What it repeats |
| --- | --- | --- | --- | --- |
| [1. Without a GPU](#1-without-a-gpu) | A Linux computer, or a GitHub account | 5 to 10 minutes | Free | Kills, replay and fault checks, on a CPU stand-in |
| [2. In Virtax, without a GPU](#2-in-virtax-without-a-gpu) | A GitHub account | About 15 minutes | Free | Points and forks after the servers are gone, on a CPU stand-in |
| [3. One real GPU](#3-one-real-gpu) | A Google account, or a Linux computer with an NVIDIA GPU | Roughly 25 minutes | Free on Colab | Kills, replay and fault checks on NVIDIA's driver |
| [4. Three rented GPUs and Virtax](#4-three-rented-gpus-and-virtax) | A GitHub account and a GPU rental account | 1 to 2 hours, 20 to 50 minutes of it for the test | A few dollars at most | Everything: a Virtax machine moves between physical GPUs, and forks outlive both servers they used |

[`results/`](results/README.md) has the raw logs of our own runs, and a table that links each number in the README to its log and its command.

**The stand-in is not a GPU.** In 1 and 2, the shim, the server and Virtax are the real ones, but NVIDIA's driver is replaced by [a library](tests/standin/driver.c) that runs the GPU code on the CPU. That tests our log, replay and forks. It cannot show that NVIDIA's driver behaves as we assume, that the fixed GPU address is free on a real GPU, or how fast anything is. Only 3 and 4 show those.

## 1. Without a GPU

**On GitHub:** fork this repository and open the fork's **Actions** tab. GitHub turns workflows off in a new fork, so confirm that you want them. Then choose **Reproduce without a GPU > Run workflow**. It needs no secrets.

**On your computer:** Linux on x86_64, with Python 3.10 or later. On Ubuntu 24.04:

```
sudo apt install -y git build-essential curl openssl python3 patch
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal && . ~/.cargo/env
git clone https://github.com/deyoungjohn/regraft && cd regraft
tests/reproduce.sh --stand-in
```

It downloads Rust 1.101.0, the crates in `Cargo.lock` and NVIDIA's `cuda.h`. The end should look like this. Seeds, seconds, and the numbers of moves and rebuilds will differ:

```
SAME       932b5555a5bdc0f68b3cfa71352b0f85d9131c3bbf324072e3bb6cf65dca4727, as on an RTX 3090 in results/2026-12-31-virtax-one-3090
PASS  direct run repeats: 3.2 s
PASS  G1 test 2: transformer through libcuda.so.1 over TLS: match, 1 session(s), 3.7 s
PASS  Random kills, NOT G1 test 3 (0 different GPUs behind 2 servers): match, 10 of 10 kills hit, 9 moves between servers, 7 finished rebuilds, 9.9 s
PASS  G1 test 4: varying kernel is caught: 5 of 5 stopped with REPLAY_DIVERGED. Endings: ['stopped: REPLAY_DIVERGED']
PASS  Control: the same program with a steady kernel goes on: 5 of 5. Endings: ['finished']
PASS  drop-log-entry: 10 of 10 ended with `stopped: LOG_DAMAGED`. Endings: ['stopped: LOG_DAMAGED']
PASS  damage-checkpoint: 10 of 10 ended with `stopped: CHECKPOINT_DAMAGED`. Endings: ['stopped: CHECKPOINT_DAMAGED']
PASS  Control: the same library without a fault: 10 of 10 ended with `match`. Endings: ['match']
PASS  Silent server, freeze: 3 of 3 matched, went on 10.1 to 10.1 s after the silence began, noticed by: timeout
```

`match` means that every printed loss and the final weights are the same bytes as in a run without Regraft. "G1 test 3" is our name for the kill test on two physical GPUs, so `NOT G1 test 3` is right here.

## 2. In Virtax, without a GPU

In your fork's **Actions** tab, choose **Virtax > Run workflow**. It installs the released Virtax 0.1.27 on GitHub's runner, and needs no secrets. All steps should be green:

| Step | What it checks |
| --- | --- |
| Hooks | Virtax's three hooks reach the shim, and a program carries on through a capture, a fork, and hibernate and wake |
| Forks after the servers are gone | Two servers are killed, one before the point and one after it. The machine and four forks finish on a third with the right weights, with the hooks and without |
| Forks that go on sending on a copied connection | Virtax lets none of their packets reach the server |
| The rented GPU test | Training with a point and one fork |

To run it on your own server instead, see [`deploy/README.md`](deploy/README.md#tests). We have run it only on GitHub.

## 3. One real GPU

**On Colab:** open [the notebook](https://colab.research.google.com/github/deyoungjohn/regraft/blob/main/tests/colab.ipynb), choose **Runtime > Change runtime type > T4 GPU**, then **Runtime > Run all**. Colab does not promise a free GPU. If you get none, try later.

**On your own computer** with an NVIDIA GPU and CUDA 12.4 or later, install the tools as in 1, then:

```
tests/reproduce.sh          # roughly 25 minutes on a Tesla T4
tests/reproduce.sh --all    # roughly an hour: also tinygrad, 240 more kills, and the measurements
```

Two server processes and the program run on this one computer. Expect the lines from 1, with `20 of 20` for the faults, and four from the server's own check:

```
PASS address_10_sessions: 10/10 at 0x300000000000
PASS ptx_kernel_readback: 128 bytes matched expected SHA-256
PASS kernel_fault: error=700 ...
PASS 100k_kernels: ...
```

It does not show a move to another physical GPU, a network in between, or Virtax.

**A shorter one:** [this notebook](https://colab.research.google.com/github/deyoungjohn/regraft/blob/main/results/2027-01-01-colab-t4-after-audits/notebook.ipynb) runs the server's own check and the stress program with 100 kills, in about 10 minutes. We ran it on a Tesla T4 on 1 January 2027, from this public repository, and [all of it passed](results/2027-01-01-colab-t4-after-audits).

In December, we ran the tests of the first notebook on a T4 from [three private ones](results/README.md), before this repository was public. We have not saved a run of the first notebook itself.

## 4. Three rented GPUs and Virtax

This is the run behind the first table in the README. The Virtax machine is on a GitHub runner, which has no GPU.

1. **Fork** this repository, turn on its workflows as in 1, and clone your fork.
2. **Rent three servers with the same GPU model and the same driver version.** Compare the driver before you rent: our first three had three different ones, and [the test refused to run](results/2026-12-31-virtax-different-drivers). They need root over SSH, Ubuntu or Debian, CUDA 12.4 or later, and TCP port 7443 open. [`deploy/README.md`](deploy/README.md#gpu-server) has the settings for Vast.ai and RunPod. We used RTX 3090s from Vast.ai. Three cost about $0.73 an hour together on 1 January 2027. **Choose all three close to each other.** Ours in the United States and Canada restored in under 9 seconds. With the third server in North Macedonia, [some restores took minutes](results/README.md#restores-that-took-minutes).
3. **Set up each one** from your computer, on Windows [in WSL](deploy/README.md#windows). Each should print `10/10 sessions received 0x300000000000` and end with `Ready.`

   ```
   deploy/gpu-server/up.sh --github --address PUBLIC_IP:PORT_FOR_7443 root@PUBLIC_IP -p SSH_PORT -i ~/.ssh/id_ed25519
   ```

4. **Give your fork the settings,** with [`gh`](https://cli.github.com) signed in: `GH_REPO=YOU/regraft deploy/gpu-server/github.sh set`
5. **Run it:** **Actions > Rented GPU > Run workflow**, with the test `forks`. It should end like [ours of 1 January](results/2027-01-01-three-3090s-after-audits/run-53184190097.log), which took 49 minutes. [The one of 31 December](results/README.md#the-case-shared-is-marked-as-failed) took 19, and had a wrong check in `shared` that is corrected since:

   ```
   PASSED  hooks
   PASSED  no-hooks
   PASSED  shared
   PASSED  recovery
   ```

6. **Clean up:** `GH_REPO=YOU/regraft deploy/gpu-server/github.sh delete`, destroy the servers, and delete `~/.regraft/`.

To repeat the kill test between two GPUs outside Virtax, follow [`tests/README.md`](tests/README.md#from-one-of-the-servers), which has the set-up we used. It then says `G1 test 3: random kills`.

## What should be the same, and what will not

| | |
| --- | --- |
| **Always the same within one test** | The weights and losses of every run, killed or not. That is the claim, and the tests fail if it does not hold |
| **The same as ours, as far as we have seen** | The transformer's losses and weights, on any hardware. Its GPU code uses only operations that round in one way. See the table below |
| **The same only on the same GPU model and driver** | tinygrad's weights. Its kernels use approximate instructions |
| **Different each time** | Seeds, moments of the kills, how many fall into a checkpoint, moves, rebuilds, log entries. `--seed` repeats the random choices, but not the exact timing |
| **Different on other hardware and networks** | Every time and speed. Recovery depends on the length of the log and on the distance to the server |

The SHA-256 of the transformer's weights, `seed 1`:

| Options | SHA-256 | Seen on |
| --- | --- | --- |
| `--steps 5000 --width 40 --layers 2 --batch 2 --context 32` | `932b5555a5bdc0f68b3cfa71352b0f85d9131c3bbf324072e3bb6cf65dca4727` | RTX 3090, CPU stand-in |
| `--steps 1000` | `a47323b2615ac1f2d060f45b862c58f6b3a8b30920f4219f943ce435f54a46cf` | Tesla T4, CPU stand-in |
| `--steps 2000`, the default of `g1.py` | `3a6659af7cdd866bbdf4543f2e97146c842eb5ff68291e72260f6253da8eff4f` | RTX 3090s with drivers 595.99.02 and 610.57.04, CPU stand-in |
| `--steps 3000`, as in `forks.sh` | `4aa4000822bfb63f3c2f71cc187ed6a903277b26bba568493a5fd206c6e50298` | RTX 3090s with drivers 615.71.09 and 610.57.04, CPU stand-in |

So the CPU gives the weights that the kills and forks on real GPUs ended with. You can check that without a GPU, in about 15 minutes for every 1,000 steps on 2 CPU cores. After `tests/reproduce.sh --stand-in`, run:

```
LD_LIBRARY_PATH=tests/standin/build demo/transformer/build/transformer --out weights.bin --steps 1000 && sha256sum weights.bin
```

If `tests/reproduce.sh` says `DIFFERENT` but every test passes, Regraft did what it promises, and your GPU or driver rounds in another way than ours. Please tell us which one it is.

## What cannot be repeated exactly

- **The slow restores,** of [up to 486 seconds](results/README.md#restores-that-took-minutes). We do not know their cause. They come and go, and the results were right each time.
- **Times over the internet.** They belong to the servers and routes of that day.
- **The logs on GitHub.** GitHub deletes them after some time, so [`results/`](results/README.md) has copies.
