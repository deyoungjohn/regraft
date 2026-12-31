# Raw logs of the runs on real GPUs

These are the files that the tests wrote on 30 and 31 December 2026, including the runs that were slow, failed or were cut off. [REPRODUCE.md](../REPRODUCE.md) says how to repeat them.

## What was changed

**In the files,** only this:

| Original | Here |
| --- | --- |
| The public IP address of a rented server in Quebec | `QUEBEC_IP` |
| The first three digits of that address, which `restore_comparison.py` printed as a name | `QUEBEC_IP` |
| Secrets, certificates and server addresses in the GitHub logs | `***`, which GitHub wrote itself while the test ran |

No key, token, host name or account name was in them. Private addresses are unchanged: `127.*`, `10.*` and `172.16.*` to `172.31.*` have no meaning outside the computer that used them. The GPU IDs are unchanged too, because they show which runs used two physical GPUs.

**Left out:** the weights files, whose SHA-256 is in the logs, and three Colab notebooks. The notebooks held a copy of the source code, which was not public yet, and notes to ourselves. Each `.txt` file in a `colab` folder is the unchanged output of one notebook cell or of the command it ran.

**Names in the logs:** `G1` and `G2` were our own milestones. "G1 test 2" is the transformer through Regraft without a kill, "G1 test 3" is random kills on two physical GPUs, and "G1 test 4" is the kernel that varies.

## The runs

| Folder | GPUs | Commit | Result |
| --- | --- | --- | --- |
| [`2026-12-30-colab-t4-first`](2026-12-30-colab-t4-first) | One Tesla T4 | `469c247` | Passed as far as it ran. Cut off: Colab deleted the machine, so the output of the fault tests is lost |
| [`2026-12-30-colab-t4-second`](2026-12-30-colab-t4-second) | One Tesla T4 | `2c8286d` | Passed |
| [`2026-12-31-colab-t4-third`](2026-12-31-colab-t4-third) | One Tesla T4 | `18ab277` | Passed. `soak_stress_unfinished.txt` was saved after 7 of 10 runs, and `soak_transformer_servers.log` holds only its last 6,000 characters |
| [`2026-12-31-two-3090s`](2026-12-31-two-3090s) | RTX 3090s in Bulgaria and Quebec | `3006fa5` | Passed, with [two very slow restores](#two-restores-took-52-and-112-seconds) |
| [`2026-12-31-two-3090s-again`](2026-12-31-two-3090s-again) | The same two | `3006fa5` | Passed. The same kill test with the same seed, then the measurements |
| [`2026-12-31-virtax-one-3090`](2026-12-31-virtax-one-3090) | The one in Quebec, from a Virtax machine | `3006fa5` | Passed |
| [`2026-12-31-virtax-different-drivers`](2026-12-31-virtax-different-drivers) | Three RTX 3090s | `049804e` | **Failed at the start, as it should.** The three servers had different driver versions, so the test refused to run |
| [`2026-12-31-virtax-three-3090s`](2026-12-31-virtax-three-3090s) | RTX 3090s in Quebec, Utah and Nevada, from Virtax machines | `049804e` | **Marked as failed.** Three of four cases passed, and [the fourth was a false alarm](#the-case-shared-is-marked-as-failed) |

All four Virtax cases, and the kills on two GPUs, ran on rented servers. The T4 runs had two server processes on one GPU, over `127.0.0.1`.

### Two restores took 52 and 112 seconds

In [`two-3090s/g1/004-kills/stats`](2026-12-31-two-3090s/g1/004-kills/stats), look for `restore_ms` 52248 and 111634. Both restored a 37.6 MB checkpoint from Bulgaria to Quebec. They ended with the right data.

**We do not know the cause.** Minutes later the same amount took 4 to 7 seconds, with Regraft and with plain TCP ([`restore_comparison.txt`](2026-12-31-two-3090s/restore_comparison.txt)). The kill test with the same seed then had restores of 6.5 and 4.3 seconds ([`kills_stats`](2026-12-31-two-3090s-again/kills_stats)). [`ss.txt`](2026-12-31-two-3090s-again/ss.txt) has the state of the TCP connections during that second test. There is none for the slow restores.

### The case `shared` is marked as failed

In [`run-52925301753.log`](2026-12-31-virtax-three-3090s/run-52925301753.log), `fork-1-copied-connection-unused` and `fork-2-copied-connection-unused` failed. All three machines had the right weights. The check was wrong: it read a counter of sent segments in the fork, and the fork's kernel also counts segments that it cannot send. That log itself shows only that the forks received nothing on the copied connection.

A separate test without a GPU counted the packets outside the machines, and none from a fork reached the server ([`copied-connection.txt`](2026-12-31-virtax-three-3090s/copied-connection.txt), an extract). `deploy/virtax/copied.sh` repeats it, and the check in `forks.sh` is corrected.

## Where each number in the README comes from

"T4" and "3090" say on which GPU to repeat it. The commands need the set-up in [REPRODUCE.md](../REPRODUCE.md). `CONFIG` is `--config tests/work/config.json` on one computer, or [a config for two rented servers](../tests/README.md#on-rented-servers).

### Test results

| README | Log | Command |
| --- | --- | --- |
| Two RTX 3090s, 10 random kills, same weights | [`g1.txt`](2026-12-31-two-3090s/g1.txt), [`hashes.txt`](2026-12-31-two-3090s/hashes.txt), GPU IDs in [`gpus.txt`](2026-12-31-two-3090s/gpus.txt) | `python3 tests/g1.py CONFIG --seed 1372390899`, two servers |
| "A second run gave the same result" | [`g1-again.txt`](2026-12-31-two-3090s-again/g1-again.txt), [`g1_hashes.txt`](2026-12-31-two-3090s-again/g1_hashes.txt) | The same |
| Virtax, two kills and a point, all 10 copies the same | [`run-52925301753.log`](2026-12-31-virtax-three-3090s/run-52925301753.log), "Case: hooks" and "Case: no-hooks" | **Rented GPU** workflow, `forks` |
| Hooks off, connection still in use | The same log, "Case: shared" | The same |
| A point during training, and one fork | [`run.log`](2026-12-31-virtax-one-3090/run.log) | **Rented GPU** workflow, `gpu` |
| Transformer, 100 kills, 50 during a checkpoint | [`soak_transformer.txt`](2026-12-31-colab-t4-third/soak_transformer.txt). An earlier run: [44 during a checkpoint](2026-12-30-colab-t4-second/soak_transformer.txt) | `python3 tests/soak.py CONFIG --steps 1500` |
| tinygrad, 40 kills, 19 during a checkpoint | [`soak_tinygrad.txt`](2026-12-31-colab-t4-third/soak_tinygrad.txt) | `python3 tests/soak.py CONFIG --program tinygrad --steps 1500 --kills 40 --checkpoint-kills 8` |
| Random valid calls, 100 kills, 62 during a checkpoint | [`soak_stress.txt`](2026-12-30-colab-t4-second/soak_stress.txt) | `python3 tests/soak.py CONFIG --program stress --stress-steps 3000` |
| Varying kernel caught 5 of 5 times | [`g1.txt`](2026-12-31-two-3090s/g1.txt) | `python3 tests/g1.py CONFIG --only vary` |
| Log entry removed, checkpoint damaged, 20 of 20 each | [`faults.txt`](2026-12-30-colab-t4-second/faults.txt) | `python3 tests/faults.py CONFIG --steps 400` |

### Measurements

| README | Log | Command |
| --- | --- | --- |
| Time per step on a T4: 32.6 ms in all three rows | [`measure.txt`](2026-12-31-colab-t4-third/measure.txt) | `python3 tests/measure.py CONFIG` |
| "An earlier run was 1% slower": 33.24 against 32.83 ms | [`measure.txt`](2026-12-30-colab-t4-second/measure.txt) | The same |
| Time per step over the internet: 12.8, 25.6, 25.4 ms | [`measure.txt`](2026-12-31-two-3090s-again/measure.txt) | The same, with the program on one server and the other server first in the config |
| Checkpoints, same computer and over the internet | The `measure.txt` of [the T4](2026-12-31-colab-t4-third/measure.txt) and of [the 3090s](2026-12-31-two-3090s-again/measure.txt) | The same |
| Recovery from a Virtax machine, 1.8 to 8.2 s | [`run-52925301753.log`](2026-12-31-virtax-three-3090s/run-52925301753.log), the table under "Case: recovery". The README has medians of its rows | **Rented GPU** workflow, `forks` |
| Training went on 5 s after the loss, and 26 to 41 s with five copies at once | The same log, lines `recovered in` | The same |
| Recovery on the program's own computer, 0.44 to 6.9 s | [`measure.txt`](2026-12-31-two-3090s-again/measure.txt), last table | `python3 tests/measure.py CONFIG` |
| The same on a T4, 1.4 and 16.8 s | [`measure.txt`](2026-12-31-colab-t4-third/measure.txt), last table | The same |
| Six recoveries over 125 ms, with 52 and 112 s | [`004-kills/stats`](2026-12-31-two-3090s/g1/004-kills/stats), then [`kills_stats`](2026-12-31-two-3090s-again/kills_stats) | `python3 tests/g1.py CONFIG --seed 1372390899` |

The passes on the CPU stand-in are not in this folder. The workflows **Reproduce without a GPU** and **Virtax** repeat them.
