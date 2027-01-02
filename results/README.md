# Raw logs of the runs on real GPUs

These are the files that the tests wrote from 30 December 2026 to 2 January 2027, including the runs that were slow, failed or were cut off. [REPRODUCE.md](../REPRODUCE.md) says how to repeat them.

## What was changed

**In the files,** only this:

| Original | Here |
| --- | --- |
| The public IP address of a rented server in Quebec | `QUEBEC_IP` |
| The first three digits of that address, which `restore_comparison.py` printed as a name | `QUEBEC_IP` |
| The public address and port of a rented server in Virginia | `SERVER_2:PORT` |
| Secrets, certificates and server addresses in the GitHub logs | `***`, which GitHub wrote itself while the test ran |

No key, token, host name or account name was in them. Private addresses are unchanged: `127.*`, `10.*` and `172.16.*` to `172.31.*` have no meaning outside the computer that used them. The GPU IDs are unchanged too, because they show which runs used two physical GPUs.

**Left out:** the weights files, whose SHA-256 is in the logs, and three Colab notebooks from December. Those held a copy of the source code, which was not public yet, and notes to ourselves. Each `.txt` file in a `colab` folder is the unchanged output of one notebook cell or of the command it ran. In `server1/`, folders got the name of their test instead of a date, and `exit 0` or `exit 1` is the exit code, which was added to the output.

**Names in the logs:** `G1` and `G2` were our own milestones. "G1 test 2" is the transformer through Regraft without a kill, "G1 test 3" is random kills on two physical GPUs, and "G1 test 4" is the kernel that varies.

## The runs

| Folder | GPUs | Commit | Result |
| --- | --- | --- | --- |
| [`2026-12-30-colab-t4-first`](2026-12-30-colab-t4-first) | One Tesla T4 | `469c247` | Passed as far as it ran. Cut off: Colab deleted the machine, so the output of the fault tests is lost |
| [`2026-12-30-colab-t4-second`](2026-12-30-colab-t4-second) | One Tesla T4 | `2c8286d` | Passed |
| [`2026-12-31-colab-t4-third`](2026-12-31-colab-t4-third) | One Tesla T4 | `18ab277` | Passed. `soak_stress_unfinished.txt` was saved after 7 of 10 runs, and `soak_transformer_servers.log` holds only its last 6,000 characters |
| [`2026-12-31-two-3090s`](2026-12-31-two-3090s) | RTX 3090s in Bulgaria and Quebec | `3006fa5` | Passed, with [two very slow restores](#restores-that-took-minutes) |
| [`2026-12-31-two-3090s-again`](2026-12-31-two-3090s-again) | The same two | `3006fa5` | Passed. The same kill test with the same seed, then the measurements |
| [`2026-12-31-virtax-one-3090`](2026-12-31-virtax-one-3090) | The one in Quebec, from a Virtax machine | `3006fa5` | Passed |
| [`2026-12-31-virtax-different-drivers`](2026-12-31-virtax-different-drivers) | Three RTX 3090s | `049804e` | **Failed at the start, as it should.** The three servers had different driver versions, so the test refused to run |
| [`2026-12-31-virtax-three-3090s`](2026-12-31-virtax-three-3090s) | RTX 3090s in Quebec, Utah and Nevada, from Virtax machines | `049804e` | **Marked as failed.** Three of four cases passed, and [the fourth was a false alarm](#the-case-shared-is-marked-as-failed) |
| [`2027-01-01-colab-t4-after-audits`](2027-01-01-colab-t4-after-audits) | One Tesla T4 | `390b956` | Passed. The server's own check, and the stress program with 100 kills |
| [`2027-01-01-three-3090s-after-audits`](2027-01-01-three-3090s-after-audits) | RTX 3090s in California, Virginia and North Macedonia | `2f6678b` | **Every kill and fork test passed,** some with [very slow restores](#restores-that-took-minutes). The measurements [stopped early](#the-measurements-of-1-january-stopped-early) |
| [`2027-01-02-film`](2027-01-02-film) | Three rented RTX 3090s, driver 610.57.04 | `2f445c5` | Passed. The case `hooks`, and **a person stopped both servers by hand** |
| [`2027-01-02-live-colab-t4-first`](2027-01-02-live-colab-t4-first) | One Tesla T4 | `d467ac9` | Moves and takeovers passed. **The random kills failed,** because they came faster than a rebuild |
| [`2027-01-02-live-colab-t4`](2027-01-02-live-colab-t4) | One Tesla T4 | `17bcb59` | Passed. Moves, takeovers, and kills of either server at any moment |
| [`2027-01-02-live-colab-t4-after-reviews`](2027-01-02-live-colab-t4-after-reviews) | One Tesla T4 | `5720f35` | Passed. The same after two reviews changed the code, and the older kill and fault tests |

**The runs of 1 and 2 January came after the security audits.** `2f6678b` is the last change to the shim, the server and the guest service before moves and the standby, so `2f445c5` has the same ones. `390b956` is one change earlier. What was not repeated on a real GPU since: the 100 kills of the transformer, the 40 of tinygrad (6 were repeated), and the removed log entry and damaged checkpoint. The last two passed again on a T4 at `5720f35`, with 20 runs each.

All four Virtax cases, and the kills on two GPUs, ran on rented servers. The T4 runs had two server processes on one GPU, over `127.0.0.1`.

### Restores that took minutes

**31 December: 52 and 112 seconds.** In [`two-3090s/g1/004-kills/stats`](2026-12-31-two-3090s/g1/004-kills/stats), look for `restore_ms` 52248 and 111634. Both restored a 37.6 MB checkpoint from Bulgaria to Quebec. They ended with the right data.

**We do not know the cause.** Minutes later the same amount took 4 to 7 seconds, with Regraft and with plain TCP ([`restore_comparison.txt`](2026-12-31-two-3090s/restore_comparison.txt)). The kill test with the same seed then had restores of 6.5 and 4.3 seconds ([`kills_stats`](2026-12-31-two-3090s-again/kills_stats)). [`ss.txt`](2026-12-31-two-3090s-again/ss.txt) has the state of the TCP connections during that second test. There is none for the slow restores.

**1 January: up to 486 seconds.** In the cases `hooks` and `no-hooks`, the original and four forks restore the same 37.6 MB checkpoint to one server at the same time. Seconds for each, from the lines `recovered in`:

| Third server | `hooks` | `no-hooks` | Log |
| --- | --- | --- | --- |
| Nevada, 31 December | 1.4, 1.6, 4.3, 7.8, 8.5 | 1.0, 1.2, 1.4, 1.4, 8.5 | [`run-52925301753.log`](2026-12-31-virtax-three-3090s/run-52925301753.log) |
| North Macedonia, 1 January | 32, 35, 37, 191, 486 | 5.5, 6.2, 6.5, 144, 393 | [`run-53184190097.log`](2027-01-01-three-3090s-after-audits/run-53184190097.log) |

Restores to the other two servers took 1.7 to 2.7 seconds in the same run. Every copy ended with the right weights. All the slow ones went to the third server, but **we have not found out why they were slow,** and nobody recorded the state of the connections.

tinygrad was slow on 1 January too: its two restores of 4 MB to Virginia took 26 and 29 seconds, and each run of 3,000 steps about 27 minutes ([`stats`](2027-01-01-three-3090s-after-audits/server1/soak-tinygrad)). The restore also loads the GPU program again.

### The measurements of 1 January stopped early

`measure.py` ended with `STOPPED: the kill came too late` ([`measure.txt`](2027-01-01-three-3090s-after-audits/server1/measure.txt)). Its recovery test is only 70 steps long, and over a round trip of 232 ms the program had finished before the kill reached the server. The test could not be carried out, which is not a wrong result. The step times and checkpoints were measured before that. Recovery times are in the case `recovery` of the GitHub log instead.

### The case `shared` is marked as failed

In [`run-52925301753.log`](2026-12-31-virtax-three-3090s/run-52925301753.log), `fork-1-copied-connection-unused` and `fork-2-copied-connection-unused` failed. All three machines had the right weights. The check was wrong: it read a counter of sent segments in the fork, and the fork's kernel also counts segments that it cannot send. That log itself shows only that the forks received nothing on the copied connection.

A separate test without a GPU counted the packets outside the machines, and none from a fork reached the server ([`copied-connection.txt`](2026-12-31-virtax-three-3090s/copied-connection.txt), an extract). `deploy/virtax/copied.sh` repeats it, and the check in `forks.sh` is corrected. **With the corrected check, `shared` passed on 1 January** ([log](2027-01-01-three-3090s-after-audits/run-53184190097.log)).

## Where each number in the README comes from

"T4" and "3090" say on which GPU to repeat it. The commands need the set-up in [REPRODUCE.md](../REPRODUCE.md). `CONFIG` is `--config tests/work/config.json` on one computer, or [a config for two rented servers](../tests/README.md#on-rented-servers).

### Test results

| README | Log | Command |
| --- | --- | --- |
| **After the audits:** two RTX 3090s, 10 random kills, same weights | [`g1.txt`](2027-01-01-three-3090s-after-audits/server1/g1.txt), [`hashes.txt`](2027-01-01-three-3090s-after-audits/server1/hashes.txt), GPU IDs in [`g1.json`](2027-01-01-three-3090s-after-audits/server1/g1/g1.json) | `python3 tests/g1.py CONFIG --seed 3735409123`, two servers |
| **After the audits:** all four Virtax cases | [`run-53184190097.log`](2027-01-01-three-3090s-after-audits/run-53184190097.log) | **Rented GPU** workflow, `forks` |
| **After the audits:** both servers stopped by a person, then the original and four forks on a third | [`run-53293109484.log`](2027-01-02-film/run-53293109484.log). The stops are at `NOW STOP SERVER` | **Rented GPU** workflow, `film` |
| **After the audits:** tinygrad, 6 kills, 2 during a checkpoint | [`soak-tinygrad.txt`](2027-01-01-three-3090s-after-audits/server1/soak-tinygrad.txt) | `python3 tests/soak.py CONFIG --program tinygrad --kills 6 --checkpoint-kills 2 --kills-per-run 3`, two servers |
| **After the audits:** random valid calls, 100 kills, 65 during a checkpoint | [`soak_stress.txt`](2027-01-01-colab-t4-after-audits/soak_stress.txt) | [The notebook](2027-01-01-colab-t4-after-audits/notebook.ipynb), or `python3 tests/soak.py CONFIG --program stress --stress-steps 3000` |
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
| Time per step and checkpoints over 232 ms: 12.5, 36.4, 36.0 ms | [`measure.txt`](2027-01-01-three-3090s-after-audits/server1/measure.txt), round trip in [`rtt.txt`](2027-01-01-three-3090s-after-audits/server1/rtt.txt) | The same |
| Checkpoints, same computer and over the internet | The `measure.txt` of [the T4](2026-12-31-colab-t4-third/measure.txt) and of [the 3090s](2026-12-31-two-3090s-again/measure.txt) | The same |
| Recovery from a Virtax machine after the audits, 2.7 to 8.3 s | [`run-53184190097.log`](2027-01-01-three-3090s-after-audits/run-53184190097.log), the table under "Case: recovery". The README has medians of its rows | **Rented GPU** workflow, `forks` |
| The same on 31 December, 1.8 to 8.2 s | [`run-52925301753.log`](2026-12-31-virtax-three-3090s/run-52925301753.log), the table under "Case: recovery". The README has medians of its rows | **Rented GPU** workflow, `forks` |
| Training went on 5 s after the loss, and 26 to 41 s with five copies at once | The same log, lines `recovered in` | The same |
| Recovery on the program's own computer, 0.44 to 6.9 s | [`measure.txt`](2026-12-31-two-3090s-again/measure.txt), last table | `python3 tests/measure.py CONFIG` |
| The same on a T4, 1.4 and 16.8 s | [`measure.txt`](2026-12-31-colab-t4-third/measure.txt), last table | The same |
| Six recoveries over 125 ms, with 52 and 112 s | [`004-kills/stats`](2026-12-31-two-3090s/g1/004-kills/stats), then [`kills_stats`](2026-12-31-two-3090s-again/kills_stats) | `python3 tests/g1.py CONFIG --seed 1372390899` |

The passes on the CPU stand-in are not in this folder. The workflows **Reproduce without a GPU** and **Virtax** repeat them.
