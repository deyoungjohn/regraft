# Moves and a standby on one Tesla T4

The output of `tests/colab_live.ipynb` at commit `17bcb59` of the branch `live-migration`, on 2 January 2027. Driver 580.82.07. Two GPU servers shared the one GPU of a Colab machine, over `127.0.0.1`. The shim is the one of `d467ac9`.

| Test | Result |
| --- | --- |
| Move a running program, 10 times | Same weights in 2 of 2 runs, no rebuild |
| Kill its server while a second one is ready, 10 times | Same weights in 2 of 2 runs, no rebuild |
| A move to a server that is not there | Refused, and the program ended with the same weights |
| A second server whose kernel gives other results | Dropped, and the program finished |
| Transformer, kills of either server at any moment | Same weights in 2 of 2 runs: 10 takeovers and 2 rebuilds |
| Random calls, kills of either server at any moment | Same output in 2 of 2 runs: 14 takeovers and 2 rebuilds |

How long the program waited, in seconds:

| | Number | Shortest | Median | Longest |
| --- | --- | --- | --- | --- |
| Move | 10 | 0.2 | 1.4 | 3.4 |
| Takeover | 34 | 0 | 0.8 | 7.3 |
| Rebuild | 4 | 1.7 | 3.0 | 4.8 |

**A takeover was not always faster than a rebuild here.** The second server repeats all the work, and both shared one GPU, so it often lagged behind by some seconds. Those seconds are the wait. We have not measured this with two GPUs.

The last cell of the notebook prints the lines of [the first run](../2027-01-02-live-colab-t4-first) again, because it was the same Colab machine. The lines of this run are the ones after `t_ms` 1277325.
