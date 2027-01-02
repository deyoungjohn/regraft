# All GPU tests on one Tesla T4, after the reviews

The output of `tests/colab_live.ipynb` at commit `5720f35`, on 2 January 2027. Driver 580.82.07. Two GPU servers shared the one GPU of a Colab machine, over `127.0.0.1`. **This is the code of moves and the standby after two reviews,** whose findings changed it since [the run before](../2027-01-02-live-colab-t4).

| Test | Result |
| --- | --- |
| Move a running program, 5 times | Same weights, no rebuild |
| Kill its server while a second one is ready, 5 times | Same weights, no rebuild |
| A move to a server that is not there | Refused, and the program ended with the same weights |
| A second server whose kernel gives other results | Dropped, and the program finished |
| Transformer, kills of either server at any moment | Same weights: 7 takeovers, no rebuild |
| Random calls, kills of either server at any moment | Same output: 1 takeover and 3 rebuilds |
| The older tests, `tests/reproduce.sh`: 10 random kills, a kernel that varies, 20 missing log entries, 20 damaged checkpoints | All passed, with the same weights as on RTX 3090s |

How long the program waited, in seconds:

| | Number | Shortest | Median | Longest |
| --- | --- | --- | --- | --- |
| Move | 5 | 0.2 | 1.3 | 5.8 |
| Takeover | 13 | 0.1 | 2.3 | 9.1 |
| Rebuild | 3 | 1.4 | 2.0 | 2.1 |

**On one shared GPU, a takeover is not faster than a rebuild.** The second server repeats all the work there too, so it lags behind, and the program waits for that. The few rebuilds here were also of the smaller program. We have not measured this with two GPUs.
