# Moves and a standby on one Tesla T4, first run

The output of `tests/colab_live.ipynb` at commit `d467ac9` of the branch `live-migration`, on 2 January 2027. Two GPU servers shared the one GPU of a Colab machine.

| Test | Result |
| --- | --- |
| Move a running program, 10 times | Passed. Same weights in 2 of 2 runs, no rebuild, the program waited 0.2 to 4.6 s |
| Kill its server while a second one is ready, 10 times | Passed. Same weights in 2 of 2 runs, no rebuild, the program waited 0.6 to 5.6 s |
| A move to a server that is not there, and a kernel that varies | Passed |
| Transformer, kills at any moment, at most 3 s apart | **Failed.** Both runs stopped with `NO_SERVER` |
| Random calls, kills at any moment, at most 3 s apart | **Failed,** because no server died while a second one was ready. All 3 runs had the right output |

**Why the kills failed.** They came faster than this GPU could rebuild, which took up to 7 s, so ten attempts in a row were lost. That is the limit in PROTOCOL.md. On the CPU stand-in, with kills faster than a rebuild, the shim of `main`, which knows no second server, stopped with the same message. The next run leaves more time between kills.
