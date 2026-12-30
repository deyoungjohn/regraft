# Tests

End-to-end tests: random server kills, a kernel that varies, a missing log entry, a damaged checkpoint, and forks. Encoding tests live in `proto/tests/`.

Everything a test needs from outside is in `PROTOCOL.md`:

| Need | Where |
| --- | --- |
| Why the shim stopped | stderr line, section 5 |
| Which process to kill | server's stdout, section 7 |
| Kill during a checkpoint, and all timings | `REGRAFT_STATS`, section 8 |
| Damage the log or checkpoint | `REGRAFT_FAULT`, section 8 |
| A run without the log | `REGRAFT_LOG=off`, section 8 |
