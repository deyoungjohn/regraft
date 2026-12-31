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

[`reproduce.sh`](reproduce.sh) builds everything and runs the main tests with one command. [REPRODUCE.md](../REPRODUCE.md) explains its output, and `colab.ipynb` runs it on a GPU in Colab.

## Gate tests 2 to 4

`g1.py` trains the transformer twice on NVIDIA's own driver, once through Regraft, and once more through Regraft with 10 random kills. The final weights and every printed loss must be the same bytes. Then it kills the server under a kernel that varies on purpose, which must end with `REPLAY_DIVERGED`, and under a steady one, which must go on.

A kill hits either the session's process or the whole server, which starts again a second later. It counts only if the program then needed a new session. A run that ends without an error but with other data is reported as `WRONG`.

| Exit code | Meaning |
| --- | --- |
| 0 | All passed |
| 1 | At least one failed |
| 2 | The tests could not be carried out, for example because two direct runs differ |

### On one machine with a GPU

```
export CUDA_INCLUDE=/folder/with/cuda.h
cargo build --release
make -C demo/transformer && make -C tests/programs
tests/setup_local.sh tests/work "$PWD/target/release/regraft-server"
python3 tests/g1.py --config tests/work/config.json
```

Two servers on one GPU do not count as two physical GPUs. `g1.py` asks `nvidia-smi` for the first GPU of each server's machine, which is the one `regraft-server` uses, and calls the result G1 test 3 only if they all differ.

### On rented servers

Write a config like the one `setup_local.sh` makes. Paths under `servers` and `direct` are on the servers, the others on the machine that runs the tests.

```json
{
  "shim": "target/release/libcuda.so",
  "ca_file": "/private/ca.pem",
  "secret_file": "/private/machine.secret",
  "programs": ".",
  "servers": [
    {
      "address": "203.0.113.1:7443",
      "shell": ["ssh", "root@203.0.113.1"],
      "command": "exec /opt/regraft/regraft-ctl serve"
    },
    { "address": "203.0.113.2:7443", "shell": ["ssh", "root@203.0.113.2"], "command": "..." }
  ],
  "direct": { "shell": ["ssh", "root@203.0.113.1"], "programs": "/opt/regraft/src", "env": {} }
}
```

- `shell` is the start of a command that runs its last argument on the server. SSH must work without a prompt. The tests start, stop and kill the servers through it.
- `command` must begin with `exec`, so that the tests know the server's PID. After `up.sh`, use the one above, which runs the server as its own user, and stop the running server first with `regraft-ctl stop`.
- `direct` is where the program runs on NVIDIA's own driver. It needs the built programs, on a GPU of the same model with the same driver.

## Before a release

| Command, with `--config FOLDER/config.json` | |
| --- | --- |
| `soak.py` | At least 100 kills, 20 of them during a checkpoint. Every run must match, or stop with a clear error. `REPLAY_DIVERGED`, `LOG_DAMAGED`, `CHECKPOINT_DAMAGED` and `PROTOCOL_BUG` fail, because nothing here should cause them |
| `soak.py --program stress` | The same with `programs/stress.c`, which makes random valid calls: sizes round 1 MiB, unaligned ranges, reused memory, modules that come and go. Every run is another program |
| `soak.py --program tinygrad --kills 20 --checkpoint-kills 4` | The same with the second demo program. Run `demo/tinygrad/setup.sh` first |
| `faults.py` | A missing log entry and a damaged checkpoint, 20 times each, and a control without a fault |
| `measure.py` | Time per training step, checkpoint transfer, and recovery split into connect, restore and replay |

- A kill counts as during a checkpoint if `server_lost` directly follows `checkpoint_begin` in the stats.
- `faults.py` needs a second build of the shim: `cargo build --release -p regraft-shim --features fault-injection --target-dir target/fault`. Its path is `fault_shim` in the config. Never install that build.
- `measure.py` compares with a direct run, so start it when nothing else uses the GPU.

## Time limits

`PROTOCOL.md` allows a kernel 2 s and a module 5 s to compile. `programs/timing.c` is a `libcuda.so.1` that passes the supported calls to NVIDIA's library and prints both when the program ends. A program that needs any other call cannot run on it.

```
export TIMING_LIBCUDA=/path/to/nvidias/libcuda.so.1 CUDA_CACHE_DISABLE=1
LD_LIBRARY_PATH=tests/programs/build/timing demo/transformer/build/transformer --out /tmp/weights --steps 20
```

`CUDA_CACHE_DISABLE=1` makes the driver compile again, as a server that has never seen the program does.

## Without a GPU

`standin/` helps to develop tests. **It is not evidence that Regraft works on a real GPU.**

| File | |
| --- | --- |
| `standin/driver.c`, `standin/ptx2c.py` | A `libcuda.so.1` that translates PTX to C and runs it on the CPU |
| `standin/server.py` | A small GPU server written from `PROTOCOL.md`, with the same options as `regraft-server`. It also runs on NVIDIA's driver |

```
make -C tests/standin
SERVER_LIB=$PWD/tests/standin/build tests/setup_local.sh tests/work "python3 $PWD/tests/standin/server.py"
python3 tests/g1.py --config tests/work/config.json --steps 300 --log-every 1 -- --width 40 --layers 2 --batch 2 --context 32
```
