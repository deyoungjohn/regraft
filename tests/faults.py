#!/usr/bin/env python3
"""A missing log entry and a damaged checkpoint must be caught every time.

    cargo build --release -p regraft-shim --features fault-injection --target-dir target/fault
    python3 tests/faults.py --config FOLDER/config.json

Uses the shim at `fault_shim` in the config. Exit codes are those of g1.py.
"""
import argparse
import json
import random
import sys
import time

from harness import TRANSFORMER, Report, Tests, Trouble, judge

# Fault, checkpoint setting, and the only right ending. Without checkpoints there is always a log entry to
# drop. The damaged checkpoint needs one first, so the kill waits for it.
CASES = [
    ("drop-log-entry", "0", "stopped: LOG_DAMAGED"),
    ("damage-checkpoint", "1", "stopped: CHECKPOINT_DAMAGED"),
    (None, "1", "match"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--seed", type=int)
    p.add_argument("program_args", nargs="*", metavar="-- OPTIONS", help="more options for the transformer")
    args = p.parse_args()
    seed = random.SystemRandom().randrange(1 << 32) if args.seed is None else args.seed
    rng, report = random.Random(seed), Report()
    options = [*args.program_args, "--steps", str(args.steps), "--log-every", "1"]
    try:
        with open(args.config) as f:
            shim = json.load(f).get("fault_shim")
        if not shim:
            raise Trouble("the config has no `fault_shim`")
        with Tests(args.config, shim=shim) as tests:
            print(f"seed {seed}, results in {tests.work}", flush=True)
            reference = tests.direct(TRANSFORMER, options, "direct", ["out"])
            for fault, checkpoints, expected in CASES:
                endings = []
                for _ in range(args.runs):
                    env = {"REGRAFT_CHECKPOINT_SECS": checkpoints} | ({"REGRAFT_FAULT": fault} if fault else {})
                    run = tests.remote(TRANSFORMER, options, fault or "no-fault", ["out"], env)
                    ready = run.wait_for_event("checkpoint_end") if checkpoints != "0" else True
                    after = run.step + rng.randint(1, max(1, args.steps // 4))
                    while run.alive() and run.step < after:
                        time.sleep(0.002)
                    hit = tests.kill(run)
                    result = judge(run.wait(), reference)
                    endings.append(result if ready and hit else f"no usable kill, then {result}")
                right = endings.count(expected)
                report(fault or "Control: the same library without a fault", right == args.runs,
                       f"{right} of {args.runs} ended with `{expected}`. Endings: {sorted(set(endings))}")
            report.save(tests, "faults", seed=seed)
    except Trouble as e:
        print(f"CANNOT TEST: {e}")
        return 2
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
