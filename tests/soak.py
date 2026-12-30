#!/usr/bin/env python3
"""Many random kills, with some of them aimed at checkpoints.

    python3 tests/soak.py --config FOLDER/config.json

Repeats runs until at least --kills kills hit, and --checkpoint-kills of them while a checkpoint was being
sent. Each run must match a direct run or stop with a clear error. The programs repeat exactly, so a stop
that means damaged or different data is a bug and fails. Exit codes are those of g1.py.
"""
import argparse
import collections
import random
import sys
import time

from harness import STRESS, TINYGRAD, TRANSFORMER, Report, Tests, Trouble, hits_in_checkpoints, judge

# These programs give the same answers every time and nothing damages their data, so Regraft has no
# right to stop for one of these reasons.
BUGS = {"REPLAY_DIVERGED", "LOG_DAMAGED", "CHECKPOINT_DAMAGED", "PROTOCOL_BUG"}


def attack(tests, run, kills, aimed, rng):
    """Kill the server `kills` times. A share of `aimed` is timed to fall into a checkpoint."""
    hits = 0
    while hits < kills and run.alive():
        if rng.random() < aimed:
            stats = run.stats()
            took = [e["ms"] for e in stats if e["event"] == "checkpoint_end"]
            if not run.wait_for_event("checkpoint_begin", sum(e["event"] == "checkpoint_begin" for e in stats)):
                break
            time.sleep(rng.uniform(0, 0.7 * took[-1] / 1000) if took else 0)
        else:
            time.sleep(rng.expovariate(1 / 0.7))
        hits += tests.kill(run, whole_server=rng.random() < 0.2)
    return hits


def soak(tests, program, args, rng, report):
    # Stress uploads much more, so a smaller limit adds checkpoints that are forced by a full log.
    log_limit = args.log_limit_mib or (16 if program == STRESS else 64)
    total, during, endings, broken = 0, 0, collections.Counter(), []
    reference, number = None, 0
    while total < args.kills or during < args.checkpoint_kills:
        number += 1
        if number > args.most_runs:
            break
        if program != STRESS:
            options, out = [*args.program_args, "--steps", str(args.steps), "--log-every", "1"], ["out"]
            reference = reference or tests.direct(program, options, "direct", out)
        else:  # another seed is another program
            options, out = [str(rng.randrange(1 << 32)), str(args.stress_steps)], []
            reference = tests.direct(program, options, "direct", out)
        start = len(tests.sessions)
        run = tests.remote(program, options, "soak", out, env={"REGRAFT_LOG_LIMIT_MIB": str(log_limit)})
        while run.alive() and len(tests.sessions) == start:
            time.sleep(0.005)
        hits = attack(tests, run, args.kills_per_run, args.aimed, rng)
        run.wait()
        result, inside = judge(run, reference, out), hits_in_checkpoints(run.stats())
        total, during = total + hits, during + inside
        endings[result] += 1
        print(f"  run {number}: {result}, {hits} kills hit, {inside} during a checkpoint, {run.seconds:.1f} s", flush=True)
        if result != "match":
            broken.append(f"{result} in {run.folder}")
    stops = {r.removeprefix("stopped: "): n for r, n in endings.items() if r.startswith("stopped: ")}
    other = {r: n for r, n in endings.items() if r != "match" and not r.startswith("stopped: ")}
    clear = not other and not BUGS & stops.keys()
    ended = f"{endings['match']} matched, {sum(stops.values())} stopped {stops or ''}".rstrip()
    if other:
        ended += f", {sum(other.values())} ended wrongly {other}"
    report(f"Soak with {args.program}",
           clear and total >= args.kills and during >= args.checkpoint_kills,
           f"{total} kills hit, {during} during a checkpoint, {sum(endings.values())} runs: {ended}"
           + "".join(f"\n        {b}" for b in broken))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--program", choices=["transformer", "tinygrad", "stress"], default="transformer")
    p.add_argument("--kills", type=int, default=100)
    p.add_argument("--checkpoint-kills", type=int, default=20)
    p.add_argument("--kills-per-run", type=int, default=10)
    p.add_argument("--aimed", type=float, default=0.4, help="share of the kills aimed at a checkpoint")
    p.add_argument("--most-runs", type=int, default=40)
    p.add_argument("--steps", type=int, default=3000, help="of the transformer or tinygrad")
    p.add_argument("--stress-steps", type=int, default=2000)
    p.add_argument("--log-limit-mib", type=int, help="default: 16 for stress, 64 for the others")
    p.add_argument("--checkpoint-secs", type=int, default=1)
    p.add_argument("--seed", type=int)
    p.add_argument("program_args", nargs="*", metavar="-- OPTIONS", help="more options for the transformer or tinygrad")
    args = p.parse_args()
    seed = random.SystemRandom().randrange(1 << 32) if args.seed is None else args.seed
    report = Report()
    try:
        with Tests(args.config, args.checkpoint_secs) as tests:
            print(f"seed {seed}, results in {tests.work}", flush=True)
            soak(tests, {"transformer": TRANSFORMER, "tinygrad": TINYGRAD, "stress": STRESS}[args.program], args, random.Random(seed), report)
            report.save(tests, "soak", seed=seed)
    except Trouble as e:
        print(f"CANNOT TEST: {e}")
        return 2
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
