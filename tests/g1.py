#!/usr/bin/env python3
"""Gate tests 2, 3 and 4: the transformer through Regraft, random kills, and a kernel that varies.

    python3 tests/g1.py --config FOLDER/config.json

Exit code 0: all passed. 1: something failed. 2: the tests could not be carried out.
"""
import argparse
import json
import random
import sys
import time

from harness import TRANSFORMER, VARY, Tests, Trouble, same_file


def random_kills(tests, run, kills, steps, rng):
    """Kill the server in use at random moments, spread over the run. Returns the number that hit."""
    # Some kills follow the one before at once, so that they fall into a rebuild.
    at = sorted(rng.uniform(0, steps * 0.85) for _ in range(kills))
    hits, started = 0, time.monotonic()
    for moment in at:
        rebuild = hits and rng.random() < 0.2
        while run.alive() and run.step < moment and not rebuild:
            time.sleep(0.002)
        per_step = (time.monotonic() - started) / max(run.step, 1)
        time.sleep(rng.uniform(0, 0.5 if rebuild else min(2 * per_step, 1)))
        hits += tests.kill(run, whole_server=rng.random() < 0.3)
    return hits


def judge(run, reference, out):
    """`match`, `WRONG` for wrong data without an error, or how the run ended."""
    ending = run.ending()
    if ending != "finished":
        return ending
    same = same_file(f"{run.folder}/{out}", f"{reference.folder}/{out}") and run.stdout == reference.stdout
    return "match" if same else "WRONG"


def transformer(tests, args, rng, report):
    options = [*args.program_args, "--steps", str(args.steps), "--log-every", str(args.log_every)]
    first = tests.direct(TRANSFORMER, options, "direct", "weights")
    second = tests.direct(TRANSFORMER, options, "direct-again", "weights")
    if judge(second, first, "weights") != "match":
        raise Trouble("two direct runs differ, so nothing can be compared with them")
    report("direct run repeats", True, f"{first.seconds:.1f} s")

    start = len(tests.sessions)
    plain = tests.remote(TRANSFORMER, options, "no-kills", "weights").wait()
    used = len(tests.sessions) - start
    result = judge(plain, first, "weights")
    report("G1 test 2: transformer through libcuda.so.1 over TLS", result == "match" and used == 1,
           f"{result}, {used} session(s), {plain.seconds:.1f} s")

    start = len(tests.sessions)
    run = tests.remote(TRANSFORMER, options, "kills", "weights")
    while run.alive() and len(tests.sessions) == start:
        time.sleep(0.01)
    hits = random_kills(tests, run, args.kills, args.steps, rng)
    run.wait()
    result = judge(run, first, "weights")
    order = [s.index for s, _ in tests.sessions[start:]]
    moves = sum(a != b for a, b in zip(order, order[1:]))
    rebuilds = [e for e in run.stats() if e["event"] == "rebuilt"]
    gpus = {g for ids in tests.gpus() for g in ids}
    # Without two physical GPUs this is still a useful test, but it is not the gate's.
    name = "G1 test 3: random kills" if len(gpus) == 2 else f"Random kills, NOT G1 test 3 ({len(gpus)} physical GPUs seen)"
    report(name, result == "match" and hits >= args.kills and moves > 0,
           f"{result}, {hits} of {args.kills} kills hit, {moves} moves between servers, {len(rebuilds)} finished "
           f"rebuilds, {run.seconds:.1f} s")


def varying_kernel(tests, args, rng, report):
    rounds = ["60", "50"]
    a, b = (tests.direct(VARY, ["vary", *rounds[:1], "1"], "vary-direct").stdout for _ in range(2))
    if a == b:
        raise Trouble("the varying kernel does not vary")
    steady = tests.direct(VARY, ["steady", *rounds], "steady-direct")

    endings = []
    for kernel in ["vary"] * args.vary_runs + ["steady"] * args.vary_runs:
        start = len(tests.sessions)
        # A checkpoint would cut the varied result from the log, and then there is nothing to compare.
        run = tests.remote(VARY, [kernel, *rounds], kernel, env={"REGRAFT_CHECKPOINT_SECS": "0"})
        after = rng.randint(1, 50)
        while run.alive() and (run.step < after or len(tests.sessions) == start):
            time.sleep(0.002)
        time.sleep(rng.uniform(0, 0.05))
        hit = tests.kill(run)
        run.wait()
        endings.append((kernel, hit, run.ending(), run.stdout == steady.stdout))
    varied, control = endings[:args.vary_runs], endings[args.vary_runs:]
    caught = sum(hit and end == "stopped: REPLAY_DIVERGED" for _, hit, end, _ in varied)
    report("G1 test 4: varying kernel is caught", caught == args.vary_runs,
           f"{caught} of {args.vary_runs} stopped with REPLAY_DIVERGED. Endings: {sorted({e for _, _, e, _ in varied})}")
    right = sum(hit and end == "finished" and same for _, hit, end, same in control)
    report("Control: the same program with a steady kernel goes on", right == args.vary_runs,
           f"{right} of {args.vary_runs}. Endings: {sorted({e for _, _, e, _ in control})}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--kills", type=int, default=10)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--vary-runs", type=int, default=5)
    p.add_argument("--checkpoint-secs", type=int, default=3)
    p.add_argument("--seed", type=int, help="repeat the random choices of an earlier run, though not its exact timing")
    p.add_argument("--only", choices=["transformer", "vary"])
    p.add_argument("program_args", nargs="*", metavar="-- OPTIONS", help="more options for the transformer")
    args = p.parse_args()
    seed = random.SystemRandom().randrange(1 << 32) if args.seed is None else args.seed
    rng, results = random.Random(seed), []

    def report(name, passed, detail):
        results.append({"test": name, "passed": passed, "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)

    try:
        with Tests(args.config, args.checkpoint_secs) as tests:
            print(f"seed {seed}, results in {tests.work}", flush=True)
            if args.only != "vary":
                transformer(tests, args, rng, report)
            if args.only != "transformer":
                varying_kernel(tests, args, rng, report)
            with open(f"{tests.work}/g1.json", "w") as f:
                json.dump({"seed": seed, "gpus": tests.gpus(), "results": results}, f, indent=2)
    except Trouble as e:
        print(f"CANNOT TEST: {e}")
        return 2
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
