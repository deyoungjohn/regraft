#!/usr/bin/env python3
"""Measure the time per training step, checkpoints and recovery, and print the results as tables.

    python3 tests/measure.py --config FOLDER/config.json

These are measurements, not tests: the exit code is 1 only if a run failed or gave other data.
"""
import argparse
import json
import statistics
import sys
import time

from harness import TRANSFORMER, Tests, Trouble, judge


def step_times(run):
    """Milliseconds per step between printed losses, without the first two lines, which include start-up."""
    with open(f"{run.folder}/times") as f:
        rows = [line.split() for line in f][2:]
    return [float(ms) / int(steps) for _, steps, ms in rows]


def table(title, head, rows):
    text = [f"\n### {title}\n", "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    print("\n".join(text + ["| " + " | ".join(map(str, r)) + " |" for r in rows]), flush=True)
    return {"title": title, "head": head, "rows": rows}


def must_match(run, reference):
    if (result := judge(run, reference)) != "match":
        raise Trouble(f"a measured run did not match: {result}, see {run.folder}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--checkpoint-secs", type=int, default=5)
    p.add_argument("--widths", default="80,120,160", help="model widths, to vary the size of the checkpoint")
    p.add_argument("--replay-steps", default="50,200,500", help="steps in the log when the server is killed")
    p.add_argument("program_args", nargs="*", metavar="-- OPTIONS", help="more options for the transformer")
    args = p.parse_args()

    def options(steps, *more):
        return [*args.program_args, *more, "--steps", str(steps), "--log-every", str(args.log_every)]

    files, tables = ["out", "times"], []
    try:
        with Tests(args.config, args.checkpoint_secs) as tests:
            print(f"results in {tests.work}. GPUs behind the servers: {tests.gpus()}")

            kinds = {"Direct GPU": None, "Remote, log off": {"REGRAFT_LOG": "off"}, "Remote, log and checkpoints": {}}
            times = {k: [] for k in kinds}
            reference = None
            for _ in range(args.repeat):  # taking turns, so that a slow moment does not hit one kind alone
                for kind, env in kinds.items():
                    if env is None:
                        run = tests.direct(TRANSFORMER, options(args.steps), "step-time", files)
                        reference = reference or run
                    else:
                        run = tests.remote(TRANSFORMER, options(args.steps), "step-time", files, env).wait()
                    must_match(run, reference)
                    times[kind] += step_times(run)
            base = statistics.median(times["Direct GPU"])
            tables.append(table(f"Time per training step, {args.repeat} runs of {args.steps} steps each, one read "
                                f"every {args.log_every} steps", ["Run", "Median ms", "90% below, ms", "Against direct"],
                                [[k, f"{statistics.median(t):.2f}", f"{statistics.quantiles(t, n=10)[-1]:.2f}",
                                  f"{statistics.median(t) / base:.2f}x"] for k, t in times.items()]))

            rows = []
            for width in args.widths.split(","):
                run = tests.remote(TRANSFORMER, options(args.steps, "--width", width), "checkpoints", files,
                                   {"REGRAFT_CHECKPOINT_SECS": "1"}).wait()
                if run.ending() != "finished":
                    raise Trouble(f"the checkpoint run did not finish: {run.ending()}")
                done = [e for e in run.stats() if e["event"] == "checkpoint_end"]
                if not done:
                    print(f"no checkpoint at width {width}. Use more --steps.")
                    continue
                size, ms = done[0]["bytes"], statistics.median(e["ms"] for e in done)
                rows.append([f"{size / 1e6:.1f}", len(done), f"{ms:.0f}", f"{size * 8 / max(ms, 1) / 1e3:.0f}"])
            tables.append(table("Checkpoint transfer", ["Size, MB", "Checkpoints", "Median ms", "Mbit/s"], rows))

            rows = []
            for steps in map(int, args.replay_steps.split(",")):
                total = steps + 2 * args.log_every
                reference = tests.direct(TRANSFORMER, options(total), "recovery-direct", files)
                rows.append(recovery(tests, options(total), reference, files, steps, "0"))
            total = args.steps
            reference = tests.direct(TRANSFORMER, options(total), "recovery-direct", files)
            rows.append(recovery(tests, options(total), reference, files, None, "1"))
            tables.append(table("Recovery from a killed server", ["Checkpoint restored", "Log entries replayed",
                                "Connect ms", "Restore ms", "Replay ms", "From loss noticed to rebuilt, ms"], rows))
            with open(f"{tests.work}/measure.json", "w") as f:
                json.dump({"gpus": tests.gpus(), "tables": tables}, f, indent=2)
    except Trouble as e:
        print(f"STOPPED: {e}")
        return 1
    return 0


def recovery(tests, options, reference, files, steps, checkpoints):
    run = tests.remote(TRANSFORMER, options, "recovery", files, {"REGRAFT_CHECKPOINT_SECS": checkpoints})
    if steps is None:
        run.wait_for_event("checkpoint_end")
    while run.alive() and run.step < (steps or 0):
        time.sleep(0.001)
    hit = tests.kill(run)
    must_match(run.wait(), reference)
    events = run.stats()
    rebuilt = [e for e in events if e["event"] == "rebuilt"]
    lost = [e for e in events if e["event"] == "server_lost"]
    if not hit or not rebuilt or not lost:
        raise Trouble(f"the kill came too late, see {run.folder}")
    size = [e["bytes"] for e in events if e["event"] == "checkpoint_end" and e["t_ms"] <= lost[0]["t_ms"]]
    r = rebuilt[0]
    return [f"{size[-1] / 1e6:.1f} MB" if size else "None", r["entries"], *(f"{r[k]:.0f}" for k in
            ("connect_ms", "restore_ms", "replay_ms")), f"{r['t_ms'] - lost[0]['t_ms']:.0f}"]


if __name__ == "__main__":
    sys.exit(main())
