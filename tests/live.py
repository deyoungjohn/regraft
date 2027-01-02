#!/usr/bin/env python3
"""Change GPU servers while a program runs: on request, and with a second server that is always ready.

  move      `regraft-guest move` sends the program from server to server. It starts with only the first in its settings,
            and each server it leaves is killed at once
  standby   REGRAFT_STANDBY=on. Kill the program's server whenever the second one is ready. Each time the program must
            go on there without a rebuild
  chaos     The same, but kill one of the two servers at any moment, also while the second is being prepared

  hooks     Send Virtax's hooks at any moment, also during moves. After each `before-capture` the program must answer in
            time and have no open connection for the next second, or a copy of the machine would share it
  refuse    Two changes that must not happen. A move to a server that is not there has to fail while the program goes on,
            and a second server whose kernels give other results has to be dropped

Each run must end with the same output and weights as a run without Regraft.
"""
import argparse, os, random, socket, subprocess, sys, time
from harness import STRESS, TRANSFORMER, VARY, Report, Tests, Trouble, judge


def events(run, *names):
    return [e for e in run.stats() if e["event"] in names]


def active(tests, run):
    """The server that the program uses now."""
    moves = events(run, "rebuilt", "moved")
    address = moves[-1]["server"] if moves else tests.servers[0].config["address"]
    return next(s for s in tests.servers if s.config["address"] == address)


def kill(server):
    server.kill(server.pid)
    server.process.wait(30)


def until(run, condition):
    while run.alive():
        if condition():
            return True
        time.sleep(0.005)
    return False


def move(args, tests, run):
    guest, count = os.path.abspath(args.guest), 0
    while run.alive() and count < args.times:
        old = active(tests, run)
        new = next(s for s in tests.servers if s is not old)
        order = [guest, "--run-dir", f"{run.folder}/run", "move", new.config["address"]]
        answer = subprocess.run(order, capture_output=True, text=True, timeout=120)
        if answer.returncode:
            if run.alive():
                raise Trouble(f"move failed: {answer.stdout} {answer.stderr}")
            break
        kill(old)
        old.start()
        tests.wait_for_ports()
        count += 1


def standby(args, tests, run):
    for i in range(args.times):
        # One is ready after each change.
        if not until(run, lambda: len(events(run, "standby_ready")) > i):
            return
        server = active(tests, run)
        kill(server)
        until(run, lambda: len(events(run, "rebuilt")) > i)
        server.start()
        tests.wait_for_ports()


def chaos(args, tests, run):
    while run.alive():
        time.sleep(random.uniform(0.05, args.gap))
        server = random.choice(tests.servers)
        kill(server)
        time.sleep(random.uniform(0, 0.3))
        server.start()
        tests.wait_for_ports()


def tell(run, line):
    """One line for the program's shim. Returns its answer."""
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(10)
        s.connect(f"{run.folder}/run/{run.process.pid}.sock")
        s.sendall(line.encode() + b"\n")
        return s.makefile().readline().strip()


def connections(run):
    """How many TCP connections the program has open."""
    fds, mine = f"/proc/{run.process.pid}/fd", set()
    for fd in os.listdir(fds):
        try:
            mine.add(os.readlink(f"{fds}/{fd}"))
        except OSError:
            pass
    with open("/proc/net/tcp") as f:
        rows = [line.split() for line in f][1:]
    return sum(row[3] == "01" and f"socket:[{row[9]}]" in mine for row in rows)


def hooks(args, tests, run):
    while run.alive():
        time.sleep(random.uniform(0, args.gap))
        try:
            if random.random() < 0.6:
                tell(run, f"move {random.choice(tests.servers).config['address']}")
                time.sleep(random.uniform(0, 0.4))
            if random.random() < 0.3:
                tell(run, "after-wake")
                continue
            start = time.monotonic()
            answer, took = tell(run, "before-capture"), time.monotonic() - start
            if answer != "ok" or took > 4:
                raise Trouble(f"before-capture: {answer!r} after {took:.1f} s")
            while time.monotonic() < start + took + 1 and run.alive():
                if connections(run):
                    raise Trouble("a connection was open after before-capture")
                time.sleep(0.01)
            tests.held += 1
        except OSError:
            if run.alive():
                time.sleep(0.2)
                if run.alive():
                    raise


def refuse(args, tests, report):
    env = {"REGRAFT_SERVERS": tests.servers[0].config["address"]}
    run = tests.remote(TRANSFORMER, args.program_args, "nowhere", ["out"], env)
    until(run, lambda: run.step > 0)
    order = [os.path.abspath(args.guest), "--run-dir", f"{run.folder}/run", "move", "127.0.0.1:1"]
    answer = subprocess.run(order, capture_output=True, text=True, timeout=120)
    went_on = run.alive()
    ending = judge(run.wait(), tests.direct(TRANSFORMER, args.program_args, "direct", ["out"]))
    report("Live change, a move to nowhere", answer.returncode == 1 and "failed" in answer.stdout and went_on and
           ending == "match" and not events(run, "moved", "rebuilt"), f"{answer.stdout.strip()}, and the program: {ending}")

    run = tests.remote(VARY, ["vary", "60", "50"], "vary", env={"REGRAFT_STANDBY": "on"}).wait()
    reasons = {e["reason"] for e in events(run, "standby_lost")}
    report("Live change, a kernel that varies", run.ending() == "finished" and not events(run, "standby_ready") and
           any("differs" in r for r in reasons), f"program {run.ending()}, the second server dropped because "
           + (" / ".join(sorted(reasons)) or "(never)"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--guest", default="target/release/regraft-guest")
    p.add_argument("--only", choices=["move", "standby", "chaos", "hooks", "refuse"])
    p.add_argument("--program", choices=["transformer", "stress"], default="transformer")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--times", type=int, default=5, help="moves or kills in one run")
    p.add_argument("--gap", type=float, default=3, help="longest pause between kills in chaos, in seconds")
    p.add_argument("--standby", choices=["on", "off"], default="on", help="off: chaos without a second server, to compare")
    p.add_argument("--checkpoint-secs", type=int, default=2)
    p.add_argument("program_args", nargs="*", default=["--steps", "3000", "--log-every", "10"])
    args = p.parse_args()
    program, out = (TRANSFORMER, ["out"]) if args.program == "transformer" else (STRESS, [])
    report = Report()
    try:
        with Tests(args.config, args.checkpoint_secs) as tests:
            tests.held = 0
            reference = tests.direct(program, args.program_args, "direct", out)
            for way in [args.only] if args.only else ["move", "standby", "chaos", "hooks", "refuse"]:
                if way == "refuse":
                    refuse(args, tests, report)
                    continue
                endings, changes, rebuilds, pauses = [], 0, 0, []
                for _ in range(args.runs):
                    env = {"REGRAFT_STANDBY": args.standby}
                    if way == "move":
                        env = {"REGRAFT_SERVERS": tests.servers[0].config["address"]}
                    run = tests.remote(program, args.program_args, way, out, env)
                    if not until(run, lambda: tests.sessions and run.step > 0 or args.program == "stress"):
                        raise Trouble(f"the program ended too early: {run.ending()}, see {run.folder}")
                    {"move": move, "standby": standby, "chaos": chaos, "hooks": hooks}[way](args, tests, run)
                    endings.append(judge(run.wait(), reference, out))
                    if endings[-1] != "match":
                        print(f"{run.folder}: {run.stderr.strip()[-600:]}", flush=True)
                    live = [e for e in events(run, "moved", "rebuilt") if e["event"] == "moved" or "standby" in e]
                    changes += len(live)
                    rebuilds += sum("standby" not in e for e in events(run, "rebuilt"))
                    pauses += [e.get("pause_ms", e.get("replay_ms")) for e in live]
                passed = all(e == "match" for e in endings) and (changes > 0 or args.standby == "off" or way == "hooks" and tests.held > 0)
                if way in ("move", "standby"):
                    passed = passed and rebuilds == 0 and changes == args.runs * args.times
                report(f"Live change, {way}", passed,
                       f"{endings.count('match')} of {args.runs} matched, {changes} changes without a rebuild "
                       f"({min(pauses, default=0)} to {max(pauses, default=0)} ms), {rebuilds} rebuilds"
                       + (f", no connection after {tests.held} captures" if way == "hooks" else "")
                       + "".join(f", {e}" for e in sorted(set(endings) - {'match'})))
            report.save(tests, "live", program=args.program)
    except Trouble as e:
        print(f"STOPPED: {e}")
        return 1
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
