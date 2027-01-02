#!/usr/bin/env python3
"""Lose a server without any sign: its connections stay open, but nothing answers any more.

The other tests kill a server process, and then its computer closes the connection at once. A server that loses power or
its network says nothing, so the shim notices only after 10 s of silence. Two ways to get there:

  freeze    SIGSTOP stops every process of the server. New connections are accepted but never answered
  unplug    iptables drops every packet to and from the server's port. Needs root, and both servers on this computer

Each run must end with the same losses and weights as a run without Regraft.
"""
import argparse, os, signal, subprocess, sys, time
from harness import Report, Tests, Trouble, judge

TRANSFORMER = "demo/transformer/build/transformer"


def family(pid):
    """A process and all that it started, by any of its threads. Each session has a process of its own."""
    found = [pid]
    try:
        for thread in os.listdir(f"/proc/{pid}/task"):
            with open(f"/proc/{pid}/task/{thread}/children") as f:
                for child in f.read().split():
                    found += family(int(child))
    except (FileNotFoundError, ProcessLookupError):
        pass  # It has ended meanwhile, like a process that only checks a new client
    return found


class Freeze:
    def __init__(self, server):
        self.pids = family(server.process.pid)
        for pid in self.pids:
            os.kill(pid, signal.SIGSTOP)

    def undo(self):
        for pid in self.pids:
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass


class Unplug:
    def __init__(self, server):
        port = server.config["address"].rsplit(":", 1)[1]
        self.rules = [["INPUT", "-i", "lo", "-p", "tcp", way, port, "-j", "DROP"] for way in ("--dport", "--sport")]
        for rule in self.rules:
            subprocess.run(["iptables", "-I", *rule], check=True)

    def undo(self):
        for rule in self.rules:
            subprocess.run(["iptables", "-D", *rule], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--way", choices=["freeze", "unplug"], default="freeze")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("program_args", nargs="*", default=["--steps", "2000", "--log-every", "10"])
    args = p.parse_args()
    report = Report()
    try:
        with Tests(args.config, 2) as tests:
            if any(s.config["shell"] for s in tests.servers):
                raise Trouble("both servers must run on this computer")
            reference = tests.direct(TRANSFORMER, args.program_args, "direct", ["out"])
            endings, seconds, reasons = [], [], set()
            for _ in range(args.runs):
                run = tests.remote(TRANSFORMER, args.program_args, args.way, ["out"])
                if not run.wait_for_event("checkpoint_end"):
                    raise Trouble(f"the program ended before the first checkpoint, see {run.folder}")
                server = tests.sessions[-1][0]
                start = time.monotonic()
                fault = (Freeze if args.way == "freeze" else Unplug)(server)
                try:
                    if not run.wait_for_event("rebuilt"):
                        raise Trouble(f"no rebuild: {run.ending()}, see {run.folder}")
                    seconds.append(time.monotonic() - start)
                    endings.append(judge(run.wait(), reference))
                finally:
                    fault.undo()
                reasons |= {e["reason"] for e in run.stats() if e["event"] == "server_lost"}
                time.sleep(1)
            report(f"Silent server, {args.way}", all(e == "match" for e in endings),
                   f"{endings.count('match')} of {args.runs} matched, went on {min(seconds):.1f} to {max(seconds):.1f} s "
                   f"after the silence began, noticed by: {', '.join(sorted(reasons))}")
            report.save(tests, "silent")
    except Trouble as e:
        print(f"STOPPED: {e}")
        return 1
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
