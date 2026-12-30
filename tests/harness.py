"""What the tests share: servers that can be killed, programs under test, and Regraft's stats.

Everything here relies on PROTOCOL.md only, so it works with any server and shim that follow it.
"""
import json
import os
import re
import shlex
import socket
import ssl
import subprocess
import threading
import time

TRANSFORMER = "demo/transformer/build/transformer"
TINYGRAD = "demo/tinygrad/train"
VARY = "tests/programs/build/vary"
STRESS = "tests/programs/build/stress"


class Trouble(Exception):
    """The test could not be carried out. That is neither a pass nor a failure of Regraft."""


def shell_argv(shell, command):
    """`shell` is empty for this machine, or a prefix such as ["ssh", "root@host"]."""
    return [*shell, command] if shell else ["sh", "-c", command]


class Server:
    def __init__(self, tests, config, index):
        self.tests, self.config, self.index = tests, config, index
        self.shell, self.pid, self.process = config.get("shell", []), None, None
        self.control, self.control_lock = None, threading.Lock()

    def start(self):
        """Start the server, and wait until it has printed its PID."""
        ready = threading.Event()
        # `exec` in the config's command keeps the PID that is printed here.
        self.process = subprocess.Popen(shell_argv(self.shell, f"echo parent $$; {self.config['command']}"),
                                        stdout=subprocess.PIPE, stderr=self.tests.server_log, stdin=subprocess.DEVNULL,
                                        text=True, start_new_session=True)
        threading.Thread(target=self.listen, args=(self.process, ready), daemon=True).start()
        if not ready.wait(30):
            raise Trouble(f"server {self.config['address']} did not start")

    def listen(self, process, ready):
        for line in process.stdout:
            if m := re.match(r"parent (\d+)", line):
                self.pid = int(m[1])
                ready.set()
            elif m := re.match(r"session (\S+) pid (\d+)", line):
                self.tests.session_started(self, int(m[2]))

    def run(self, command):
        return subprocess.run(shell_argv(self.shell, command), capture_output=True, text=True, timeout=30)

    def kill(self, pid):
        """Kill through a shell that stays open, because a new SSH login could miss a whole checkpoint."""
        with self.control_lock:
            if not self.control or self.control.poll() is not None:
                self.control = subprocess.Popen(shell_argv(self.shell, "sh"), stdin=subprocess.PIPE, text=True,
                                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
            self.control.stdin.write(f"kill -9 {pid} 2>/dev/null; echo $?\n")
            self.control.stdin.flush()
            return self.control.stdout.readline().strip() == "0"

    def stop(self):
        if self.process and self.pid:
            self.kill(self.pid)
            self.process.wait(30)
        if self.control:
            self.control.stdin.close()
            self.control.wait(30)
        self.pid = self.control = None

    def answers(self):
        host, port = self.config["address"].rsplit(":", 1)
        try:
            socket.create_connection((host, int(port)), 5).close()
            return True
        except OSError:
            return False

    def gpus(self):
        out = self.run("nvidia-smi -L")
        return re.findall(r"GPU-[0-9a-f-]+", out.stdout) if out.returncode == 0 else []


class Run:
    """A program under test, running in the background."""

    def __init__(self, argv, env, folder, silence=180):
        self.folder, self.silence = folder, silence
        self.out_path, self.err_path, self.stats_path = (f"{folder}/{n}" for n in ("stdout", "stderr", "stats"))
        self.step, self.last_line, self.hung = 0, time.monotonic(), False
        self.started = time.monotonic()
        env = {k: v for k, v in os.environ.items() if not k.startswith("REGRAFT_")} | env
        with open(self.err_path, "w") as err:
            self.process = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=err, text=True, cwd=folder)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        with open(self.out_path, "w") as out:
            for line in self.process.stdout:
                out.write(line)
                out.flush()
                self.last_line = time.monotonic()
                if m := re.match(r"step (\d+) ", line):
                    self.step = int(m[1])

    def alive(self):
        if self.process.poll() is not None:
            return False
        if time.monotonic() - self.last_line > self.silence:
            self.hung = True
            self.process.kill()
            self.process.wait()
            return False
        return True

    def wait(self):
        while self.alive():
            time.sleep(0.02)
        self.reader.join()
        self.seconds = time.monotonic() - self.started
        return self

    @property
    def stdout(self):
        with open(self.out_path) as f:
            return f.read()

    @property
    def stderr(self):
        with open(self.err_path) as f:
            return f.read()

    def stats(self):
        """The complete lines of the stats file."""
        try:
            with open(self.stats_path) as f:
                return [json.loads(line) for line in f if line.endswith("\n")]
        except FileNotFoundError:
            return []

    def wait_for_event(self, event, seen=0):
        """Wait until `event` has come more than `seen` times. False if the program ended first."""
        while self.alive():
            if sum(e["event"] == event for e in self.stats()) > seen:
                return True
            time.sleep(0.001)
        return False

    def ending(self):
        """How the program ended: `finished`, `stopped: REASON`, `hung` or `failed: ...`."""
        if self.hung:
            return "hung"
        if m := re.search(r"^regraft: stopped: ([A-Z_]+): ", self.stderr, re.M):
            return f"stopped: {m[1]}"
        code = self.process.returncode
        return "finished" if code == 0 else f"failed: exit code {code}: {self.stderr.strip()[-300:]}"


class Tests:
    """The servers and the settings of one test session."""

    def __init__(self, config_path, checkpoint_secs=5, shim=None):
        with open(config_path) as f:
            self.config = json.load(f)
        if len(self.config["servers"]) < 2:
            raise Trouble("the config needs two servers")
        self.checkpoint_secs = checkpoint_secs
        self.work = os.path.join(os.path.dirname(os.path.abspath(config_path)), "results", time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(f"{self.work}/lib")
        shim = os.path.abspath(shim or self.config["shim"])
        if not os.path.exists(shim):
            raise Trouble(f"{shim} does not exist")
        os.symlink(shim, f"{self.work}/lib/libcuda.so.1")
        self.server_log = open(f"{self.work}/servers.log", "w")
        self.news, self.sessions = threading.Condition(), []  # (server, pid), in the order they started
        self.servers = [Server(self, c, i) for i, c in enumerate(self.config["servers"])]
        self.restarts, self.closing, self.count = [], False, 0

    def __enter__(self):
        for s in self.servers:
            if s.answers():
                raise Trouble(f"something else already listens on {s.config['address']}")
        try:
            for s in self.servers:
                s.start()
            self.wait_for_ports()
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self.closing = True
        for t in self.restarts:
            t.join()
        for s in self.servers:
            s.stop()

    def wait_for_ports(self):
        """Wait until each server completes a TLS handshake, as a real client does before it goes away.

        This only asks whether the server is up, and sends nothing. Checking certificates is the shim's job.
        """
        tls = ssl.create_default_context()
        tls.check_hostname, tls.verify_mode = False, ssl.CERT_NONE
        until = time.monotonic() + 30
        for s in self.servers:
            host, port = s.config["address"].rsplit(":", 1)
            while True:
                try:
                    with socket.create_connection((host, int(port)), 5) as tcp:
                        tls.wrap_socket(tcp).close()
                    break
                except OSError as e:
                    if time.monotonic() > until or s.process.poll() is not None:
                        raise Trouble(f"cannot connect to {s.config['address']}: {e}, see {self.work}/servers.log") from None
                    time.sleep(0.1)

    def session_started(self, server, pid):
        with self.news:
            self.sessions.append((server, pid))
            self.news.notify_all()

    def folder(self, name):
        self.count += 1
        path = f"{self.work}/{self.count:03}-{name}"
        os.makedirs(path)
        return path

    # Running programs

    def direct(self, program, args, name="direct", out=()):
        """Run on NVIDIA's own driver. Regraft's library cannot work here, because it gets no settings.

        Each name in `out` is a file that the program writes when it gets the option of the same name.
        """
        c, folder = self.config["direct"], self.folder(name)
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in c.get("env", {}).items())
        path = f"{c['programs']}/{program}"
        shell = c.get("shell", [])
        away = f"/tmp/regraft-direct-{os.getpid()}-{self.count}" if shell else folder
        options = [part for o in out for part in (f"--{o}", f"{away}/{o}")]
        command = f"mkdir -p {away}; exec env {env} {shlex.join([path, *args, *options])}"
        run = Run(shell_argv(shell, command), {}, folder).wait()
        if run.ending() != "finished":
            raise Trouble(f"the direct run of {program} did not finish: {run.ending()}")
        if shell:
            for o in out:
                with open(f"{folder}/{o}", "wb") as f:
                    subprocess.run(shell_argv(shell, f"cat {away}/{o}"), stdout=f, check=True)
            subprocess.run(shell_argv(shell, f"rm -r {away}"), check=True)
        return run

    def remote(self, program, args, name="remote", out=(), env=None, silence=180):
        """Run through Regraft."""
        folder = self.folder(name)
        os.makedirs(f"{folder}/run")
        settings = {
            "LD_LIBRARY_PATH": f"{self.work}/lib",
            "REGRAFT_SERVERS": ",".join(s.config["address"] for s in self.servers),
            "REGRAFT_CA_FILE": os.path.abspath(self.config["ca_file"]),
            "REGRAFT_SECRET_FILE": os.path.abspath(self.config["secret_file"]),
            "REGRAFT_STATS": f"{folder}/stats",
            "REGRAFT_RUN_DIR": f"{folder}/run",
            "REGRAFT_CHECKPOINT_SECS": str(self.checkpoint_secs),
        }
        argv = [os.path.abspath(f"{self.config['programs']}/{program}"), *args]
        for o in out:
            argv += [f"--{o}", f"{folder}/{o}"]
        return Run(argv, settings | (env or {}), folder, silence)

    # Kills

    def kill(self, run, whole_server=False, patience=60):
        """Kill the process that serves `run`. True if it was in use, which a new session proves."""
        with self.news:
            before = len(self.sessions)
            server, pid = self.sessions[-1]
        if not run.alive():
            return False
        if whole_server:
            hit = server.kill(server.pid)
            server.process.wait(30)
            self.restarts.append(threading.Thread(target=self.restart, args=(server,)))
            self.restarts[-1].start()
        else:
            hit = server.kill(pid)
        until = time.monotonic() + patience
        with self.news:
            while hit and len(self.sessions) == before and run.alive() and time.monotonic() < until:
                self.news.wait(0.1)
            return hit and len(self.sessions) > before

    def restart(self, server):
        time.sleep(1)
        if not self.closing:
            server.start()

    def gpus(self):
        """The unique IDs of the GPUs in each server's machine, in nvidia-smi's order. Empty without nvidia-smi."""
        return [s.gpus() for s in self.servers]


def same_file(a, b):
    with open(a, "rb") as f, open(b, "rb") as g:
        return f.read() == g.read()


def judge(run, reference, files=("out",)):
    """`match`, `WRONG` for other data without an error, or how the run ended."""
    ending = run.ending()
    if ending != "finished":
        return ending
    same = run.stdout == reference.stdout and all(same_file(f"{run.folder}/{f}", f"{reference.folder}/{f}") for f in files)
    return "match" if same else "WRONG"


def hits_in_checkpoints(stats):
    """How often the server was lost after a checkpoint began and before it ended."""
    events = [e["event"] for e in stats]
    return sum(pair == ("checkpoint_begin", "server_lost") for pair in zip(events, events[1:]))


class Report:
    """Prints each result and keeps it for a file."""

    def __init__(self):
        self.results = []

    def __call__(self, name, passed, detail):
        self.results.append({"test": name, "passed": passed, "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}", flush=True)

    def save(self, tests, name, **more):
        with open(f"{tests.work}/{name}.json", "w") as f:
            json.dump({"gpus": tests.gpus(), "results": self.results, **more}, f, indent=2)

    def exit_code(self):
        return 0 if self.results and all(r["passed"] for r in self.results) else 1
