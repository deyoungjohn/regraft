import json, socket, subprocess, sys, time, statistics
sys.path.insert(0, "/opt/regraft/src/tests")
from harness import Tests
import g1
R="/opt/regraft"
c=json.load(open(f"{R}/config.json"))
S=c["servers"][1]["shell"]
port=int(subprocess.run(S+["tr '\\0' '\\n' </proc/1/environ | sed -n 's/^VAST_TCP_PORT_10100=//p'"],capture_output=True,text=True).stdout)
recv='''
import socket
s=socket.create_server(("0.0.0.0",10100))
while True:
    c,_=s.accept(); n=0
    while n<37594112:
        d=c.recv(1<<20)
        if not d: break
        n+=len(d)
    c.sendall(b"k"); c.close()
'''
rx=subprocess.Popen(S+["exec timeout 900 python3 -"],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); rx.stdin.write(recv.encode()); rx.stdin.close(); time.sleep(2)
data=open("/dev/urandom","rb").read(37594112)
def plain():
    s=socket.create_connection(("QUEBEC_IP",port)); t=time.time(); s.sendall(data); s.recv(1); return time.time()-t
with Tests(f"{R}/config.json", 1) as tests:
    for i in range(5):
        print(f"round {i+1}: plain TCP {plain():.1f} s", end="", flush=True)
        run=tests.remote(g1.TRANSFORMER, ["--steps","400","--log-every","10"], "cmp", ["out"])
        run.wait_for_event("checkpoint_end"); tests.kill(run); run.wait()
        print(", Regraft", [(e["server"][:3],e["restore_ms"],e["replay_ms"],e["entries"]) for e in run.stats() if e["event"]=="rebuilt"], run.ending(), flush=True)
