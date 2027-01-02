#!/bin/sh
# Make certificates, a secret and a config for two servers on this machine.
#
# usage: setup_local.sh FOLDER SERVER_COMMAND
#   SERVER_COMMAND is regraft-server, or "python3 .../standin/server.py", without options.
# Set SERVER_LIB to the folder of the servers' libcuda.so.1 if it is not NVIDIA's.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1" && cd "$1" && dir=$(pwd)
umask 077
# machine.secret comes last, so without it an earlier run was interrupted.
if [ ! -s machine.secret ]; then
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 30 -subj "/CN=regraft test CA" \
        -keyout ca.key -out ca.pem 2>/dev/null
    openssl req -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -subj "/CN=regraft-server" \
        -keyout server.key -out server.csr 2>/dev/null
    printf 'subjectAltName=DNS:regraft-server\nbasicConstraints=CA:FALSE\n' > ext
    openssl x509 -req -in server.csr -CA ca.pem -CAkey ca.key -CAcreateserial -days 30 -extfile ext -out server.pem 2>/dev/null
    openssl rand -hex 32 > machine.secret
    rm -f ext server.csr ca.srl
fi
python3 - "$here" "$dir" "$2" "${SERVER_LIB:-}" <<'PY'
import json, shlex, sys
here, folder, command, lib = sys.argv[1:]
prefix = f"LD_LIBRARY_PATH={shlex.quote(lib)} " if lib else ""
def server(port):
    options = f"--cert {folder}/server.pem --key {folder}/server.key --secrets {folder}/machine.secret"
    return {"address": f"127.0.0.1:{port}", "shell": [],
            "command": f"exec env {prefix}{command} --listen 127.0.0.1:{port} {options}"}
config = {
    "shim": f"{here}/../target/release/libcuda.so",
    "fault_shim": f"{here}/../target/fault/release/libcuda.so",
    "ca_file": f"{folder}/ca.pem",
    "secret_file": f"{folder}/machine.secret",
    "programs": f"{here}/..",
    "servers": [server(7443), server(7444)],
    "direct": {"shell": [], "programs": f"{here}/..", "env": {"LD_LIBRARY_PATH": lib} if lib else {}},
}
json.dump(config, open("config.json", "w"), indent=2)
PY
echo "$dir/config.json"
