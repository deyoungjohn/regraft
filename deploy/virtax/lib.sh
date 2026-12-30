# shellcheck shell=bash
# shellcheck disable=SC2034,SC2154  # the scripts that source this read its variables, and set $repo
# Shared by check.sh and train.sh, which source it. Needs the variables from env.sh, and $repo.

out=$(mktemp -d)
bad=0
trap 'rm -rf "$out"' EXIT

vx() { timeout 120 "$(type -P vx)" "$@"; }

# check NAME COMMAND...: prints PASS or FAIL. The output stays in $out/NAME
check() {
    local name=$1 start=${EPOCHREALTIME/./}; shift
    if "$@" > "$out/$name" 2>&1; then
        echo "PASS $name ($(( (${EPOCHREALTIME/./} - start) / 1000 )) ms)"
    else
        echo "FAIL $name"; tail -c 2000 "$out/$name"; bad=1; return 1
    fi
}
must() {
    if check "$@"; then return; fi
    echo "The remaining checks need this one."
    [[ -z ${original-} ]] || { echo "What the machine's command wrote:"; vx machine logs "$original"; }
    exit 1
}
# The first ID of a kind, such as mch, in the output of an earlier check
id() { grep -oE "$1_[0-9a-f]+" "$out/$2" | head -n 1; }
in_machine() { local machine=$1; shift; vx machine exec "$machine" -- "$@"; }

# told MACHINE PATTERN: whether regraft-guest's log gets a matching line within 10 s
told() {
    local log
    for _ in {1..20}; do
        log=$(in_machine "$1" cat /run/regraft/guest.log 2>&1)
        if grep -E "$2" <<< "$log"; then return 0; fi
        sleep 0.5
    done
    echo "$log"; return 1
}

# start_original CA_FILE SECRET_FILE SERVERS [OPTIONS...] -- COMMAND...: sets $original and $net
start_original() {
    local ca=$1 secret=$2 servers=$3 store; shift 3
    must network vx network create --name regraft
    net=eth0=$(id net network)
    must store vx secret store create --name regraft
    store=$(id sto store)
    must secret-ca vx secret set "$store/CA" --file "$ca"
    must secret vx secret set "$store/SECRET" --file "$secret"
    must disk vx disk from-image "$REGRAFT_MACHINE_IMAGE" --credentials "$REGRAFT_IMAGE_CREDENTIALS" --name regraft
    must disk-ready vx disk wait "$(id dsk disk)"
    must create vx machine create "$(id dsk disk)" --name original --memory 512M --net "$net" \
        --file "/run/secrets/regraft-ca.pem=$store/CA" --file "/run/secrets/regraft-secret=$store/SECRET:0400" \
        --env "REGRAFT_SERVERS=$servers" --wait "$@"
    original=$(id mch create)
}

# take_point: captures $original and sets $point
take_point() {
    must capture vx machine capture "$original" --name point
    point=$(id pnt capture)
    # The capture command returns before the hook has finished.
    must point-ready vx point wait "$point"
    must point vx point get "$point"
}

# fork NAME: starts a machine from $point and sets $fork
fork() {
    must "copy-$1" vx disk copy "$(id dsk point)" --name "$1"
    must "$1" vx machine create "$(id dsk "copy-$1")" --point "$point" --name "$1" --net "$net" --wait
    fork=$(id mch "$1")
}

# These three read what the transformer in a machine writes. train.sh and gpu.sh start it.
step() { in_machine "$1" tail -n 1 /tmp/train.log | grep -oE 'step [0-9]+' | cut -d' ' -f2; }
reaches() {
    for _ in {1..120}; do
        if (( $(step "$1" || echo 0) >= $2 )); then return 0; fi
        sleep 0.5
    done
    in_machine "$1" tail /tmp/train.log; return 1
}
# matches MACHINE: whether its weights have the SHA-256 in $want, within 5 minutes
matches() {
    local log sum
    for _ in {1..150}; do
        log=$(in_machine "$1" tail -n 5 /tmp/train.log 2>&1)
        if grep '^ended' <<< "$log"; then break; fi
        sleep 2
    done
    echo "$log"
    sum=$(in_machine "$1" sha256sum /tmp/weights | cut -d' ' -f1)
    echo "weights: $sum, expected: $want"
    grep -q '^ended 0' <<< "$log" && [[ $sum == "$want" ]]
}

# GPU servers on this computer: the real regraft-server, on the CPU driver from tests/standin/
gpu=172.31.99.2
prepare_servers() {
    must cuda-header "$repo/deploy/virtax/cuda-header.sh" "$out/cuda"
    must build-driver make -C "$repo/tests/standin" CUDA_INCLUDE="$out/cuda"
    must build-server cargo build --release --locked --manifest-path "$repo/Cargo.toml" -p regraft-server
    must certificates "$repo/tests/setup_local.sh" "$out/keys" unused
    trap 'kill_servers ""; rm -rf "$out"' EXIT
    # A machine cannot reach its own host's address, so the servers get a network namespace.
    if sudo ip netns list | grep -w regraft-gpu > /dev/null; then return; fi
    sudo ip netns add regraft-gpu
    sudo ip link add regraft-gpu type veth peer name eth0 netns regraft-gpu
    sudo ip addr add 172.31.99.1/24 dev regraft-gpu
    sudo ip link set regraft-gpu up
    sudo ip -n regraft-gpu addr add "$gpu/24" dev eth0
    sudo ip -n regraft-gpu link set eth0 up
    sudo ip -n regraft-gpu route add default via 172.31.99.1
    sudo iptables -t nat -A POSTROUTING -o regraft-gpu -j MASQUERADE
}
# shellcheck disable=SC2024  # this user writes the log
start_server() {
    sudo ip netns exec regraft-gpu sudo -u "$USER" env LD_LIBRARY_PATH="$repo/tests/standin/build" \
        "$repo/target/release/regraft-server" --listen "$gpu:$1" --cert "$out/keys/server.pem" \
        --key "$out/keys/server.key" --secrets "$out/keys/machine.secret" > "$out/server-$1" 2>&1 &
    disown
}
# kill_servers [PORT]: each server's sessions end with it. The brackets keep pkill from finding its own sudo.
kill_servers() { sudo pkill -9 -f "[r]egraft-server --listen $gpu:$1"; }
# The sessions opened so far on the servers whose logs are left
sessions() { cat "$out"/server-* | grep -c '^session '; }
