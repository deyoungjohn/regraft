# shellcheck shell=bash
# shellcheck disable=SC2034,SC2154  # the scripts that source this read its variables, and set $repo
# Shared by check.sh, gpu.sh and forks.sh, which source it. Needs the variables from env.sh, and $repo.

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

# within SECONDS COMMAND...: runs it until it succeeds, and gives up after that time
within() {
    local end=$((SECONDS + $1)); shift
    until "$@"; do
        (( SECONDS < end )) || return 1
        sleep 0.5
    done
}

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

# These read what the transformer in a machine writes. gpu.sh and forks.sh start it. They wait long, because over the
# internet a correct recovery once took 112 seconds. Each recovery's time is printed, so that a slow one shows.
patience=600
step() { in_machine "$1" tail -n 1 /tmp/train.log | grep -oE 'step [0-9]+' | cut -d' ' -f2; }
at_step() { (( $(step "$1" || echo 0) >= $2 )); }
reaches() { within "$patience" at_step "$@" || { in_machine "$1" tail /tmp/train.log; return 1; }; }
# matches MACHINE: whether its weights have the SHA-256 in $want once it ends. Twice the time, because in forks.sh five
# machines may recover and train on one GPU at once.
matches() {
    local log sum
    within $((2 * patience)) in_machine "$1" grep '^ended' /tmp/train.log
    log=$(in_machine "$1" tail -n 5 /tmp/train.log 2>&1)
    echo "$log"
    sum=$(in_machine "$1" sha256sum /tmp/weights | cut -d' ' -f1)
    echo "weights: $sum, expected: $want"
    grep -q '^ended 0' <<< "$log" && [[ $sum == "$want" ]]
}

# GPU servers on this computer: the real regraft-server, on the CPU driver from tests/standin/
gpu=172.31.99.2
# A machine cannot reach its own host's address, so the servers get a network namespace.
make_network() {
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
prepare_servers() {
    must cuda-header "$repo/deploy/virtax/cuda-header.sh" "$out/cuda"
    must build-driver make -C "$repo/tests/standin" CUDA_INCLUDE="$out/cuda"
    must build-server cargo build --release --locked --manifest-path "$repo/Cargo.toml" -p regraft-server
    must certificates "$repo/tests/setup_local.sh" "$out/keys" unused
    trap 'kill_servers ""; rm -rf "$out"' EXIT
    make_network
}
# shellcheck disable=SC2024  # this user writes the log
start_server() {
    local log=$out/server-$1 before
    touch "$log"
    before=$(grep -c 'listening on' "$log")
    # setpriv, because sudo looks up this computer's name first. No DNS server answers in the network namespace, so on
    # a computer whose name is not in /etc/hosts that takes 20 s.
    sudo ip netns exec regraft-gpu setpriv --reuid="$UID" --regid="$(command id -g)" --init-groups \
        env LD_LIBRARY_PATH="$repo/tests/standin/build" \
        "$repo/target/release/regraft-server" --listen "$gpu:$1" --cert "$out/keys/server.pem" \
        --key "$out/keys/server.key" --secrets "$out/keys/machine.secret" >> "$log" 2>&1 &
    disown
    for _ in {1..150}; do
        if (( $(grep -c 'listening on' "$log") > before )); then return 0; fi
        sleep 0.2
    done
    echo "The GPU server on port $1 did not start. Its log:"; tail -n 20 "$log"; return 1
}
# kill_servers [PORT]: each server's sessions end with it. The brackets keep pkill from finding its own sudo.
kill_servers() { sudo pkill -9 -f "[r]egraft-server --listen $gpu:$1"; }
# The sessions opened so far on the servers whose logs are left
sessions() { cat "$out"/server-[0-9]* | grep -c '^session '; }

# read_settings [--stand-in]: sets $servers and $addresses from the settings of the GPU servers, and puts the rest in
# files that only this user can read and that go away at the end. They come from these variables, which hold
# contents, not paths: REGRAFT_SERVERS (HOST:PORT, with commas between them), REGRAFT_CA, REGRAFT_SECRET, and
# REGRAFT_CONTROL if the script may stop and start the servers.
read_settings() {
    local name missing='' address host
    stand_in=
    exec 3>&1   # check keeps what a command prints, but a person must see what control asks for
    if [[ ${1-} == --stand-in ]]; then
        stand_in=1
        prepare_servers
        for port in 7443 7444 7445; do start_server "$port" || exit 1; done
        REGRAFT_SERVERS=$gpu:7443,$gpu:7444,$gpu:7445 REGRAFT_CA=$(< "$out/keys/ca.pem")
        REGRAFT_SECRET=$(< "$out/keys/machine.secret")
    fi
    for name in REGRAFT_SERVERS REGRAFT_CA REGRAFT_SECRET; do [[ -n ${!name-} ]] || missing+=" $name"; done
    [[ -z $missing ]] || { echo "Not set:$missing. deploy/README.md says where each comes from." >&2; exit 2; }
    servers=$(tr -d '[:space:]' <<< "$REGRAFT_SERVERS")
    IFS=, read -ra addresses <<< "$servers"
    (
        umask 077
        echo "$REGRAFT_CA" > "$out/client-ca.pem"
        tr -d '[:space:]' <<< "$REGRAFT_SECRET" > "$out/client-secret"
        grep '^server ' <<< "${REGRAFT_CONTROL-}" > "$out/control"
        grep -v '^server ' <<< "${REGRAFT_CONTROL-}" > "$out/control-key"
        awk '{ split($3, to, "@"); print to[2] ",[" to[2] "]:" $4, $5, $6 }' "$out/control" > "$out/control-hosts"
    )
    # Later programs do not need them in their environment.
    unset REGRAFT_SERVERS REGRAFT_CA REGRAFT_SECRET REGRAFT_CONTROL
    [[ ${GITHUB_ACTIONS-} ]] || return 0
    # GitHub hides the exact value of each secret. A program may print only a part of it, such as one IP address.
    for address in "${addresses[@]}" $(awk '{ sub(/.*@/, "", $3); print $3 ":" $4 }' "$out/control"); do
        host=${address%:*}
        echo "::add-mask::$address"
        echo "::add-mask::$host"
        getent ahosts "$host" | awk '!seen[$1]++ { print "::add-mask::" $1 }'
    done
}

# answers N: whether server N, counted from 1, gives a session
answers() {
    python3 "$repo/server/scripts/test_address.py" --server "${addresses[$1 - 1]}" --ca "$out/client-ca.pem" \
        --secret-file "$out/client-secret" --sessions 1
}
reach_servers() {
    local i
    for (( i = 1; i <= ${#addresses[@]}; i++ )); do
        # An earlier run may have stopped it.
        [[ $stand_in ]] || must "control-$i" control "$i" start
        must "server-answers-$i" answers "$i"
        head -n 1 "$out/server-answers-$i"
    done
}

# control N stop|start|status: does that to server N, or asks a person to and waits up to 5 minutes
control() {
    local address=${addresses[$1 - 1]} to port
    if [[ $stand_in ]]; then
        case $2 in
        stop) kill_servers "${address#*:}" ;;
        start) kill_servers "${address#*:}"; sleep 0.5; start_server "${address#*:}" && answers "$1" ;;
        esac
    elif [[ -s $out/control ]]; then
        read -r to port < <(awk -v address="$address" '$2 == address { print $3, $4 }' "$out/control")
        [[ -n $to ]] || { echo "REGRAFT_CONTROL has no entry for server $1"; return 1; }
        ssh -i "$out/control-key" -p "$port" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=15 \
            -o "UserKnownHostsFile=$out/control-hosts" "$to" "$2" < /dev/null
    elif [[ $2 != status ]]; then
        [[ $2 != start ]] || ! answers "$1" || return 0
        echo "NOW ${2^^} SERVER $1: /opt/regraft/regraft-ctl $2" >&3
        for _ in {1..150}; do
            if answers "$1" > /dev/null 2>&1; then [[ $2 != start ]] || return 0
            elif [[ $2 == stop ]]; then return 0; fi
            sleep 2
        done
        echo "It did not ${2} within 5 minutes."; return 1
    fi
}
