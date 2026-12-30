#!/usr/bin/env bash
# Train in a Virtax machine, take a point, lose both GPU servers, and carry on in the machine and in forks on a
# third server. Every copy must end with the same bytes as a run without Regraft.
#
# There is no GPU: the servers are tests/standin/, on the CPU. This says nothing about a real GPU.
#
#   source FOLDER/env.sh && deploy/virtax/train.sh [--no-hooks] [--keep-servers] [FORKS]
#
# --no-hooks      gives the machine no guest service, so each copy starts with the same open connection
# --keep-servers  leaves the first two servers running, so that connection still leads somewhere
set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=deploy/virtax/lib.sh
source "$repo/deploy/virtax/lib.sh"

service=(--service regraft-guest) keep=
while [[ ${1-} == --* ]]; do
    case $1 in
    --no-hooks) service=() ;;
    --keep-servers) keep=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
forks=${1:-2}
training="--steps ${STEPS:-2000} --log-every 10 --width 40 --layers 2 --batch 2 --context 32"
gpu=172.31.99.2

echo "== Stand-in GPU servers, and a run without Regraft to compare with"
must cuda-header "$repo/deploy/virtax/cuda-header.sh" "$out/cuda"
must build-driver make -C "$repo/tests/standin" CUDA_INCLUDE="$out/cuda"
must build-transformer make -C "$repo/demo/transformer" CUDA_INCLUDE="$out/cuda"
must certificates "$repo/tests/setup_local.sh" "$out/keys" unused
# A machine cannot reach its own host's address, so the servers get a network namespace.
if ! sudo ip netns list | grep -w regraft-gpu > /dev/null; then
    sudo ip netns add regraft-gpu
    sudo ip link add regraft-gpu type veth peer name eth0 netns regraft-gpu
    sudo ip addr add 172.31.99.1/24 dev regraft-gpu
    sudo ip link set regraft-gpu up
    sudo ip -n regraft-gpu addr add "$gpu/24" dev eth0
    sudo ip -n regraft-gpu link set eth0 up
    sudo ip -n regraft-gpu route add default via 172.31.99.1
    sudo iptables -t nat -A POSTROUTING -o regraft-gpu -j MASQUERADE
fi
# shellcheck disable=SC2024  # this user writes the log
start_server() {
    sudo ip netns exec regraft-gpu sudo -u "$USER" env LD_LIBRARY_PATH="$repo/tests/standin/build" \
        python3 "$repo/tests/standin/server.py" --listen "$gpu:$1" --cert "$out/keys/server.pem" \
        --key "$out/keys/server.key" --secrets "$out/keys/machine.secret" > "$out/server-$1" 2>&1 &
    disown
}
# The brackets keep pkill from finding its own sudo.
kill_servers() { sudo pkill -9 -f "[s]tandin/server.py --listen $gpu:$1"; }
trap 'kill_servers ""; rm -rf "$out"' EXIT
start_server 7443
start_server 7444
# shellcheck disable=SC2086  # $training is a list of words
must direct env LD_LIBRARY_PATH="$repo/tests/standin/build" "$repo/demo/transformer/build/transformer" \
    --out "$out/weights" $training
want=$(sha256sum "$out/weights" | cut -d' ' -f1)

# shellcheck disable=SC2317,SC2329  # these are called through check
{
step() { in_machine "$1" tail -n 1 /tmp/train.log | grep -oE 'step [0-9]+' | cut -d' ' -f2; }
reaches() {
    for _ in {1..120}; do
        if (( $(step "$1" || echo 0) >= $2 )); then return 0; fi
        sleep 0.5
    done
    in_machine "$1" tail /tmp/train.log; return 1
}
# The same bytes as the direct run, within 5 minutes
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
}

echo "== Train in a machine"
start_original "$out/keys/ca.pem" "$out/keys/machine.secret" "$gpu:7443,$gpu:7444,$gpu:7445" \
    ${service[@]+"${service[@]}"} --env REGRAFT_STATS=/tmp/stats --env REGRAFT_CHECKPOINT_SECS=3 -- \
    sh -c "transformer --out /tmp/weights $training > /tmp/train.log 2>&1; echo \"ended \$?\" >> /tmp/train.log; sleep infinity"
must trains reaches "$original" 500

echo "== Take a point$([[ $keep ]] || echo ", then lose both servers")"
take_point
if [[ -z $keep ]]; then
    kill_servers 7443
    kill_servers 7444
    rm "$out/server-7443" "$out/server-7444"
fi
start_server 7445

copies=("$original")
for (( i = 1; i <= forks; i++ )); do
    fork "fork-$i"
    copies+=("$fork")
done

echo "== Every copy must finish with the same weights"
for machine in "${copies[@]}"; do
    check "same-weights-$machine" matches "$machine"
    tail -n 2 "$out/same-weights-$machine"
    in_machine "$machine" grep -E 'server_lost|rebuilt' /tmp/stats
    [[ ${#service[@]} == 0 ]] || in_machine "$machine" cat /run/regraft/guest.log
done
sessions=$(cat "$out"/server-* | grep -c '^session ')
echo "sessions on the servers that are left: $sessions"
check one-session-each test "$sessions" -ge "${#copies[@]}"
for machine in "${copies[@]}"; do vx machine stop "$machine" > /dev/null; done
exit "$bad"
