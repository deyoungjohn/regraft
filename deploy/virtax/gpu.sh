#!/usr/bin/env bash
# Run kernels on a rented GPU from a Virtax machine: train twice, and take a point and start a fork in the middle of
# the second run. The machine and the fork must both end with the first run's bytes. This is G1 test 6.
#
#   source FOLDER/env.sh && deploy/virtax/gpu.sh [--check | --stand-in]
#
# It reads the variables REGRAFT_SERVERS, REGRAFT_CA and REGRAFT_SECRET, which read_settings in lib.sh explains.
#
# --check     only sees whether this computer reaches every server, which needs no Virtax
# --stand-in  tries the script without a GPU, on servers that run here on the CPU driver from tests/standin/
set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=deploy/virtax/lib.sh
source "$repo/deploy/virtax/lib.sh"
training="--steps ${STEPS:-5000} --log-every 10 --width 40 --layers 2 --batch 2 --context 32"

case ${1-} in "" | --check | --stand-in) ;; *) echo "unknown option: $1" >&2; exit 2 ;; esac
read_settings "${1-}"

echo "== Reach every server from here"
reach_servers
[[ ${1-} != --check ]] || exit 0

echo "== Train in a machine"
start_original "$out/client-ca.pem" "$out/client-secret" "$servers" --service regraft-guest \
    --env REGRAFT_CHECKPOINT_SECS=3 -- sh -c "transformer --out /tmp/first $training > /tmp/first.log 2>&1 &&
        REGRAFT_STATS=/tmp/stats transformer --out /tmp/weights $training > /tmp/train.log 2>&1
        echo \"ended \$?\" >> /tmp/train.log; sleep infinity"
# shellcheck disable=SC2317,SC2329  # these are called through check
{
first_run() {
    for _ in {1..600}; do
        if in_machine "$original" grep '^done' /tmp/first.log; then return 0; fi
        if in_machine "$original" grep '^ended' /tmp/train.log 2> /dev/null; then break; fi
        sleep 0.5
    done
    in_machine "$original" tail /tmp/first.log; return 1
}
# The point must have been in the middle of the second run, so each copy needed a new session.
rebuilt() { in_machine "$1" grep '"rebuilt"' /tmp/stats; }
}
must trains-without-a-point first_run
in_machine "$original" sh -c 'head -n 4 /tmp/first.log; tail -n 2 /tmp/first.log'
want=$(in_machine "$original" sha256sum /tmp/first | cut -d' ' -f1)
must trains-again reaches "$original" 100

echo "== Take a point and start a fork"
take_point
check original-hears-before-capture told "$original" "hook before-capture: 1 shims answered"
fork fork
check fork-hears-after-start told "$fork" "hook after-start-from-point: 1 shims answered"

echo "== Both must finish with the first run's weights"
for name in original fork; do
    check "$name-has-the-same-weights" matches "${!name}"
    tail -n 2 "$out/$name-has-the-same-weights"
    check "$name-rebuilt" rebuilt "${!name}"
    cat "$out/$name-rebuilt"
done
for name in original fork; do vx machine stop "${!name}" > /dev/null; done
exit "$bad"
