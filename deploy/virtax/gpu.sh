#!/usr/bin/env bash
# Run kernels on a rented GPU from a Virtax machine: train twice, and take a point and start a fork in the middle of
# the second run. The machine and the fork must both end with the first run's bytes. This is G1 test 6.
#
#   source FOLDER/env.sh && deploy/virtax/gpu.sh [--check | --stand-in]
#
# It reads three variables: REGRAFT_SERVERS (HOST:PORT, or several with commas between them), and the contents, not
# the paths, of the CA file in REGRAFT_CA and of the client secret in REGRAFT_SECRET.
#
# --check     only sees whether this computer reaches every server, which needs no Virtax
# --stand-in  tries the script without a GPU, on a server that runs here on the CPU driver from tests/standin/
set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=deploy/virtax/lib.sh
source "$repo/deploy/virtax/lib.sh"
training="--steps ${STEPS:-5000} --log-every 10 --width 40 --layers 2 --batch 2 --context 32"

case ${1-} in "" | --check | --stand-in) ;; *) echo "unknown option: $1" >&2; exit 2 ;; esac
if [[ ${1-} == --stand-in ]]; then
    prepare_servers
    start_server 7443
    sleep 1
    REGRAFT_SERVERS=$gpu:7443 REGRAFT_CA=$(< "$out/keys/ca.pem") REGRAFT_SECRET=$(< "$out/keys/machine.secret")
fi
missing=
for name in REGRAFT_SERVERS REGRAFT_CA REGRAFT_SECRET; do [[ -n ${!name-} ]] || missing+=" $name"; done
[[ -z $missing ]] || { echo "Not set:$missing. deploy/README.md says where each comes from." >&2; exit 2; }

# Keep the values in files that only this user can read and that go away at the end, and out of the environment of
# every program below. $out is such a folder.
servers=$(tr -d '[:space:]' <<< "$REGRAFT_SERVERS")
(umask 077; echo "$REGRAFT_CA" > "$out/client-ca.pem"; tr -d '[:space:]' <<< "$REGRAFT_SECRET" > "$out/client-secret")
unset REGRAFT_SERVERS REGRAFT_CA REGRAFT_SECRET
IFS=, read -ra addresses <<< "$servers"
if [[ ${GITHUB_ACTIONS-} ]]; then
    # GitHub hides the exact value of each secret. A program may print only a part of it, such as one IP address.
    for address in "${addresses[@]}"; do
        echo "::add-mask::$address"
        echo "::add-mask::${address%:*}"
        getent ahosts "${address%:*}" | awk '!seen[$1]++ { print "::add-mask::" $1 }'
    done
fi

echo "== Reach every server from here"
for i in "${!addresses[@]}"; do
    must "server-$((i + 1))" python3 "$repo/server/scripts/test_address.py" --server "${addresses[i]}" \
        --ca "$out/client-ca.pem" --secret-file "$out/client-secret" --sessions 1
    cat "$out/server-$((i + 1))"
done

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
