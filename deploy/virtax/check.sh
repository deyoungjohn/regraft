#!/usr/bin/env bash
# Check Regraft in a Virtax cluster made by install.sh, without a GPU server: a machine starts and runs a command,
# and all three hooks reach the shim in it.
#
#   source FOLDER/env.sh && deploy/virtax/check.sh
set -uo pipefail
# shellcheck source=deploy/virtax/lib.sh
source "$(dirname "$0")/lib.sh"

# shellcheck disable=SC2317,SC2329  # called through check
one_socket() { [[ $(in_machine "$1" sh -c 'ls /run/regraft/*.sock' | wc -l) == 1 ]]; }

# The shim reads these when it starts, but this check opens no session, so they lead nowhere.
openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 2 -subj /CN=unused \
    -keyout /dev/null -out "$out/ca.pem" 2> /dev/null
openssl rand -hex 32 > "$out/secret.hex"

echo "== Start a machine"
start_original "$out/ca.pem" "$out/secret.hex" 192.0.2.1:7443 --service regraft-guest -- regraft-probe
must runs-a-command in_machine "$original" uname -a
cat "$out/runs-a-command"
check guest-ready told "$original" "ready in machine $original"
check shim-listens one_socket "$original"

echo "== Capture and fork"
take_point
check original-hears-before-capture told "$original" "hook before-capture: 1 shims answered"
fork fork
check fork-hears-after-start told "$fork" "hook after-start-from-point: 1 shims answered"

echo "== Hibernate and wake"
must hibernate vx machine hibernate "$fork" --wait
must wake vx machine wake "$fork" --wait
check fork-hears-after-wake told "$fork" "hook after-wake: 1 shims answered"

echo "== Time from the hook's answer to the capture, which must stay under the shim's 2 s hold"
# A clock in the machine writes the time every few ms. In a fork its times stop at the capture, and go on when
# the fork starts, so the last one before the jump is the moment of the capture.
# shellcheck disable=SC2016  # the machine's shell expands this
must clock in_machine "$original" sh -c \
    'nohup sh -c "while :; do date +%s.%N; sleep 0.005; done" > /tmp/clock 2> /dev/null < /dev/null &'
# shellcheck disable=SC2317,SC2329  # called through check
gap() {
    local answered
    answered=$(in_machine "$1" cat /run/regraft/guest.log | awk '/hook before-capture/ { t = $1 } END { print t }')
    in_machine "$1" cat /tmp/clock | awk -v answered="$answered" '
        last >= answered && $1 - last > 0.3 { found = 1; gap = last - answered; exit }
        { last = $1 }
        END { if (found) printf "%.3f s\n", gap; exit !(found && gap < 2) }'
}
for round in 1 2 3 4 5; do
    sleep 1
    take_point
    fork "gap-$round"
    check "capture-gap-$round" gap "$fork"
    cat "$out/capture-gap-$round"
    vx machine stop "$fork" > /dev/null
done

for name in original fork; do
    echo "== regraft-guest in $name"
    in_machine "${!name}" cat /run/regraft/guest.log
done
exit "$bad"
