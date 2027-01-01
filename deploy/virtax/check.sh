#!/usr/bin/env bash
# Check Regraft in a Virtax cluster made by install.sh: a machine starts and runs a command, all three hooks reach
# the shim in it, and a program that uses GPU memory all the time carries on through each of them. The server is
# regraft-server on the CPU driver from tests/standin/, so this needs no GPU and says nothing about a real one.
#
#   source FOLDER/env.sh && deploy/virtax/check.sh
set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=deploy/virtax/lib.sh
source "$repo/deploy/virtax/lib.sh"

# shellcheck disable=SC2317,SC2329  # these are called through check
{
one_socket() { [[ $(in_machine "$1" sh -c 'ls /run/regraft/*.sock' | wc -l) == 1 ]]; }
# Whether regraft-probe still counts. It stops for good when a call fails or the GPU's memory is wrong.
counts() {
    local first now
    first=$(in_machine "$1" cat /tmp/probe)
    for _ in {1..30}; do
        now=$(in_machine "$1" cat /tmp/probe)
        if (( now > first )); then echo "from $first to $now"; return 0; fi
        sleep 0.5
    done
    echo "stays at $first"; return 1
}
}

echo "== A GPU server on the stand-in driver"
prepare_servers
must server-starts start_server 7443

echo "== Start a machine"
start_original "$out/keys/ca.pem" "$out/keys/machine.secret" "$gpu:7443" --service regraft-guest -- regraft-probe
must runs-a-command in_machine "$original" uname -a
cat "$out/runs-a-command"
check guest-ready told "$original" "ready in machine $original"
check shim-listens one_socket "$original"
must probe-runs counts "$original"

# shellcheck disable=SC2317,SC2329  # these are called through check
{
# connects MACHINE HOST PORT: whether the machine can open a TCP connection
connects() { in_machine "$1" timeout 5 bash -c "exec 3<> /dev/tcp/$2/$3"; }
# The server answers the same command, so a command that never works does not pass.
registry_is_closed() { connects "$1" "$gpu" 7443 && ! connects "$1" "${REGRAFT_MACHINE_IMAGE%%:*}" 5000; }
}
check registry-is-closed-to-machines registry_is_closed "$original"

echo "== Capture and fork"
take_point
check original-hears-before-capture told "$original" "hook before-capture: 1 shims answered"
check original-carries-on counts "$original"
fork fork
sleeper=$fork
check fork-hears-after-start told "$fork" "hook after-start-from-point: 1 shims answered"
check fork-carries-on counts "$fork"

echo "== Hibernate and wake"
must hibernate vx machine hibernate "$fork" --wait
must wake vx machine wake "$fork" --wait
check fork-hears-after-wake told "$fork" "hook after-wake: 1 shims answered"
check fork-carries-on-after-wake counts "$fork"
# One at the start, and a new one after each of the three hooks
echo "sessions: $(sessions)"
check new-session-after-each-hook test "$(sessions)" -ge 4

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
    # The capture can come before the next time is written, so the longest pause that ends after the answer counts.
    # Steps of the clock differ, so the longest one makes the result an upper limit. The answer is in the log of the
    # fork, so the capture came after it, also when the last time before the pause is a little older.
    in_machine "$1" cat /tmp/clock | awk -v answered="$answered" '
        $1 > answered && $1 - last > pause {
            pause = $1 - last; gap = (last > answered ? last - answered : 0) + step; from = last; to = $1
        }
        { if ($1 - last < 0.1 && $1 - last > step) step = $1 - last; last = $1 }
        END {
            printf "at most %.3f s (answered %.3f, clock paused from %.3f to %.3f)\n", gap, answered, from, to
            exit !(answered && pause > 0.1 && answered - from < 0.1 && gap < 2)
        }'
}
for round in 1 2 3 4 5; do
    sleep 1
    take_point
    fork "gap-$round"
    check "capture-gap-$round" gap "$fork"
    cat "$out/capture-gap-$round"
    vx machine stop "$fork" > /dev/null
done

for name in original sleeper; do
    echo "== regraft-guest in $name"
    in_machine "${!name}" cat /run/regraft/guest.log
done
vx machine stop "$original" > /dev/null
vx machine stop "$sleeper" > /dev/null
exit "$bad"
