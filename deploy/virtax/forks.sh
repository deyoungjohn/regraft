#!/usr/bin/env bash
# Fork a Virtax machine from a point after the GPU servers it used are gone, with Regraft's hooks and without them.
#
#   source FOLDER/env.sh && deploy/virtax/forks.sh [--check | --stand-in] [CASE...]
#
#   hooks     Train on server 1 and kill it. Training goes on on server 2. Take a point and kill server 2 too. The
#             machine and four forks of the point go on on server 3.
#   no-hooks  The same without regraft-guest, so every fork starts with a copy of one open connection.
#   shared    Without regraft-guest or any kill, so the connection that the forks copy still works for the original.
#
#   move      Move the running program from server 1 to 2, which its settings do not name, and kill server 1. Take a
#             point, move the machine and two forks on to server 3, and kill server 2.
#   standby   With REGRAFT_STANDBY=on, kill server 1 and, after a point, server 2. Each time the machine, and then also
#             two forks, must go on without a rebuild. These two run only if they are named.
#
#   recovery  Not a test: measures how long a machine needs to recover, against the length of its log.
#
# In each case but recovery, every copy must end with the weights of a run that nothing disturbed, and no fork may get
# a single byte through the connection it copied.
#
# It needs three servers with the same GPU model, driver and CUDA version, and the variables that read_settings in
# lib.sh explains. Without REGRAFT_CONTROL it says when to stop and start a server, and waits for that. It then also
# trains for longer, because a person needs time to do it before the training ends.
#
# --check     only sees whether this computer reaches and controls every server, which needs no Virtax
# --stand-in  uses servers that run here on the CPU driver from tests/standin/. That says nothing about a real GPU
set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=deploy/virtax/lib.sh
source "$repo/deploy/virtax/lib.sh"

option=
case ${1-} in --check | --stand-in) option=$1; shift ;; esac
cases=("$@")
[[ $# != 0 ]] || cases=(hooks no-hooks shared recovery)
for name in "${cases[@]}"; do
    case $name in hooks | no-hooks | shared | recovery | move | standby) ;; *) echo "unknown case or option: $name" >&2; exit 2 ;; esac
done
read_settings "$option"
steps=3000
[[ -s $out/control ]] || steps=8000
training=${TRAINING:---steps $steps --log-every 10}
[[ " ${cases[*]} " != *" move "* && " ${cases[*]} " != *" standby "* ]] || small_steps=6000
[[ ! $stand_in ]] || training="--steps ${small_steps:-2000} --log-every 10 --width 40 --layers 2 --batch 2 --context 32"

echo "== Reach every server from here"
[[ ${#addresses[@]} == 3 ]] || { echo "REGRAFT_SERVERS must name three servers, not ${#addresses[@]}" >&2; exit 2; }
reach_servers
kinds=$(sed -n 's/.*\(gpu=.*\)/\1/p' "$out"/server-answers-[123] | sort -u)
[[ $(wc -l <<< "$kinds") == 1 ]] || { echo "The servers differ, so Regraft cannot move between them:"; echo "$kinds"; exit 1; }
[[ $option != --check ]] || exit 0

# shellcheck disable=SC2317,SC2329  # these are called through check
{
ended() {
    within "$patience" in_machine "$1" grep '^ended' /tmp/train.log
    in_machine "$1" grep -q '^ended 0' /tmp/train.log
}
# stats_have MACHINE TEXT: whether the shim reports that
stats_have() { within "$patience" in_machine "$1" grep -s "$2" /tmp/stats; }
kept_connection() { in_machine "$1" sh -c '! grep server_lost /tmp/stats'; }
# Whether the last server the copy moved to is server 3
on_server_3() { in_machine "$1" grep -E '"(rebuilt|moved)"' /tmp/stats | tail -n 1 | grep -F "\"${addresses[2]}\""; }
# The machine notes its TCP segment counts and connections ten times a second. A fork has the same notes up to the
# point, then a pause until it started, which must be clearly the longest between two notes. Its copied connection is
# the one before the pause. While that is still open after it, the fork may not receive a single segment, and nothing
# else in the machine uses TCP. The number sent is only printed: the kernel also counts segments that it then cannot
# send, because the fork has another address. copied.sh shows that none of them reaches the server.
copied_connection_unused() {
    in_machine "$1" cat /tmp/connections | awk '
        /^[0-9]+\.[0-9]+$/ { n++; time[n] = $1; gap = n > 1 ? $1 - time[n - 1] : 0
            if (gap > pause) { other = pause; pause = gap; at = n } else if (gap > other) other = gap }
        /^Tcp: [0-9]/ { received[n] = $11; sent[n] = $12 }
        $1 ~ /^[0-9]+:$/ && $4 == "01" { open[n] = open[n] " " $2 "-" $3 }
        END {
            # The pause can fall within one note, so the note before may be needed.
            before = open[at - 1] == "" ? open[at - 2] : open[at - 1]
            if (at < 2 || pause < 0.3 || pause < 1.5 * other || split(before, old, " ") != 1) {
                print "cannot tell: pause " pause " s, next longest " other " s, connections before it:" before; exit 1
            }
            for (i = at; i <= n; i++) if (index(open[i] " ", " " old[1] " ")) {
                if (!first) first = i
                last = i
                if (received[i] != received[first]) { print "USED: received " received[i] - received[first] " segments"; exit 1 }
            }
            printf "pause %.2f s, next longest %.2f s, ", pause, other
            if (first) printf "open for %.1f s after the start: received nothing, counted %d segments as sent\n", time[last] - time[first], sent[last] - sent[first]
            else print "not open in the fork"
        }'
}
}

# shellcheck disable=SC2317,SC2329  # these are called through check
{
move_to() { in_machine "$1" regraft-guest move "${addresses[$2 - 1]}"; }
# stands_by MACHINE N: whether server N follows the machine's program now
stands_by() {
    in_machine "$1" grep standby_ /tmp/stats | tail -n 1 | grep standby_ready | grep -F "\"${addresses[$2 - 1]}\""
}
ready() { within "$patience" stands_by "$@"; }
# took_over MACHINE N: whether the last loss ended on server N without a rebuild
took_over() { in_machine "$1" grep '"rebuilt"' /tmp/stats | tail -n 1 | grep '"standby":1' | grep -F "\"${addresses[$2 - 1]}\""; }
}

# recoveries MACHINE: for each one, the log entries, the milliseconds to connect, restore, replay and altogether, and why
recoveries() {
    in_machine "$1" cat /tmp/stats | awk -F'[:,}]' '
        { for (i = 1; i < NF; i++) if ($i ~ /_ms"|entries"/) value[$i] = $(i + 1) }
        /server_lost/ { lost = value["\"t_ms\""]; why = $0; sub(/.*"reason":"/, "", why); sub(/"}.*/, "", why) }
        /"rebuilt"/ { print value["\"entries\""], value["\"connect_ms\""], value["\"restore_ms\""], value["\"replay_ms\""], value["\"t_ms\""] - lost, why }'
}
show_recoveries() {
    recoveries "$1" | awk '{ why = $6; for (i = 7; i <= NF; i++) why = why " " $i
        printf "recovered in %.1f s: connect %.1f, restore %.1f, replay %.1f for %d entries (%s)\n", $5 / 1000, $2 / 1000, $3 / 1000, $4 / 1000, $1, why }'
}

# original_with SCRIPT [OPTIONS...]: a new machine that runs SCRIPT
original_with() {
    local script=$1; shift
    start_original "$out/client-ca.pem" "$out/client-secret" "$servers" "$@" --env REGRAFT_STATS=/tmp/stats \
        --env REGRAFT_CHECKPOINT_SECS=3 -- sh -c "$script"
}
train="transformer --out /tmp/weights $training > /tmp/train.log 2>&1; echo \"ended \$?\" >> /tmp/train.log; sleep infinity"
notes="while :; do date +%s.%N; cat /proc/net/snmp /proc/net/tcp; sleep 0.1; done > /tmp/connections &"

# follow MACHINE: prints the losses, and each loss of a server, as they happen
follow() {
    while sleep 0.2; do
        timeout 900 "$(type -P vx)" machine exec "$1" -- tail -q -n 0 -F /tmp/train.log /tmp/stats 2> /dev/null
    done | grep --line-buffered -E '^step|server_lost|rebuilt' | sed -u 's/^/    /'
}

# run NAME: one of the three cases. In a subshell, so that a failed one does not keep the others from running.
run() (
    bad=0 options=() copies=() name=$1 forks=4
    [[ $name != shared ]] || forks=2
    [[ $name != hooks ]] || options=(--service regraft-guest)
    echo; echo "=== Case: $name"
    for i in 1 2; do must "start-$i" control "$i" start; done
    original_with "$notes $train" ${options[@]+"${options[@]}"}
    if [[ $name == hooks ]]; then
        follow "$original" &
        follower=$!
        # Everything that it started, or it would outlive this script
        trap '{ pkill -P "$follower"; kill "$follower"; wait "$follower"; } 2> /dev/null' EXIT
    fi
    must trains reaches "$original" 300
    if [[ $name != shared ]]; then
        echo "== Kill server 1"
        must kill-1 control 1 stop
        must goes-on-on-server-2 stats_have "$original" '"rebuilt"'
        show_recoveries "$original"
        must trains-there reaches "$original" 500
    fi
    echo "== Take a point$([[ $name == shared ]] || echo ", and kill server 2")"
    take_point
    [[ $name != hooks ]] || check original-hears-before-capture told "$original" "hook before-capture: 1 shims answered"
    [[ $name == shared ]] || must kill-2 control 2 stop
    copies=("$original")
    for (( i = 1; i <= forks; i++ )); do
        fork "fork-$i"
        copies+=("$fork")
        [[ $name != hooks ]] || check "fork-$i-hears-after-start" told "$fork" "hook after-start-from-point: 1 shims answered"
    done

    echo "== Every copy must end with the weights of the undisturbed run"
    for (( i = 0; i <= forks; i++ )); do
        copy=$([[ $i == 0 ]] && echo original || echo "fork-$i")
        check "$copy-has-the-same-weights" matches "${copies[i]}"
        tail -n 1 "$out/$copy-has-the-same-weights"
        show_recoveries "${copies[i]}"
        [[ $name == shared ]] || check "$copy-on-server-3" on_server_3 "${copies[i]}"
        if [[ $i == 0 ]]; then
            [[ $name != shared ]] || check original-kept-its-connection kept_connection "${copies[i]}"
            continue
        fi
        check "$copy-copied-connection-unused" copied_connection_unused "${copies[i]}"
        cat "$out/$copy-copied-connection-unused"
    done
    echo "SHA-256 of the weights"
    echo "  $want  undisturbed run"
    for (( i = 0; i <= forks; i++ )); do
        echo "  $(in_machine "${copies[i]}" sha256sum /tmp/weights | cut -d' ' -f1)  $([[ $i == 0 ]] && echo original || echo "fork $i")"
    done
    for copy in "${copies[@]}"; do vx machine stop "$copy" > /dev/null; done
    exit "$bad"
)

# live NAME: the cases move and standby
live() (
    bad=0 name=$1 copies=()
    echo; echo "=== Case: $name"
    for i in 1 2 3; do must "start-$i" control "$i" start; done
    known=$servers options=(--env REGRAFT_STANDBY=on)
    [[ $name != move ]] || known=${addresses[0]} options=()
    start_original "$out/client-ca.pem" "$out/client-secret" "$known" --service regraft-guest \
        --env REGRAFT_STATS=/tmp/stats --env REGRAFT_CHECKPOINT_SECS=3 ${options[@]+"${options[@]}"} -- sh -c "$train"
    copies=("$original")
    must trains reaches "$original" 300
    if [[ $name == move ]]; then
        echo "== Move to server 2, and kill server 1"
        must moves-to-server-2 move_to "$original" 2
        cat "$out/moves-to-server-2"
        must kill-1 control 1 stop
    else
        echo "== Kill server 1 once server 2 is ready"
        must server-2-ready ready "$original" 2
        must kill-1 control 1 stop
        must goes-on-on-server-2 within "$patience" took_over "$original" 2
        cat "$out/goes-on-on-server-2"
    fi
    must trains-there reaches "$original" 800
    echo "== Take a point and start two forks"
    take_point
    for i in 1 2; do fork "fork-$i"; copies+=("$fork"); done
    for (( i = 0; i <= 2; i++ )); do
        copy=$([[ $i == 0 ]] && echo original || echo "fork-$i")
        if [[ $name == move ]]; then must "$copy-moves-to-server-3" move_to "${copies[i]}" 3
        else must "$copy-has-server-3-ready" ready "${copies[i]}" 3; fi
    done
    echo "== Kill server 2"
    must kill-2 control 2 stop
    for (( i = 0; i <= 2; i++ )); do
        copy=$([[ $i == 0 ]] && echo original || echo "fork-$i")
        check "$copy-has-the-same-weights" matches "${copies[i]}"
        tail -n 1 "$out/$copy-has-the-same-weights"
        check "$copy-on-server-3" on_server_3 "${copies[i]}"
        [[ $name == move ]] || check "$copy-needed-no-rebuild" took_over "${copies[i]}" 3
        in_machine "${copies[i]}" grep -vE 'checkpoint_' /tmp/stats | sed 's/^/    /'
    done
    for copy in "${copies[@]}"; do vx machine stop "$copy" > /dev/null; done
    exit "$bad"
)

# Kill server 1 under a program with a log of known length, three times for each, and print a table. The steps are those
# whose loss was printed: the program is some way ahead of them, so the table counts the log entries.
recovery() (
    bad=0 rows=''
    echo; echo "=== Case: recovery"
    # shellcheck disable=SC2016  # the machine's shell expands this
    original_with 'while :; do until mv /tmp/next /tmp/now 2> /dev/null; do sleep 0.1; done; . /tmp/now; done'
    for steps in 50 50 50 200 200 200 500 500 500 checkpoint checkpoint checkpoint; do
        must server-1-runs control 1 start
        secs=0
        [[ $steps != checkpoint ]] || secs=1
        in_machine "$original" sh -c "rm -f /tmp/stats /tmp/train.log; echo 'REGRAFT_CHECKPOINT_SECS=$secs \
            transformer --out /tmp/weights $training > /tmp/train.log 2>&1 & echo \$! > /tmp/pid; wait' > /tmp/new; mv /tmp/new /tmp/next"
        if [[ $steps == checkpoint ]]; then must checkpoint stats_have "$original" checkpoint_end
        else must "step-$steps" reaches "$original" "$steps"; fi
        must kill-1 control 1 stop
        must recovers stats_have "$original" '"rebuilt"'
        rows+="$steps $(recoveries "$original" | head -n 1 | cut -d' ' -f1-5)"$'\n'
        # shellcheck disable=SC2016  # the machine's shell expands this
        in_machine "$original" sh -c 'kill "$(cat /tmp/pid)"'
    done
    vx machine stop "$original" > /dev/null
    echo "| Killed after step | Log entries replayed | Connect, ms | Restore, ms | Replay, ms | From loss noticed to rebuilt, ms |"
    echo "| --- | --- | --- | --- | --- | --- |"
    sed '/^$/d; s/ / | /g; s/.*/| & |/' <<< "$rows"
    exit "$bad"
)

echo; echo "=== An undisturbed run to compare with"
original_with "$train"
echo "\$ ls /dev/nvidia*    # in the machine"
in_machine "$original" sh -c 'ls /dev/nvidia* 2>&1'
must undisturbed ended "$original"
in_machine "$original" sh -c 'head -n 3 /tmp/train.log; tail -n 3 /tmp/train.log'
want=$(in_machine "$original" sha256sum /tmp/weights | cut -d' ' -f1)
vx machine stop "$original" > /dev/null

for name in "${cases[@]}"; do
    case $name in recovery) command=(recovery) ;; move | standby) command=(live "$name") ;; *) command=(run "$name") ;; esac
    if "${command[@]}"; then result=PASSED; else result=FAILED bad=1; fi
    results+="$result  $name"$'\n'
done
echo; echo "=== Result"; echo "${results-}"
exit "$bad"
