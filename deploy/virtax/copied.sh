#!/usr/bin/env bash
# Can a fork disturb a connection that it copied, while the original still uses it? A program sends without a pause
# over one TCP connection, so two forks of its machine go on sending on their copies. This needs no GPU server.
#
#   source FOLDER/env.sh && deploy/virtax/copied.sh
#
# It passes if this computer forwards only the packets that came from the original, and gives the forks none. It is
# Virtax that drops the others, not Regraft.
set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck source=deploy/virtax/lib.sh
source "$repo/deploy/virtax/lib.sh"
port=9000
type -P tcpdump > /dev/null || must install-tcpdump sudo apt-get install -y -qq tcpdump
make_network

# It answers whatever it gets. The last word is there for pkill, whose brackets keep it from finding its own sudo.
trap 'sudo pkill -f "[r]egraft-copied"; rm -rf "$out"' EXIT
sudo ip netns exec regraft-gpu python3 -c '
import socket, sys, threading
server = socket.create_server((sys.argv[1], int(sys.argv[2])))
def answer(client):
    while client.recv(65536): client.sendall(b"ok\n")
while True: threading.Thread(target=answer, args=(server.accept()[0],), daemon=True).start()
' "$gpu" "$port" regraft-copied &
# shellcheck disable=SC2024  # this user writes the file
sudo tcpdump -i any -nn "tcp port $port" > "$out/packets" 2> /dev/null &
sleep 1

echo unused > "$out/unused"
start_original "$out/unused" "$out/unused" unused:1 -- bash -c "exec 3<> /dev/tcp/$gpu/$port
    cat <&3 > /dev/null &
    while :; do echo \"\$((++n)) \$EPOCHREALTIME\" >&3; sleep 0.01; done"
sleep 2
take_point
forks=()
for i in 1 2; do fork "fork-$i"; forks+=("$fork"); done

# shellcheck disable=SC2317,SC2329  # these are called through check
{
sent() { in_machine "$1" cat /proc/net/snmp | awk '/^Tcp: [0-9]/ { print $12 }'; }
# Or the test would show nothing
goes_on_sending() { local before; before=$(sent "$1"); sleep 1; (( $(sent "$1") > before )); }
# Lines such as "TIME virtax-x203deb0 In IP 10.64.0.2.57490 > 172.31.99.2.9000: Flags ...". Every machine has a
# virtax-x interface, and what comes from it is forwarded through virtax-net0.
only_the_original() {
    awk -v server="$gpu.$port" '
        $2 == "virtax-net0" && $3 == "In" { forwarded++ }
        $2 ~ /^virtax-x/ && $3 == "In" { from[$2]++ }
        $2 ~ /^virtax-x/ && $3 == "Out" && $5 == server { to[$2]++ }
        END {
            for (i in from) if (from[i] > from[original]) original = i
            for (i in from) if (i != original) { left += from[i]; got += to[i] }
            print "from the original: " from[original] + 0 ", from the forks: " left + 0 ", forwarded: " forwarded + 0 ", given to the forks: " got + 0
            exit !(from[original] > 100 && forwarded == from[original] && !got)
        }' "$out/packets"
}
}
for i in 0 1; do check "fork-$((i + 1))-goes-on-sending" goes_on_sending "${forks[i]}"; done
sleep 5
for machine in "$original" "${forks[@]}"; do vx machine stop "$machine" > /dev/null; done
sleep 1
sudo pkill -INT -f "[t]cpdump -i any -nn tcp port $port"
sleep 1
check only-the-original-reaches-the-server only_the_original
cat "$out/only-the-original-reaches-the-server"
exit "$bad"
