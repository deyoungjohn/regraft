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

for name in original fork; do
    echo "== regraft-guest in $name"
    in_machine "${!name}" cat /run/regraft/guest.log
done
exit "$bad"
