#!/usr/bin/env bash
# Give the settings of the servers in ~/.regraft/ to the Rented GPU workflow, as secrets of this repository, or take
# them back. Run it on the computer where you ran up.sh --github.
#
#   deploy/gpu-server/github.sh set | delete    # with gh, the GitHub command line, signed in as you
#   deploy/gpu-server/github.sh files           # writes one file for each secret, to paste by hand
set -euo pipefail
umask 077
cd "$(dirname "$0")"
state=${REGRAFT_HOME:-$HOME/.regraft}
names=(REGRAFT_SERVERS REGRAFT_CA REGRAFT_SECRET REGRAFT_CONTROL)

files() {
    ls "$state"/servers/*/control > /dev/null 2>&1 || { echo "Run up.sh --github for each server first." >&2; exit 1; }
    mkdir -p "$state/github"
    cat "$state"/servers/*/address | paste -sd, - > "$state/github/REGRAFT_SERVERS"
    cat "$state"/servers/*/ca.pem > "$state/github/REGRAFT_CA"
    cat "$state/secret" > "$state/github/REGRAFT_SECRET"
    cat "$state"/servers/*/control "$state/control-key" > "$state/github/REGRAFT_CONTROL"
    echo "Servers: $(cat "$state/github/REGRAFT_SERVERS")"
}

case ${1-} in
files) files; echo "One file for each secret, named like it: $state/github/" ;;
set)
    files
    for name in "${names[@]}"; do gh secret set "$name" < "$state/github/$name"; done
    rm -r "$state/github"
    ;;
delete)
    for name in "${names[@]}"; do gh secret delete "$name" || true; done
    rm -rf "$state/github"
    ;;
*) sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
