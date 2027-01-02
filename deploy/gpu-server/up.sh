#!/usr/bin/env bash
# Set up and start regraft-server on a rented GPU server, from your own computer.
#
#   deploy/gpu-server/up.sh [--github] [--only-this-secret] [--address HOST:PORT] SSH_DESTINATION [SSH_OPTIONS...]
#   deploy/gpu-server/up.sh root@203.0.113.7 -p 22011 -i ~/.ssh/id_ed25519
#
# --address is how clients reach port 7443 of the server. Without it, the script uses the mapping that
# RunPod or Vast.ai publishes, or else the SSH host and port 7443. --github also lets a GitHub run stop and start
# regraft-server there, with a key that can do nothing else. --only-this-secret makes the server forget every other
# secret, which is needed after one has leaked or been replaced. See deploy/README.md.
set -euo pipefail
umask 077

usage() { sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2; }
address='' github='' write='>>'
while [[ ${1-} == --* ]]; do
    case $1 in
    --github) github=1; shift ;;
    --only-this-secret) write='>'; shift ;;
    --address) [[ $# -ge 2 ]] || usage; address=$2; shift 2 ;;
    *) usage ;;
    esac
done
[[ $# -ge 1 && $1 != -* ]] || usage
dest=$1; shift
remote() { ssh -o ServerAliveInterval=15 "$@"; }   # options must come before the destination
on_server() { local command=$1; shift; remote "${ssh_options[@]+"${ssh_options[@]}"}" "$dest" "$command"; }
ssh_options=("$@")

repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
state=${REGRAFT_HOME:-$HOME/.regraft}
mkdir -p "$state/servers"
git -C "$repo" diff --quiet HEAD || echo "Note: uncommitted changes are not sent. The server gets the last commit." >&2

# This machine's secret is made here once, and every server learns it.
[[ -s $state/secret ]] || openssl rand -hex 32 > "$state/secret"

echo "== Sending commit $(git -C "$repo" rev-parse --short HEAD) to $dest"
git -C "$repo" archive --format=tar HEAD |
    on_server 'umask 077 && mkdir -p /opt/regraft && rm -rf /opt/regraft/src && mkdir /opt/regraft/src && tar -xf - -C /opt/regraft/src'
on_server "umask 077 && cat $write /opt/regraft/secrets" < "$state/secret"

on_server 'bash /opt/regraft/src/deploy/gpu-server/setup.sh' < /dev/null

if [[ -z $address ]]; then
    address=$(on_server 'cat /opt/regraft/address' < /dev/null)
    [[ -n $address ]] || address=$(ssh -G "${ssh_options[@]+"${ssh_options[@]}"}" "$dest" | awk '$1 == "hostname" { print $2 }'):7443
fi

echo "== Connecting to $address from here"
new=$(mktemp -d); trap 'rm -rf "$new"' EXIT
echo "$address" > "$new/address"
# The first line makes the shim accept this CA for this address only. Every server has a CA of its own.
{ echo "# server $address"; on_server 'cat /opt/regraft/ca.pem' < /dev/null; } > "$new/ca.pem"
if ! python3 "$repo/server/scripts/test_address.py" --server "$address" --ca "$new/ca.pem" \
    --secret-file "$state/secret" --sessions 1; then
    echo "The server runs, but this computer did not get a session at $address." >&2
    echo "Check that TCP port 7443 is public, and pass its public address with --address." >&2
    exit 1
fi

entry=$state/servers/${address//[^A-Za-z0-9.-]/_}
mkdir -p "$entry"
cp "$new/address" "$new/ca.pem" "$entry/"

if [[ $github ]]; then
    echo "== Letting GitHub runs stop and start it"
    [[ -s $state/control-key ]] || ssh-keygen -q -t ed25519 -N '' -C regraft-control -f "$state/control-key"
    # SSH runs only this command for the key, and regraft-ctl refuses any word but its own.
    # shellcheck disable=SC2016  # the server's shell expands the variable
    { printf 'restrict,command="/opt/regraft/regraft-ctl \\"$SSH_ORIGINAL_COMMAND\\"" '; cat "$state/control-key.pub"; } |
        on_server 'umask 077; mkdir -p ~/.ssh; cd ~/.ssh; touch authorized_keys
            { grep -v " regraft-control$" authorized_keys; cat; } > regraft-new; cat regraft-new > authorized_keys; rm regraft-new'
    host_key=$(on_server 'cat /etc/ssh/ssh_host_ed25519_key.pub || cat /etc/ssh/ssh_host_*_key.pub' < /dev/null | awk '{ print $1, $2; exit }')
    ssh -G "${ssh_options[@]+"${ssh_options[@]}"}" "$dest" | awk -v address="$address" -v key="$host_key" '
        $1 == "user" { user = $2 } $1 == "hostname" { host = $2 } $1 == "port" { port = $2 }
        END { print "server", address, user "@" host, port, key }' > "$entry/control"
    echo "$host_key" | awk -v host="$(cut -d' ' -f3 "$entry/control" | sed 's/.*@//')" -v port="$(cut -d' ' -f4 "$entry/control")" \
        '{ print host ",[" host "]:" port, $0 }' > "$new/hosts"
    ssh -i "$state/control-key" -p "$(cut -d' ' -f4 "$entry/control")" -o IdentitiesOnly=yes -o BatchMode=yes \
        -o "UserKnownHostsFile=$new/hosts" "$(cut -d' ' -f3 "$entry/control")" status < /dev/null ||
        { echo "The server runs, but the key for GitHub does not work there." >&2; exit 1; }
fi
cat "$state"/servers/*/ca.pem > "$state/ca.pem"

cat <<END

Ready. Settings for the shim, covering every server in $state/servers:
  REGRAFT_SERVERS=$(cat "$state"/servers/*/address | paste -sd, -)
  REGRAFT_CA_FILE=$state/ca.pem
  REGRAFT_SECRET_FILE=$state/secret
END
