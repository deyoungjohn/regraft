# shellcheck shell=bash
# shellcheck disable=SC2034  # the scripts that source this read its variables
# Shared by check.sh and train.sh, which source it. Needs the variables from env.sh.

out=$(mktemp -d)
bad=0
trap 'rm -rf "$out"' EXIT

vx() { timeout 120 "$(type -P vx)" "$@"; }

# check NAME COMMAND...: prints PASS or FAIL. The output stays in $out/NAME
check() {
    local name=$1 start=${EPOCHREALTIME/./}; shift
    if "$@" > "$out/$name" 2>&1; then
        echo "PASS $name ($(( (${EPOCHREALTIME/./} - start) / 1000 )) ms)"
    else
        echo "FAIL $name"; tail -c 2000 "$out/$name"; bad=1; return 1
    fi
}
must() {
    if check "$@"; then return; fi
    echo "The remaining checks need this one."
    [[ -z ${original-} ]] || { echo "What the machine's command wrote:"; vx machine logs "$original"; }
    exit 1
}
# The first ID of a kind, such as mch, in the output of an earlier check
id() { grep -oE "$1_[0-9a-f]+" "$out/$2" | head -n 1; }
in_machine() { local machine=$1; shift; vx machine exec "$machine" -- "$@"; }

# told MACHINE PATTERN: whether regraft-guest's log gets a matching line within 10 s
told() {
    local log
    for _ in {1..20}; do
        log=$(in_machine "$1" cat /run/regraft/guest.log 2>&1)
        if grep -E "$2" <<< "$log"; then return 0; fi
        sleep 0.5
    done
    echo "$log"; return 1
}

# start_original CA_FILE SECRET_FILE SERVERS [OPTIONS...] -- COMMAND...: sets $original and $net
start_original() {
    local ca=$1 secret=$2 servers=$3 store; shift 3
    must network vx network create --name regraft
    net=eth0=$(id net network)
    must store vx secret store create --name regraft
    store=$(id sto store)
    must secret-ca vx secret set "$store/CA" --file "$ca"
    must secret vx secret set "$store/SECRET" --file "$secret"
    must disk vx disk from-image "$REGRAFT_MACHINE_IMAGE" --credentials "$REGRAFT_IMAGE_CREDENTIALS" --name regraft
    must disk-ready vx disk wait "$(id dsk disk)"
    must create vx machine create "$(id dsk disk)" --name original --memory 512M --net "$net" \
        --file "/run/secrets/regraft-ca.pem=$store/CA" --file "/run/secrets/regraft-secret=$store/SECRET:0400" \
        --env "REGRAFT_SERVERS=$servers" --wait "$@"
    original=$(id mch create)
}

# take_point: captures $original and sets $point
take_point() {
    must capture vx machine capture "$original" --name point
    point=$(id pnt capture)
    # The capture command returns before the hook has finished.
    must point-ready vx point wait "$point"
    must point vx point get "$point"
}

# fork NAME: starts a machine from $point and sets $fork
fork() {
    must "copy-$1" vx disk copy "$(id dsk point)" --name "$1"
    must "$1" vx machine create "$(id dsk "copy-$1")" --point "$point" --name "$1" --net "$net" --wait
    fork=$(id mch "$1")
}
