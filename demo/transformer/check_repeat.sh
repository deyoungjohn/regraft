#!/bin/sh
# Train twice with the same options and compare the output and the weights. Extra options are passed on.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for run in 1 2; do
    "$here/build/transformer" --out "$work/weights$run" "$@" > "$work/log$run"
done
cat "$work/log1"
cmp "$work/log1" "$work/log2"
cmp "$work/weights1" "$work/weights2"
echo "repeatable: $(sha256sum < "$work/weights1" | cut -c1-64)"
