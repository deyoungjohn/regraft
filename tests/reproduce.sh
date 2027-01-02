#!/usr/bin/env bash
# Build Regraft and repeat its kill and fault tests on this computer, with one command. REPRODUCE.md explains the output.
#
#   tests/reproduce.sh --stand-in    # without a GPU, on the CPU stand-in for NVIDIA's driver
#   tests/reproduce.sh               # on this computer's NVIDIA GPU
#   tests/reproduce.sh --all         # the same, then the long tests and the measurements
#
# It needs Linux on x86_64. Servers and programs run here and talk over 127.0.0.1, ports 7443 and 7444. Everything it
# makes is in target/, tests/work/ and the build/ folders. Exit code 0 means that every test passed.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 2
stand_in='' all=''
case ${1-} in
"") ;;
--stand-in) stand_in=1 ;;
--all) all=1 ;;
*) sed -n '2,9s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac

fail() { echo "reproduce: $*" >&2; exit 2; }
[[ $(uname -sm) == "Linux x86_64" ]] || fail "this needs Linux on x86_64"
missing=
for tool in cargo cc make curl openssl python3 patch; do type -P "$tool" > /dev/null || missing+=" $tool"; done
[[ -z $missing ]] || fail "not installed:$missing. REPRODUCE.md says how to get them"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || fail "Python 3.10 or later is needed"
if [[ ! $stand_in ]]; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || fail "no NVIDIA GPU here. Try --stand-in"
fi

results=() bad=0
# part NAME COMMAND...: runs it, and remembers whether it passed
part() {
    local name=$1 start=$SECONDS; shift
    echo; echo "== $name"
    if "$@"; then results+=("PASS  $name ($((SECONDS - start)) s)"); else results+=("FAIL  $name"); bad=1; fi
}
# weights FILE SHA256 WHERE: compares with the weights of a run that is recorded in results/. A difference is not a
# failure, because Regraft promises the same bytes only on the same GPU model and driver.
weights() {
    local sum
    sum=$(sha256sum "$1" | cut -d' ' -f1)
    if [[ $sum == "$2" ]]; then echo "SAME       $sum, as on $3"
    else echo "DIFFERENT  $sum here, but $2 on $3"; fi
}

work=$PWD/tests/work
echo "== Build commit $(git rev-parse --short HEAD 2> /dev/null || echo unknown)"
build() {
    [[ -e $work/cuda/cuda.h ]] || deploy/virtax/cuda-header.sh "$work/cuda" || return
    export CUDA_INCLUDE=$work/cuda
    cargo build --release --locked --quiet -p regraft-shim -p regraft-server -p regraft-guest || return
    cargo build --release --locked --quiet -p regraft-shim --features fault-injection --target-dir target/fault || return
    make -s -C demo/transformer && make -s -C tests/programs || return
    if [[ $stand_in ]]; then
        make -s -C tests/standin && SERVER_LIB=$PWD/tests/standin/build tests/setup_local.sh "$work" "$PWD/target/release/regraft-server"
    else
        SERVER_LIB='' tests/setup_local.sh "$work" "$PWD/target/release/regraft-server"
    fi
}
build || fail "the build failed"
config=(--config "$work/config.json")
small=(--width 40 --layers 2 --batch 2 --context 32)

undisturbed() {
    [[ ! $stand_in ]] || local -x LD_LIBRARY_PATH=$PWD/tests/standin/build
    demo/transformer/build/transformer --out "$work/weights" --steps 5000 --log-every 1000 "${small[@]}" || return
    weights "$work/weights" 932b5555a5bdc0f68b3cfa71352b0f85d9131c3bbf324072e3bb6cf65dca4727 "an RTX 3090 in results/2026-12-31-virtax-one-3090"
}
kills() {
    if [[ $stand_in ]]; then python3 tests/g1.py "${config[@]}" --steps 300 --log-every 1 -- "${small[@]}"; return; fi
    python3 tests/g1.py "${config[@]}" || return
    # The newest results folder is the one that g1.py just made.
    local folder
    folder=$(find "$work/results" -mindepth 1 -maxdepth 1 | sort | tail -n 1)
    weights "$folder/001-direct/out" 3a6659af7cdd866bbdf4543f2e97146c842eb5ff68291e72260f6253da8eff4f "two RTX 3090s in results/2026-12-31-two-3090s"
}
faults() {
    if [[ $stand_in ]]; then python3 tests/faults.py "${config[@]}" --steps 800 --runs 10 -- "${small[@]}"
    else python3 tests/faults.py "${config[@]}" --steps 400; fi
}

[[ $stand_in ]] || part "The server on this GPU" bash server/scripts/gpu_check.sh
part "A run that nothing disturbs, without Regraft" undisturbed
part "Random kills, and a kernel that varies" kills
part "A missing log entry and a damaged checkpoint" faults
[[ ! $stand_in ]] || part "A server that goes silent" python3 tests/silent.py "${config[@]}" --runs 3 -- --steps 2000 --log-every 10 "${small[@]}"
if [[ $stand_in ]]; then
    part "Change servers while the program runs" python3 tests/live.py "${config[@]}" --runs 1 -- --steps 5000 --log-every 10 "${small[@]}"
fi
if [[ $all ]]; then
    part "Install the patched tinygrad" demo/tinygrad/setup.sh
    part "tinygrad, 40 kills" python3 tests/soak.py "${config[@]}" --program tinygrad --steps 1500 --kills 40 --checkpoint-kills 8
    part "Transformer, 100 kills" python3 tests/soak.py "${config[@]}" --steps 1500
    part "Random valid calls, 100 kills" python3 tests/soak.py "${config[@]}" --program stress --stress-steps 3000
    part "Measurements" python3 tests/measure.py "${config[@]}"
fi

echo; echo "== Result"
[[ ! $stand_in ]] || echo "On the CPU stand-in, which says nothing about a real GPU:"
printf '%s\n' "${results[@]}"
exit "$bad"
