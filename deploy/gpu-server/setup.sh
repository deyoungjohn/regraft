#!/usr/bin/env bash
# Runs on the GPU server, as root: builds regraft-server from the source tree this file is in, makes its
# certificate, starts it as the user regraft, and checks the GPU address in 10 processes. Safe to run again.
# Usually called by up.sh. To use it alone, first put a client's secret (64 hex digits) in /opt/regraft/secrets.
set -euo pipefail
umask 077
export DEBIAN_FRONTEND=noninteractive
fail() { echo "setup: $*" >&2; exit 1; }

src=$(cd "$(dirname "$0")/../.." && pwd)
home=/opt/regraft
[[ $EUID == 0 ]] || fail "run this as root"
[[ $(uname -m) == x86_64 ]] || fail "only x86_64 is supported"
[[ -s $home/secrets ]] || fail "$home/secrets is missing or empty"

echo "== GPU"
command -v nvidia-smi > /dev/null || fail "nvidia-smi not found, so this server has no NVIDIA driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== Tools"
missing=()
for tool in gcc:gcc curl:curl openssl:openssl python3:python3 flock:util-linux setpriv:util-linux useradd:passwd; do
    command -v "${tool%%:*}" > /dev/null || missing+=("${tool##*:}")
done
[[ -e /etc/ssl/certs/ca-certificates.crt ]] || missing+=(ca-certificates)
[[ -e /usr/include/stdlib.h ]] || missing+=(libc6-dev)
if (( ${#missing[@]} )); then
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "${missing[@]}" > /dev/null
fi
python3 -c 'import ctypes; ctypes.CDLL("libcuda.so.1"); ctypes.CDLL("libnvidia-ml.so.1")' ||
    fail "the NVIDIA driver libraries cannot be loaded"
export RUSTUP_HOME=$home/rust CARGO_HOME=$home/cargo
if [[ ! -x $CARGO_HOME/bin/cargo ]]; then
    url=https://static.rust-lang.org/rustup/archive/1.29.4/x86_64-unknown-linux-gnu/rustup-init
    curl -fsS --retry 3 -o "$home/rustup-init" "$url"
    echo "dd881cd289f588cae10e098b675fe77e2dc66cba7246a2ef2381f33a0f363c13  $home/rustup-init" | sha256sum -c --quiet || fail "the Rust installer did not download correctly"
    chmod +x "$home/rustup-init"
    version=$(sed -n 's/^channel = "\(.*\)"/\1/p' "$src/rust-toolchain.toml")
    "$home/rustup-init" -y --quiet --profile minimal --default-toolchain "$version" --no-modify-path > /dev/null
    rm "$home/rustup-init"
fi

echo "== Build"
CARGO_TARGET_DIR=$home/target "$CARGO_HOME/bin/cargo" build --release --locked --quiet \
    --manifest-path "$src/Cargo.toml" -p regraft-server

if [[ ! -s $home/server.pem || ! -s $home/server.key || ! -s $home/ca.pem ]] ||
    ! openssl x509 -checkend 86400 -noout -in "$home/server.pem" > /dev/null; then   # or it ends within a day
    echo "== Certificate"
    work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
    # Each server has its own CA, which signs this one certificate. Its key is then deleted, so nobody can
    # sign another. The name is unique because clients trust the CAs of several servers at once.
    cat > "$work/conf" <<END
[req]
distinguished_name = dn
prompt = no
[dn]
CN = regraft-ca-$(openssl rand -hex 8)
[ca]
basicConstraints = critical,CA:TRUE,pathlen:0
keyUsage = critical,keyCertSign
subjectKeyIdentifier = hash
[server]
basicConstraints = critical,CA:FALSE
keyUsage = critical,digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = DNS:regraft-server
authorityKeyIdentifier = keyid
END
    newkey=(-newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes)
    openssl req -x509 "${newkey[@]}" -days 30 -config "$work/conf" -extensions ca \
        -keyout "$work/ca.key" -out "$work/ca.pem" 2> /dev/null
    openssl req -new "${newkey[@]}" -config "$work/conf" -subj /CN=regraft-server \
        -keyout "$work/server.key" -out "$work/server.csr" 2> /dev/null
    openssl x509 -req -in "$work/server.csr" -CA "$work/ca.pem" -CAkey "$work/ca.key" -set_serial 1 -days 30 \
        -extfile "$work/conf" -extensions server -out "$work/server.pem" 2> /dev/null
    openssl verify -CAfile "$work/ca.pem" "$work/server.pem" > /dev/null || fail "the new certificate is not valid"
    mv "$work/server.key" "$work/server.pem" "$work/ca.pem" "$home/"
fi

# One line per client secret, however often setup runs.
sort -u "$home/secrets" -o "$home/secrets"
echo "This server accepts $(grep -cE '^[0-9A-Fa-f]{64}$' "$home/secrets") secret(s). To keep only yours, run up.sh --only-this-secret"

echo "== Start"
ctl=$home/regraft-ctl
if [[ -x $ctl ]]; then "$ctl" stop; fi
install -m 700 "$src/deploy/gpu-server/regraft-ctl" "$ctl"
install -m 755 "$home/target/release/regraft-server" "$home/regraft-server"
# The server takes data from the internet and gives GPU code to NVIDIA's compiler, so it does not run as root. Its user
# can read the key and the secrets, and can write only to the folder where the driver keeps compiled GPU code.
id -u regraft > /dev/null 2>&1 || useradd --system --user-group --no-create-home --home-dir "$home/cache" --shell /usr/sbin/nologin regraft
for device in /dev/nvidia[0-9]* /dev/nvidiactl /dev/nvidia-uvm; do
    group=$(stat -c %G "$device" 2> /dev/null) || continue
    if [[ $group != root && $group != UNKNOWN ]]; then usermod -aG "$group" regraft; fi
done
chown root:regraft "$home" "$home"/{secrets,server.key,server.pem}
chmod 750 "$home"
chmod 640 "$home"/{secrets,server.key,server.pem}
install -d -m 700 -o regraft -g regraft "$home/cache"
"$ctl" start

# RunPod and Vast.ai give the public address to the container's first process, and SSH sessions do not inherit it.
first_env() { tr '\0' '\n' < /proc/1/environ | sed -n "s/^$1=//p"; }
ip=$(first_env RUNPOD_PUBLIC_IP); port=$(first_env RUNPOD_TCP_PORT_7443)
[[ -n $ip && -n $port ]] || { ip=$(first_env PUBLIC_IPADDR); port=$(first_env VAST_TCP_PORT_7443); }
if [[ -n $ip && -n $port ]]; then echo "$ip:$port"; fi > "$home/address"

echo "== GPU address test, on this server"
rm -f "$home/test-secret"   # older versions left this copy of a secret behind if the test failed
python3 "$src/server/scripts/test_address.py" --server 127.0.0.1:7443 --ca "$home/ca.pem" \
    --secret-file "$home/secrets" --server-log "$home/server.log" ||
    { tail -n 20 "$home/server.log" >&2; fail "the GPU address test failed. The lines above are from $home/server.log"; }
