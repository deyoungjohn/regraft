#!/usr/bin/env bash
# Install a one-server Virtax cluster on this computer, with Regraft's guest service and machine image.
# Made for a throwaway Ubuntu 24.04 server with /dev/kvm, Docker and sudo without a password, such as a GitHub
# runner. It lets this user log in to this computer over SSH and changes the firewall.
#
#   deploy/virtax/install.sh FOLDER    # FOLDER receives vx, the cluster's keys and env.sh
set -euo pipefail
version=0.1.27
fail() { echo "install: $*" >&2; exit 1; }
[[ $# == 1 ]] || { sed -n '2,6s/^# \{0,1\}//p' "$0"; exit 2; }
[[ -e /dev/kvm ]] || fail "this computer has no /dev/kvm"
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
umask 077
mkdir -p "$1"; cd "$1"; work=$PWD

echo "== Virtax $version"
base=https://storage.googleapis.com/virtax-releases/releases/$version
for file in SHA256SUMS vx-linux-x86_64.tar.gz virtax-install-linux-x86_64; do
    curl -fsS --retry 3 -O "$base/$file"
done
sha256sum -c --ignore-missing --quiet SHA256SUMS
tar -xzf vx-linux-x86_64.tar.gz vx
chmod +x vx virtax-install-linux-x86_64

echo "== Images"
# Public registries limit downloads from shared addresses, so try the mirrors too.
for registry in mirror.gcr.io/library public.ecr.aws/docker/library docker.io/library none; do
    [[ $registry != none ]] || fail "no public registry answered"
    if docker pull -q "$registry/registry:2" && docker pull -q "$registry/rust:1-bookworm" &&
        docker pull -q "$registry/debian:bookworm-slim"; then break; fi
done
docker rm -f regraft-registry > /dev/null 2>&1 || true
docker run -d --name regraft-registry -p 5000:5000 "$registry/registry:2" > /dev/null
for image in machine guest; do
    git -C "$repo" archive HEAD | docker build -q --build-arg "REGISTRY=$registry" --target "$image" \
        -t "localhost:5000/regraft-$image:latest" -f deploy/machine/Dockerfile -
done
for image in machine guest; do
    for try in 1 2 3 4 5; do
        if docker push -q "localhost:5000/regraft-$image:latest"; then break; fi
        [[ $try != 5 ]] || fail "cannot push to the local registry"
        sleep 1
    done
done
# Only the build needed these, and Virtax wants 20 GiB of free disk.
docker builder prune -af > /dev/null

echo "== Cluster"
# The installer reaches every server over SSH, this one too.
mkdir -p ~/.ssh
[[ -e ~/.ssh/regraft-virtax ]] || ssh-keygen -q -t ed25519 -N '' -C regraft-virtax -f ~/.ssh/regraft-virtax
touch ~/.ssh/authorized_keys ~/.ssh/config
grep -qxFf ~/.ssh/regraft-virtax.pub ~/.ssh/authorized_keys ||
    cat ~/.ssh/regraft-virtax.pub >> ~/.ssh/authorized_keys
grep -qx 'Host regraft-virtax' ~/.ssh/config || cat >> ~/.ssh/config <<END
Host regraft-virtax
    HostName 127.0.0.1
    User $USER
    IdentityFile ~/.ssh/regraft-virtax
    StrictHostKeyChecking accept-new
END
sudo systemctl start ssh
ssh regraft-virtax true || fail "cannot log in to this computer over SSH"

dev=$(ip route show default | awk '{ print $5; exit }')
ip=$(ip -4 -o addr show dev "$dev" | awk '{ split($4, a, "/"); print a[1]; exit }')
sed "s/@IP@/$ip/g; s/@DEV@/$dev/g; s/@VERSION@/$version/g" "$here/cluster.toml.in" > cluster.toml
./virtax-install-linux-x86_64 up cluster.toml

# Docker drops forwarded traffic, which would leave machines without internet access.
rule() { sudo iptables -C DOCKER-USER "$@" 2> /dev/null || sudo iptables -I DOCKER-USER "$@"; }
rule -s 10.64.0.0/10 -j ACCEPT
rule -d 10.64.0.0/10 -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT

cat > env.sh <<END
export PATH=$work:\$PATH VIRTAX_API=$ip REGRAFT_MACHINE_IMAGE=$ip:5000/regraft-machine:latest
VIRTAX_API_KEY=\$(cat $work/.virtax-state/api-key); export VIRTAX_API_KEY
END
# Virtax fetches from a private address only with a saved sign-in. The local registry accepts any.
credentials=$(source ./env.sh && echo unused | vx registry-credential create "$ip:5000" --username regraft --password-stdin)
echo "export REGRAFT_IMAGE_CREDENTIALS=$(grep -oE 'rgc_[0-9a-f]+' <<< "$credentials" | head -n 1)" >> env.sh
echo "Ready. Run: source $work/env.sh"
