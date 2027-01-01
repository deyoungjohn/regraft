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
for file in vx-linux-x86_64.tar.gz virtax-install-linux-x86_64; do curl -fsS --retry 3 -O "$base/$file"; done
# From SHA256SUMS of that release. They are kept here so that whoever changes the files there cannot change them too.
sha256sum -c --quiet <<END
ca399501fcf9b8364fad522534290d08935079ad369d5fa97fb0ba3e8ff4679a  vx-linux-x86_64.tar.gz
8effa1890d49fe3a1490805761eccfdb0b20040fc9b2c67538a7976b8d211bdd  virtax-install-linux-x86_64
END
tar -xzf vx-linux-x86_64.tar.gz vx
chmod +x vx virtax-install-linux-x86_64

echo "== Images"
store_image=registry:2@sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373
base_images=$(sed -n 's|^FROM ${REGISTRY}/\([^ ]*\) .*|\1|p' "$repo/deploy/machine/Dockerfile")
# Public registries limit downloads from shared addresses, so try the mirrors too.
for registry in mirror.gcr.io/library public.ecr.aws/docker/library docker.io/library none; do
    [[ $registry != none ]] || fail "no public registry answered"
    pulled=1
    for image in "$store_image" $base_images; do docker pull -q "$registry/$image" || { pulled=''; break; }; done
    [[ ! $pulled ]] || break
done
docker rm -f regraft-registry > /dev/null 2>&1 || true
# This registry has no password, so no other computer may reach it. Docker's published ports go around ufw, so
# the only one is on 127.0.0.1, for the push below. Virtax reads it at a fixed address on a bridge in this computer.
store=172.31.98.2
docker network inspect regraft-registry > /dev/null 2>&1 ||
    docker network create --subnet 172.31.98.0/24 regraft-registry > /dev/null
docker run -d --name regraft-registry --network regraft-registry --ip "$store" -p 127.0.0.1:5000:5000 \
    "$registry/$store_image" > /dev/null
for image in machine guest; do
    git -C "$repo" archive HEAD | docker build -q --build-arg "REGISTRY=$registry" --target "$image" \
        -t "localhost:5000/regraft-$image:latest" -f deploy/machine/Dockerfile -
done
for try in 1 2 3 4 5; do
    if curl -fsS --noproxy "$store" "http://$store:5000/v2/" > /dev/null; then break; fi
    [[ $try != 5 ]] || fail "the local registry does not answer at $store"
    sleep 1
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
sed "s/@IP@/$ip/g; s/@REGISTRY@/$store:5000/g; s/@DEV@/$dev/g; s/@VERSION@/$version/g" "$here/cluster.toml.in" > cluster.toml
if curl -s --noproxy "$ip" -m 3 "http://$ip:5000/v2/" > /dev/null; then
    fail "something answers on $ip:5000. The registry has no password, so it must not be reachable there"
fi
./virtax-install-linux-x86_64 up cluster.toml

# Docker drops forwarded traffic, which would leave machines without internet access.
rule() { sudo iptables -C DOCKER-USER "$@" 2> /dev/null || sudo iptables -I DOCKER-USER "$@"; }
rule -s 10.64.0.0/10 -j ACCEPT
rule -d 10.64.0.0/10 -m conntrack --ctstate RELATED,ESTABLISHED -j ACCEPT
# Last, so that it comes first. Docker 28 and later keep machines away from the registry, which has no password. With an
# older one, the first rule would let every machine replace the images in it.
rule -s 10.64.0.0/10 -d 172.31.98.0/24 -j DROP

cat > env.sh <<END
export PATH=$work:\$PATH VIRTAX_API=$ip REGRAFT_MACHINE_IMAGE=$store:5000/regraft-machine:latest
VIRTAX_API_KEY=\$(cat $work/.virtax-state/api-key); export VIRTAX_API_KEY
END
# Virtax fetches from a private address only with a saved sign-in. The local registry accepts any.
credentials=$(source ./env.sh && echo unused | vx registry-credential create "$store:5000" --username regraft --password-stdin)
echo "export REGRAFT_IMAGE_CREDENTIALS=$(grep -oE 'rgc_[0-9a-f]+' <<< "$credentials" | head -n 1)" >> env.sh
echo "Ready. Run: source $work/env.sh"
