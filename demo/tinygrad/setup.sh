#!/bin/sh
# Install tinygrad 0.10.0 from PyPI into build/ and apply our patch. Nothing outside build/ changes.
set -eu
cd "$(dirname "$0")"
rm -rf build && mkdir build
echo "tinygrad==0.10.0 --hash=sha256:d2c02b67e704ead674ff045b55bb6cd6ee179e0980071f9b5552ea90323c7674" > build/requirements.txt
python3 -m pip install --quiet --root-user-action=ignore --no-deps --no-compile --only-binary :all: --require-hashes --target build/site -r build/requirements.txt
patch --quiet -p1 -d build/site < cuda.patch
echo "patched tinygrad 0.10.0 in $PWD/build/site"
