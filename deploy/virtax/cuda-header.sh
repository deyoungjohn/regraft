#!/usr/bin/env bash
# Download cuda.h of CUDA 12.9 into FOLDER, from NVIDIA's package on PyPI. The demo programs need nothing else.
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: cuda-header.sh FOLDER" >&2; exit 2; }
url=https://files.pythonhosted.org/packages/bc/46/a92db19b8309581092a3add7e6fceb4c301a3fd233969856a8cbf042cd3c/nvidia_cuda_runtime_cu12-12.9.79-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
sum=25bba2dfb01d48a9b59ca474a1ac43c6ebf7011f1b0b8cc44f54eb6ac48a96c3
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
curl -fsS --retry 3 -o "$work/cuda.whl" "$url"
echo "$sum  $work/cuda.whl" | sha256sum -c --quiet
python3 -m zipfile -e "$work/cuda.whl" "$work/files"
mkdir -p "$1"
cp -R "$work/files/nvidia/cuda_runtime/include/." "$1/"
