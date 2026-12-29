#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "${1:?usage: bash compile.sh OUTPUT_DIR}"
OUT="$(cd "$1" && pwd)"
cann="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.0.1}"
export PATH="$cann/bin:$PATH"
cd "$root/src"
bisheng -x asc --npu-arch=dav-2201 -std=c++17 -fPIC -O3 -shared \
    -I"$root/include" -I"$cann/include" -I"$cann/asc/include" -I"$cann/asc/include/basic_api" \
    -I"$cann/asc/include/adv_api" -I"$cann/asc/include/interface" \
    native.cpp -L"$cann/lib64" -lascendcl -lruntime -o "$OUT/libffpair.so"
file "$OUT/libffpair.so"
sha256sum "$OUT/libffpair.so"
ldd "$OUT/libffpair.so"
