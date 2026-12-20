#!/usr/bin/env bash
# Build inside the locked vLLM image, even on a CPU-only build host.
set -euo pipefail
out=/opt/dgqwen4
lib=/usr/local/lib/python3.14/dist-packages/nvidia/cu13
cd /tmp

nvcc -DQ4_POOLED -DQ4_VARIABLE --frandom-seed=817441 -arch=sm_89 -O3 -shared -Xcompiler -fPIC -Xlinker --strip-all \
    /lab/exact_lib.cu -o "$out/libexact.so"
g++ -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -shared \
    -I"$lib/include" -I/usr/local/cuda/include /lab/hc_lt.cpp \
    -L"$lib/lib" -Wl,-rpath,"$lib/lib" -l:libcublasLt.so.13 -o "$out/libq4lt.so"

compile() {
    local src=$1 name=$2 seed=$3
    shift 3
    nvcc "$@" -std=c++20 --frandom-seed="$seed" -arch=sm_89 -O3 -shared \
        -Xcompiler -fPIC -Xlinker --strip-all "/lab/$src.cu" -o "$out/lib$name.so"
}
compile columns columns 110120 -DQ4_ROWS=5 -DQ4_SM=89
compile columns columns4 110120 -DQ4_ROWS=4 -DQ4_SM=89
compile bf_pack bfpack 871133
compile qsa_exact qsaexact 871133
compile mailbox mailbox 817462 -DQ4_MAIL_ROWS=24
compile gather gather 817483
compile score_join score_join 817483
