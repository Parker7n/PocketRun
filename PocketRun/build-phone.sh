#!/bin/sh
# Cross-compile the ARM64 phone binary on x86 Linux with PGO (training runs under qemu).
# No LTO here: its ARM link step is very slow.
# Usage: ./build-phone.sh model.gguf [generate|train|use]   (no step = all three)
set -e
cfg() { cmake -B build-arm -DPGO=$1 \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+i8mm+fp16 -DCMAKE_EXE_LINKER_FLAGS=-static >/dev/null
  cmake --build build-arm -j4; }
step=${2:-all}
case $step in generate|all) cfg generate ;; esac
case $step in train|all) ./train.sh "$1" qemu-aarch64-static -cpu max build-arm/pocketrun ;; esac
case $step in use|all) cfg use ;; esac
