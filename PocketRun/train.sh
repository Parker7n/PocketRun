#!/bin/sh
# PGO training run: train.sh model.gguf command...   (command = the instrumented binary, maybe via qemu)
m=$1; shift
printf 'Write a short story about a lighthouse keeper.\nNow summarize it.\n' | "$@" "$m" ${CTX:-768} >/dev/null
printf 'List the steps to make bread.\nRepeat those steps.\n' | "$@" "$m" ${CTX:-768} --greedy >/dev/null
