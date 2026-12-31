# PocketRun source

This folder contains the PocketRun source code and helper scripts.

## Build

PocketRun uses llama.cpp as a dependency. From this folder:

```bash
pkg install git cmake clang
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

Run the built program with a GGUF model:

```bash
./build/pocketrun /path/to/model.gguf
```

Optional arguments: a context size (default 4096), `--greedy`, `--plain`, and `--threads N`.

See the repository's root README for download steps, feature details, benchmark usage, and compatibility notes. The MIT license is in the repository root.
