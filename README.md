# PocketRun

Small chat runner for GGUF models supported by llama.cpp. `main.cpp` is the chat loop; `draft.h` implements speculative draft-token prediction.

## Features

- `--greedy`: deterministic decoding
- `--plain`: disable guessing for baseline comparisons
- `--threads N`: choose the number of CPU threads
- Adaptive conversation-cache compression based on available RAM

## Android / Termux

The supplied `pocketrun` executable is an ARM64 Linux binary. Compatibility with a particular Android/Termux environment should be verified before relying on it. The source can be built in Termux using the included `build-phone.sh` workflow.

## Build

Install Git, CMake, and a C++ compiler, then follow the instructions in `CMakeLists.txt` and `build-phone.sh`. The project uses llama.cpp as a build-time dependency; see the build scripts for the expected checkout and configuration.

## Benchmarking

Use `bench.py` to compare runner builds against a GGUF model. See the script's usage and the command examples in the original source README.

## Performance claims

Performance depends on the model, hardware, quantization, context, and benchmark settings. Treat speedup claims as workload-specific and verify them with repeatable benchmarks.

## License

No license file was included in the supplied source archive. Do not assume the repository grants reuse rights until a license is selected and added.
