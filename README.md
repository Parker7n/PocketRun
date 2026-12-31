# ⚡ PocketRun — Make Every Token Count

**A lightweight, performance-focused chat runner for GGUF language models.**

PocketRun is built to squeeze more useful generation out of your hardware. It pairs llama.cpp with an adaptive speculative-decoding system that predicts likely next tokens, checks those predictions in batches, and adjusts its drafting strategy as it runs.

Whether you're experimenting with local models on an Android phone or building on desktop Linux, PocketRun gives you a compact runner with practical controls and performance feedback.

> **No magic speed promises:** real-world results depend on your model, device, quantization, context length, and workload. Run the included benchmark script to measure your own results.

## 🚀 What makes PocketRun different?

- **Adaptive speculative decoding** — predicts candidate tokens and verifies them together, aiming to reduce generation overhead when predictions are accepted.
- **Learns as it runs** — measures pass times and accepted guesses, then adjusts how far ahead it drafts.
- **Memory-aware operation** — selects cache and model-loading settings based on available RAM, with a fallback for models that do not fit comfortably.
- **Automatic CPU thread selection** — chooses a starting thread count based on the device's reported CPU frequency clusters.
- **You stay in control** — use `--greedy` for deterministic output, `--plain` for a no-drafting comparison, or `--threads N` to set the thread count yourself.
- **Built around llama.cpp** — works with GGUF models supported by the llama.cpp version used for the build.

## 📦 Get PocketRun

### Download the source

1. Open the [PocketRun repository](https://github.com/Parker7n/PocketRun).
2. Select **Code**.
3. Choose **Download ZIP** to download the repository.
4. Extract the ZIP. The project source is inside the `PocketRun/` folder.

You can also clone the repository:

```bash
git clone https://github.com/Parker7n/PocketRun.git
cd PocketRun/PocketRun
```

### Download a ready-made Android binary

The repository's source folder is the main distribution at this stage. A prebuilt ARM64 executable may be added as a separate release after compatibility and runtime requirements are verified. The executable previously supplied with the project is not currently published as a GitHub Release.

## 🛠️ Build from source

PocketRun uses llama.cpp as a build-time dependency. From inside the `PocketRun/` source directory:

```bash
# Install the required tools (Termux)
pkg install git cmake clang

# Get llama.cpp beside the PocketRun source files
git clone --depth 1 https://github.com/ggml-org/llama.cpp

# Configure and build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

The resulting executable is located at:

```
build/pocketrun
```

### Run a model

Pass the path to a GGUF model:

```bash
./build/pocketrun /path/to/model.gguf
```

Optional arguments:

| Argument | What it does |
|---|---|
| `[context]` | Sets the context size (default: `4096`) |
| `--greedy` | Uses deterministic greedy sampling |
| `--plain` | Disables speculative drafting for comparison |
| `--threads N` | Sets the CPU thread count |

Example:

```bash
./build/pocketrun /path/to/model.gguf 4096 --threads 4
```

## 📊 Measure the difference

The included `bench.py` script compares runner binaries using the same model and prompts. Build a baseline and a PocketRun executable, then run:

```bash
python3 bench.py /path/to/model.gguf /path/to/baseline /path/to/pocketrun
```

For a meaningful comparison, use the same model file, device, power mode, context settings, and test conditions. Repeat runs and compare the results rather than relying on a single speed figure.

## 🧩 Project files

| File | Purpose |
|---|---|
| `main.cpp` | Main chat loop, model loading, sampling, and token generation |
| `draft.h` | Adaptive speculative-decoding logic |
| `CMakeLists.txt` | CMake build configuration |
| `build-phone.sh` | ARM64 phone cross-build workflow |
| `train.sh` | Profile-guided optimization training helper |
| `bench.py` | Runner benchmark comparison |

## ⚠️ Compatibility notes

- PocketRun is a command-line runner, not a graphical chat app.
- The supplied source targets the llama.cpp API expected by its code; upstream API changes may require updates.
- The phone build script is a cross-compilation workflow and has additional toolchain requirements.
- GPU, Windows, and macOS configurations are not guaranteed by the supplied scripts.
- Model memory requirements vary. A model that loads successfully may still run slowly if the device has to page data from storage.

## 📄 License

PocketRun is released under the **MIT License**. You may use, modify, and redistribute it, including in commercial projects, as long as you retain the copyright and license notice with copies or substantial portions of the software. See [LICENSE](LICENSE).

---

**PocketRun — local models, tuned token by token.**
