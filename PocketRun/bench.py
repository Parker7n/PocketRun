#!/usr/bin/env python3
"""Compare builds: bench.py model.gguf binary [binary...]. Plain greedy decoding, runs interleaved."""
import re, statistics, subprocess, sys
PROMPTS = ["Tell me about the ocean.", "Copy this code and rename total to sum: int total = 0; for (int i = 0; i < n; i++) { total += a[i]; } return total;"]
model, bins = sys.argv[1], sys.argv[2:]
speeds = {(b, p): [] for b in bins for p in PROMPTS}
texts = {}
for _ in range(5):
    for p in PROMPTS:
        for b in bins:
            r = subprocess.run([b, model, "1024", "--greedy", "--plain"], input=p + "\n", capture_output=True, text=True, timeout=120)
            speeds[b, p].append(float(re.search(r"([\d.]+) tok/s", r.stderr).group(1)))
            texts[b, p] = r.stdout
for b in bins:
    med = [statistics.median(speeds[b, p]) for p in PROMPTS]
    gain = [100 * (m / statistics.median(speeds[bins[0], p]) - 1) for m, p in zip(med, PROMPTPS)]
    same = all(texts[b, p] == texts[bins[0], p] for p in PROMPTS)
    print(f"{b:24} tok/s {med[0]:6.1f} {med[1]:6.1f}  gain {gain[0]:+5.1f}% {gain[1]:+5.1f}%  same text: {same}")
