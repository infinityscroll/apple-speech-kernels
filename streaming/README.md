# Faster BigVGAN streaming in Drifting-TTS on Apple silicon

[This patch](drifting-metal.patch) changes the existing opt-in Metal path in [Drifting-TTS](https://github.com/kadirnar/drifting-tts/tree/bd04a1d927dd2f4c8f57856c6f320abd65371fbf). It keeps the same weights, API, default behavior, synthesis options and streaming windows. The [previous Metal implementation](https://github.com/kadirnar/drifting-tts/pull/29) already fused the filters and Snake activation. This change shares intermediate samples across nearby output frames.

With the patch applied, the existing CLI flag `--fused-activations` or Python option `fused_activations=True` selects the new path. CPU and Vocos continue to use their original implementations.

```python
from drifting_tts.mlx import Synthesizer

synth = Synthesizer.from_pretrained(
    revision="0906c46992410a2032c6f5777b887f8f1780a6fd",
    fused_activations=True,
)
for audio, info in synth.stream("Merhaba, nasılsınız?", speaker="studio"):
    print(audio.shape, info["elapsed_seconds"])
```

## Streaming results on one Apple M4 Max

The primary comparison holds the speech model and seed fixed and changes only the Metal kernel. Both runs include text normalization, the acoustic model, streaming decode, prefetch and delivery of float32 audio to host memory. Timing ends after the last chunk and GPU synchronization. Startup, weight loading, network and sound-device latency are excluded.


All 60 pairs had identical output hashes and identical chunk lengths, covering 12,068,800 float32 samples including pauses. The patched version delivered the first audio earlier in 54 of 60 pairs and finished earlier in 59. The [raw paired measurements for BigVGAN-v2](results/v2-paired.json) and [BigVGAN-base](results/base-paired.json) include the timing order and SHA-256 digests for each run.

| Vocoder | Timing | Pairs improved | Median reduction per pair |
|---|---|---:|---:|
| BigVGAN-v2 | First audio | 29/30 | 27.0% |
| BigVGAN-v2 | Entire output | 30/30 | 21.6% |
| BigVGAN-base | First audio | 25/30 | 20.7% |
| BigVGAN-base | Entire output | 29/30 | 30.8% |

Each cell below gives the median milliseconds for the upstream Metal kernel followed by the patched kernel. The percentage table takes the median of the individual fractional savings, so it can differ from the ratio of the two medians.

| Vocoder | Input | First audio in ms | Entire output in ms |
|---|---|---:|---:|
| BigVGAN-v2 | short sentence | 140.4 → 115.4 | 175.3 → 140.1 |
| BigVGAN-v2 | long sentence | 173.5 → 113.0 | 719.8 → 561.3 |
| BigVGAN-v2 | 4-sentence paragraph | 164.8 → 133.4 | 2122.1 → 1638.4 |
| BigVGAN-base | short sentence | 71.9 → 61.0 | 103.9 → 84.3 |
| BigVGAN-base | long sentence | 100.9 → 86.8 | 328.8 → 237.6 |
| BigVGAN-base | 4-sentence paragraph | 71.9 → 61.5 | 971.1 → 621.6 |

Each input was repeated with seeds 0–9. Each kernel went first five times per prompt in a preshuffled order, after warmup. Three distinct texts limit generalization. [The paired script](pairs.py) switches implementations within one process and one loaded model. A seed-zero comparison also checked each output against the original unfused polyphase path. The largest difference on those six waveforms was 4.25 × 10⁻⁵, with at least 102 dB of signal to error. Byte equality applies to the old versus new **Metal** path.

## Separate upstream benchmark

[The project's benchmark](https://github.com/kadirnar/drifting-tts/blob/bd04a1d927dd2f4c8f57856c6f320abd65371fbf/scripts/bench_mlx_ttfa.py) ran unchanged in a fresh process per configuration. The default streaming settings use a 256 ms first chunk, prefetch, float32 inference, no whole-graph compilation and a 256 MiB allocator cache limit. The table shows the first-audio and completion medians in milliseconds for ten measured runs per prompt, following a first call and two warmups. [All raw runs](results/) include cold calls and memory metrics. Execution order and host load can affect these separate runs. Use the paired comparison above to judge the patch.

| Configuration | Short, first / total | Long, first / total | Paragraph, first / total | Runs needing extra buffering |
|---|---:|---:|---:|---:|
| [v2-stock](results/v2-stock.json) | 403.4 / 447.7 | 527.0 / 1707.6 | 510.6 / 5053.0 | 20/30 |
| [v2-before](results/v2-before.json) | 149.8 / 280.7 | 240.8 / 795.4 | 198.6 / 2507.9 | 10/30 |
| [v2-tiled](results/v2-tiled.json) | 139.1 / 193.1 | 170.5 / 633.8 | 148.4 / 2081.4 | 2/30 |
| [base-stock](results/base-stock.json) | 171.3 / 208.4 | 203.1 / 791.2 | 216.0 / 2548.4 | 18/30 |
| [base-before](results/base-before.json) | 95.4 / 131.2 | 120.3 / 530.1 | 121.6 / 1174.0 | 0/30 |
| [base-tiled](results/base-tiled.json) | 68.2 / 84.9 | 102.9 / 273.8 | 119.3 / 949.0 | 0/30 |
| [vocos](results/vocos.json) | 13.9 / 15.1 | 30.6 / 52.7 | 34.2 / 174.2 | 0/30 |

The stock rows use the default polyphase path. The before rows select the original opt-in Metal code, and tiled rows use the patch. Vocos-ft uses a different decoder and was faster than every BigVGAN configuration tested. The benefit here is preserving the existing BigVGAN Metal output. A positive playback deficit measures a potential gap inferred from the arrival of host audio. It does not measure speaker hardware.

## What changed

Each output needs twelve consecutive anti-aliased Snake values with stride two. Sixteen neighboring outputs therefore span 42 upsampled positions per channel. The old loop evaluates the nonlinearity 192 times per channel for those outputs. A 16-by-16 Metal threadgroup now evaluates it 42 times and reuses the values in 2,688 bytes of threadgroup memory. Threads beyond the channel boundary still reach the barrier. Each filter retains its previous accumulation order, and the upsampled index is clamped before computing source taps.

Two corrections came out of the comparison.

- MLX can supply a small input from the Metal constant address space. Hard-coding a device pointer caused a compiler error for shapes such as `[2, 1, 1]` in MLX 0.32.5. Pointer type inference handles both. Compare [before](drift-short.log) and [after](pinned-short.log) or run `check_short.py` against each checkout.
- The upstream CPU fixture made the tiny generator silently use the same path on both passes. The direct standalone kernel assertion still exercised Metal on this machine. The patch explicitly scopes the generator comparison to the GPU and tests partial tiles. [An instrumented probe](activations.json) counted zero fused calls under the CPU fixture and 17 on the GPU.

[The shape sweep](check_activation.py) covered 240 cases across ten channel counts and twelve lengths with batch size two, including transposed views. The maximum absolute error against the ordinary polyphase activation was 3.82 × 10⁻⁶ or less. The old kernel failed to compile on six cases. For the other 234 the maximum difference from the old kernel was zero.

## Reproduce

Use a fresh extraction of the review ZIP on an Apple silicon Mac with Git, curl and uv. Keep an untouched copy of `results` to compare with fresh measurements. [The weights](https://huggingface.co/Vyvo/drifting-tts-tr/tree/0906c46992410a2032c6f5777b887f8f1780a6fd/mlx) are downloaded separately and checked against [SHA-256 hashes](weights.sha256). The primary benchmark uses the published `studio` preset and the project's own three Turkish prompts. No external speech service or custom voice is required.

```bash
shasum -a 256 -c SHA256SUMS
bash setup.sh
bash run.sh
PYTHONPATH=pinned .venv/bin/python pairs.py --model base
PYTHONPATH=pinned .venv/bin/python pairs.py --model v2
.venv/bin/python analyze.py > reproduced.json
```

To recompute the reported summaries offline, use Python with NumPy and run `python analyze.py` in a fresh extraction. The shared JSON retains raw measurements, source hashes, software and hardware provenance. Absolute workspace prefixes have been removed from the ZIP. To run the two relevant upstream test modules, install their separate test environment after the benchmarks.

```bash
bash reference_tests.sh
```

All [33 tests passed](tests.log) including PyTorch reference comparisons, the eight Metal cases and benchmark tests. Two warnings concern a deprecated PyTorch weight normalization API in the reference implementation. The test script pins [NVIDIA's reference source](https://huggingface.co/nvidia/bigvgan_v2_24khz_100band_256x/tree/c329ede9e9bbc100ddf5c91e2330a61921262370) in its own test directory. [Ruff passed](lint-local.log) on the changed files from the project root.

## Scope

The measurements are from one 64 GB M4 Max, macOS 26.7.1, Python 3.12.9 and MLX 0.32.5. The host had other CPU activity. An isolated machine, additional chips, novel texts and human listening remain untested. These timings do not establish production use or independent validation.

The original Drifting-TTS source is by Kadir Nar under the [MIT license](LICENSE). [NVIDIA BigVGAN](https://github.com/NVIDIA/BigVGAN) has a CUDA fused implementation. The kernel tested here adapts a shared-memory design to Drifting-TTS's existing MLX path. Codex developed and ran the patch and experiments at the user's request. No claim of priority or personal invention is made.
