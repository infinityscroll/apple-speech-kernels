# A Metal activation for MLX BigVGAN

This experimental add-on targets speech synthesis on Apple silicon. One call replaces the stock 2× interpolation, Snake or SnakeBeta and 2× decimation with one Metal dispatch per activation. It can run on the unmodified mlx-bigvgan 0.1.1 package. This is an inference-only option for the 12-tap float32 path. It needs macOS on Apple silicon, Python 3.11 or newer, MLX 0.32.2 and Metal. The tests used Python 3.12.9.

## Try on your model

Use a fresh environment to keep the pinned versions separate.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install dist/bigvgan_metal_activation-0.1.0-py3-none-any.whl
```

After loading the checkpoint and before compiling a forward pass, run the following in the same environment.

```python
from mlx_bigvgan import BigVGAN
from bigvgan_metal import install

model = BigVGAN.from_pretrained("checkpoint", local_files_only=True)
model.eval()
count = install(model)
print(count)
```

The example assumes a local model folder. The reproduction procedure below downloads the tested checkpoint. Call the model normally with float32 features in batch, time, channel order. Keep an unmodified copy for comparisons. The installation replaces activation modules in memory and snapshots their coefficients. Reload the original model to undo. Use this on an evaluation copy only. Training, gradients, saving the converted model, new weights after conversion and mixed precision are unsupported.

## Result on the full speech sample

The [repository audio fixture](https://github.com/yrom/mlx-bigvgan/blob/62a89425f07b1cc109cd7752ef50ba3c2cece06f/test/Female_24khz.wav) produced 571 mel frames with the upstream test preprocessing. The full vocoder produced 146,176 samples at 24 kHz. On one Apple M4 Max, the unmodified path took 2,031 ms and the add-on took 389 ms. That is **5.22× faster** in this specific measurement. All 12 measured runs of the add-on took less time than any unmodified run at that length. The maximum absolute waveform difference from the stock float32 path was 0.00000281 and the mean was 0.0000000664. Values differ at float32 precision. Listening quality was not measured.

| Mel frames | Original | New activation | Previously submitted option | Submitted option plus new activation |
|---:|---:|---:|---:|---:|
| 16 | 82.9 ms | 30.7 ms | 84.4 ms | 29.0 ms |
| 64 | 258.1 ms | 66.5 ms | 242.4 ms | 61.9 ms |
| 256 | 794.8 ms | 189.7 ms | 763.1 ms | 162.2 ms |
| 571 | 2,031.0 ms | 389.0 ms | 1,951.2 ms | 358.9 ms |

[Per-run data](timings.json). Each cell is the median of 12 synchronized, batch-one vocoder evaluations after three warm-ups. Four implementations were kept in memory together. Their execution order rotated and was reshuffled every four iterations. The first three lengths are prefixes of one recording. These are warm latencies on a shared machine. Loading, initial Metal compilation, audio decoding and feature generation are excluded. Absolute performance can vary with system load and hardware. There is no claim about overall TTS service latency or other GPUs.

The four-way test used the [submitted branch](https://github.com/infinityscroll/mlx-bigvgan/tree/20185368c8d50cc9b294e53fd814132bc8088cec) with the earlier operator option off and on. A [separate test](upstream-check.json) ran the unchanged upstream checkout on two other windows of the same speech sample. With mx.compile, median times went from 298.4 to 77.8 ms at 64 frames and 387.1 to 97.2 ms at 128 frames. A [clean wheel installation](wheel-isolated.json) used the public PyPI release plus the local wheel with 64 different frames. All six Python modules of the published mlx-bigvgan 0.1.1 wheel matched the pinned upstream checkout byte for byte.

## What changed

In [the earlier pull request](https://github.com/yrom/mlx-bigvgan/pull/1#discussion_r4451545612), the maintainer asked whether the opt-in precision operators include functional convolutions inside Activation1d. On this checkpoint they convert all six transposed-convolution upsamplers and 20 of 110 dense Conv1d modules. They leave 90 channel-aligned Conv1d modules and **all 109 Activation1d modules** in place. [review-scope.patch](review-scope.patch) answers that question in documentation and checks the boundary for both residual block variants. It changes no runtime path. The new Metal add-on is a separate experiment. It works without the earlier PR.

At upsampled index u, kernel tap k contributes from input index (u+5−k)/2 when integral. The five-sample replicated left pad and 15-sample crop produce this offset. Clamp u to the upsampled range first, then clamp each source index to the original range. The two clamps implement different edge extensions. A threadgroup covers 16 times by 16 channels. It computes the 42 interpolated positions required for those times, applies the periodic activation, and keeps the results in threadgroup memory for a 12-tap output filter. The full doubled-length intermediate never needs a device allocation.

[Independent reference test](validation.py) · [Results](validation.log). A float64 NumPy reference scatters taps into the padded signal and performs both filters explicitly. All 144 one-hot up/down tap combinations agreed exactly. The largest native MLX versus Metal difference over 315,040 output samples from 152 nonlinear tests was 4.77 × 10⁻⁷. The test covers both periodic activations, edges, partial tiles, multiple batches, different layouts and four small complete models. Extreme activation parameters are a separate stress test. At alpha 10,000 both implementations differed from float64 by about 0.00169. The tested range gives no universal error bound.

## Reproduce

Use Git, curl, FFmpeg on PATH and the environment above. Set the working directory to the extracted archive. [prepare.py](prepare.py) downloads two pinned public source checkouts, their test fixture and a [pinned 450 MB checkpoint](https://huggingface.co/wyrom/mlx-bigvgan_v2_24khz_100band_256x/tree/a813bd5846c608ebc3698d0caef3b3c02afebd5f). It checks source revisions, the waveform digest and the model digests. No audio or checkpoint is redistributed. Run comparisons in a fresh directory to keep the original measurements.

```sh
shasum -a 256 -c SHA256SUMS
.venv/bin/python prepare.py
.venv/bin/python -I wheel_check.py
PYTHONPATH=upstream/src .venv/bin/python -B validation.py
PYTHONPATH=upstream/src .venv/bin/python -B upstream_check.py
PYTHONPATH=work/src .venv/bin/python -B bench.py --repeat 12 --out rerun.json
git -C work apply --check ../review-scope.patch
git -C work apply ../review-scope.patch
PYTHONPATH=work/src .venv/bin/python -B -m unittest discover -s work/test -p 'precision*_test.py' -v
```

The wheel packages the same [source](fused.py) as the local tests. Rebuild with `uv build --wheel dropin`. The experiment uses the checkpoint and MLX BigVGAN implementation by their respective authors. The prior PR's [notice](https://github.com/infinityscroll/mlx-bigvgan/blob/20185368c8d50cc9b294e53fd814132bc8088cec/NOTICE-precision.md) credits Waveform Last Mile. [NVIDIA BigVGAN](https://github.com/NVIDIA/BigVGAN) already has a fused CUDA activation. The concept of fusing these operations has prior art. Codex developed this MLX Metal implementation and the tests at Jitendra Prajapati's request. Independent adoption, authorship of new code by a human and priority are unestablished.
