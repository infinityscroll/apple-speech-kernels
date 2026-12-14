# Speech inference on Apple silicon

**Can a streaming synthesizer deliver audio earlier while producing the same samples?** On one M4 Max, reusing the overlap between neighboring activation windows helped Drifting-TTS do that in 54 of 60 paired runs. Every pair had identical audio hashes and chunk lengths. The first audio arrived later in the other six runs.

[Streaming patch](streaming/drifting-metal.patch) · [Paired data](streaming/results/) · [Method and setup](streaming/README.md) · [Try the code on the fork](https://github.com/infinityscroll/drifting-tts/tree/bigvgan-metal-tiles)

## Why the kernel changes

In the existing opt-in BigVGAN Metal path, sixteen neighboring output frames need 192 evaluations of the filtered periodic activation per channel. Only 42 input positions are distinct. The patch puts these 42 values into threadgroup memory and preserves the order of accumulation. It also fixes compilation for six small inputs and runs the generator comparison on the GPU.

| Drifting-TTS vocoder | Pairs | First audio earlier | Median time saved to first audio | Entire output earlier |
|---|---:|---:|---:|---:|
| BigVGAN-v2 | 30 | 29 | 27.0% | 30 |
| BigVGAN-base | 30 | 25 | 20.7% | 29 |

Warm streaming, three Turkish prompts with ten seeds each. These are host audio arrival times on a single machine. The comparator is the project's existing fused kernel. Vocos was faster in separate runs with a different decoder. No hardware playback or listening test was performed.

## Two related experiments

* **[MLX BigVGAN activation](activation/README.md)** can be installed on a copy of mlx-bigvgan 0.1.1. One 571-frame recording took 389 ms versus 2,031 ms with the original vocoder. Waveform differences reached 2.81 × 10⁻⁶. This is a separate model comparison with a different baseline.
* **[Whisper timestamps](whisper-median/README.md)** compares three median filters. The simplest seven-input network cut total recognition time with word timestamps by 4.60% over 40 speakers. The rolling variant won on the isolated filter. The measured word outputs agreed. Both patches are available to test on Arm64.

## Verify the measurements

Python and NumPy suffice to recalculate the streaming summary and check the timestamp output hashes on any platform. The subdirectories document the hardware, pinned revisions and additional dependencies for new measurements.

~~~sh
(cd streaming && python3 -B analyze.py > ../rerun.json && cmp summary.json ../rerun.json)
(cd whisper-median && python3 -B verify.py)
~~~

To report a replication or a failure, [open an issue](https://github.com/infinityscroll/apple-speech-kernels/issues/new) with chip, OS, MLX version, input shape, comparison path and timings or maximum error. No recordings or checkpoints are needed.

Jitendra Prajapati commissioned these experiments and their public release. Codex developed the patches, tests and measurements. This repository is independent of the upstream projects. Each directory credits the relevant prior work and carries its source notices. The experiments include public test metadata and derived statistics, with no weights or audio.
