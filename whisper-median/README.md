# Whisper word alignment on Arm64

[Rolling patch](word-median-rolling.patch) · [Simpler patch](word-median-network.patch) · [Results](summary.json)

Apply one patch to CTranslate2. Both specialize the CPU float32 width-seven sliding median used by [Whisper alignment](https://github.com/OpenNMT/CTranslate2/blob/b3c82e9855f491bbe26ed04cbca8facf4609dfc3/src/models/whisper.cc#L388-L406). The simpler network is the practical first choice here. The rolling version has the faster isolated filter, with no demonstrated downstream advantage over the simpler patch.

## Timings on an Apple M4 Max

Each entry sums per-speaker median times in milliseconds over all 40 speakers. The filter uses one thread, the public CPU APIs two. Each column uses the same inputs within a row. Timings exclude model loading.

| Stage | Unmodified | Seven-input network | Paired six-input | Rolling |
|---|---:|---:|---:|---:|
| Filter on 12,341,744 actual attention values | — | 10.810 | 9.911 | 9.009 |
| Whisper.align on encoded speech | 930.0 | 503.3 | 502.3 | 503.2 |
| Whisper.align repeated | 919.8 | 496.6 | 495.8 | 504.0 |
| Faster-Whisper audio to complete word timestamps | 10,133 | 9,667 | — | 9,780 |

Rolling saved 16.66% versus the seven-input filter and 9.10% versus the paired control. The separate rolling run with two redundant min/max instructions restored took 9.270 ms. The resulting 2.81% improvement is the measured contribution of the [AlphaDev-style swap simplification](https://deepmind.google/blog/alphadev-discovers-faster-sorting-algorithms/). DeepMind did not design the rolling filter. The comparison networks are [Dobbelaere N6L10D4 and N7L13D6](https://bertdobbelaere.github.io/median_networks.html#N7L13D6). Neither min/max simplification nor overlapping-window reuse is claimed as a new mathematical result.

Rolling reduced full application time by 3.48% versus stock (paired 95% bootstrap interval 2.57–4.43%). The simpler filter beat stock by 4.60% and beat rolling by about 1.15%. All 1,569 words, their timing and probabilities, segment text, tokens and segment bounds agreed exactly. Each alignment pass had 30,560 path pairs with matching token probabilities. Persistent workers, CPU scheduling and thermal effects can overwhelm small differences. The unoptimized rolling ablation varied markedly between the two alignment runs. The isolated filter is the appropriate place to measure the two-instruction difference.

## Algorithm and tests

Two neighboring windows share six values. Group these into three sorted pairs. Sort the lower members and upper members separately. Each lower order statistic is at most its corresponding upper statistic. The smallest lower and largest upper are global extremes. The remaining four have a lower middle member bounded above by the upper middle member. The two center ranks are the maximum of the lower middle and the smaller of the two remaining extremes, and the minimum of the upper middle and the larger of those extremes. Clamp each unshared endpoint to these two ranks. The paired baseline orders the two central outputs from the six-input network before clamping. Rolling carries four sorted adjacent pairs between SIMD blocks and skips the dominated operand of each three-way extremum.

Short rows, in-place buffers, negative zero, infinities and NaNs follow the original implementation. This retains upstream handling, with no new guarantee for NaNs. Ordinary ties preserve their value. Only the Arm64 path changes. The standalone address and undefined behavior sanitizer test checked 8,918,741 outputs including all 65,536 bit patterns in a rolling step, lengths through 4,097, and exceptional-row fallback. The captured filter inputs all matched a reflected nth_element reference bit for bit. Both final patches passed nine median-filter tests including the new CPU regression. Each was rerun through alignment and downstream recognition to check output hashes after code cleanup.

## Reproduction

Recompute tables using Python with NumPy in the archive root.

```sh
python3 -B report.py
python3 -B verify.py
```

For upstream tests use [CTranslate2 b3c82e9](https://github.com/OpenNMT/CTranslate2/tree/b3c82e9855f491bbe26ed04cbca8facf4609dfc3) on macOS Arm64.

```sh
git apply /path/to/word-median-rolling.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWITH_ACCELERATE=ON -DWITH_MPS=ON -DOPENMP_RUNTIME=NONE -DWITH_MKL=OFF -DBUILD_TESTS=ON -DBUILD_CLI=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build --target ctranslate2_test -j 3
build/tests/ctranslate2_test tests/data '--gtest_filter=*MedianFilter*'
```

For the full benchmark, use a **clean unpatched build** with those settings and its matching Python binding, including libctranslate2.4.dylib alongside the extension. Set CT2_SOURCE, CT2_BUILD, MODEL and LIBRI to absolute paths to the source, build tree, converted tiny.en directory and test-clean.tar.gz. Use Python 3.13.7 with the [pinned Faster-Whisper](https://github.com/SYSTRAN/faster-whisper/tree/6cb639e70786aea42b9233006ae60eaf07190bdb) and dependencies, NumPy 2.5.5, SoundFile and clang-format 23.1.5. Run sh replay.sh in a fresh extraction. The fast relinker reuses Ninja objects and writes only local copies. Optional fetch.py and convert.py supply pinned public assets. Model conversion used torch 2.9.1, transformers 4.57.3 and the pinned converter. No audio, weights or binaries are bundled.

Inputs were two complete [LibriSpeech test-clean](https://www.openslr.org/12/) recordings per speaker concatenated into one float32 array, 576.41 seconds total. V. Panayotov, G. Chen, D. Povey and S. Khudanpur, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Alignment used the reference text and pre-encoded features. Application runs included features, inference and full iterator consumption with word timestamps, greedy English decoding and no VAD. Model processes rotated in order across speakers, five trials per alignment run and three for recognition. The filter used 12 trials of ten calls. Bootstrap intervals use 10,000 paired speaker draws. The first filter run overlapped other local activity. The separate second run is reported above.

On December 14 the [latest CPU file](https://github.com/OpenNMT/CTranslate2/blob/4d58c87154da947aa44a6fb889e3c0a368875d71/src/ops/median_filter_cpu.cc) had the same Git blob as the tested baseline. I found related [GPU work](https://github.com/OpenNMT/CTranslate2/pull/1917) and [short-axis fixes](https://github.com/OpenNMT/CTranslate2/pull/2065). No matching open CPU specialization appeared in the targeted GitHub search. These are AI-developed local prototypes with no external review or deployment.
