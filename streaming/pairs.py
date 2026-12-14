"""Balanced within-process comparison. Run with PYTHONPATH=pinned from this kit."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import mlx.core as mx
import numpy as np
from scripts.bench_mlx_ttfa import TEXTS

from check_activation import original, patched
from drifting_tts.mlx import Synthesizer

tiled = patched.fused_activation
def generate(synth, text, seed, variant):
    synth.vocoder.use_fused_activations(variant != "polyphase")
    patched.fused_activation = original.fused_activation if variant == "upstream" else tiled
    mx.synchronize()
    samples = 0
    first = None
    deficit = 0.
    waves = []
    start = perf_counter()
    for audio, info in synth.stream(text, seed=seed):
        elapsed = perf_counter() - start
        if first is None and not info["is_silence"] and audio.size:
            first = elapsed
        if first is not None:
            deficit = max(deficit, elapsed - first - samples / synth.sample_rate)
        samples += len(audio)
        waves.append(audio)
    mx.synchronize()
    elapsed = perf_counter() - start
    wave = np.concatenate(waves)
    assert np.isfinite(wave).all() and samples > 0
    return wave, {"ttfa_ms": 1000 * first, "total_ms": 1000 * elapsed, "samples": samples,
                  "playback_deficit_ms": 1000 * deficit, "chunks": list(map(len, waves)),
                  "sha256": hashlib.sha256(wave.tobytes()).hexdigest()}

def compare(ref, wave):
    err = ref.astype(np.float64) - wave
    e2 = float(err @ err)
    return {"max_abs": float(np.max(np.abs(err))),
            "snr_db": 10 * np.log10((ref.astype(np.float64) @ ref) / e2) if e2 else None}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['base','v2'], required=True)
    parser.add_argument('--pairs', type=int, default=10)
    args = parser.parse_args()
    assert args.pairs > 0 and args.pairs % 2 == 0 and patched.fused_activation_available()
    mx.set_cache_limit(256 * 1024**2)
    vocoder = 'bigvgan-' + args.model + '-ft'
    synth = Synthesizer("weights", vocoder=vocoder, fused_activations=True)
    rng = random.Random(1213)
    data = {'vocoder':vocoder, 'mlx':mx.__version__, 'voice':synth.config['default_voice'], 'rows':{}}
    variants = ['upstream', 'tiled']
    out = Path('results', args.model+'-paired.json')
    out.parent.mkdir(exist_ok=True)
    for name, text in TEXTS.items():
        rows = []
        data['rows'][name] = {'text':text,'pairs':rows}
        baseline, stats = generate(synth, text, 0, "polyphase")
        data['rows'][name]['polyphase_seed_zero'] = stats
        for variant in variants:
            generate(synth, text, 0, variant)
        orders = [variants,variants[::-1]] * (args.pairs//2)
        rng.shuffle(orders)
        for seed, order in enumerate(orders):
            values = {}
            waves = {}
            for variant in order:
                waves[variant], values[variant] = generate(synth, text, seed, variant)
            a, b = (waves[v] for v in variants)
            assert values["upstream"]["chunks"] == values["tiled"]["chunks"]
            row = {'seed':seed,'order':order,**values,'difference':compare(a,b)}
            if not seed:
                row['vs_polyphase'] = compare(baseline,b)
            rows.append(row)
            out.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
            if not np.array_equal(a,b):
                np.testing.assert_allclose(a,b,rtol=1e-5,atol=1e-5)
        print(name, 'max abs vs upstream', max(r['difference']['max_abs'] for r in rows),flush=True)
        for key in ('ttfa_ms','total_ms'):
            a, b = (np.array([r[v][key] for r in rows]) for v in variants)
            print(key, 'medians', np.median(a), np.median(b), 'paired speedup',np.median(a/b),'wins', sum(a>b),flush=True)
if __name__ == '__main__':
    try:
        main()
    finally:
        patched.fused_activation = tiled

