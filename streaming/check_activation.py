"""Probe the original and patched generators on CPU and Apple GPU."""
import json
import importlib.util
from pathlib import Path
import mlx.core as mx
import numpy as np
from drifting_tts.mlx import bigvgan as patched

spec = importlib.util.spec_from_file_location("before", "drift/drifting_tts/mlx/bigvgan.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
tiny = dict(num_mels=100, upsample_rates=[4,2], upsample_kernel_sizes=[8,4],
            upsample_initial_channel=16, resblock="1", resblock_kernel_sizes=[3,5],
            resblock_dilation_sizes=[[1,3],[1,5]], activation="snakebeta",
            snake_logscale=True, use_tanh_at_final=False, use_bias_at_final=False)
def trace(g,dev):
    calls = []
    actual = g.fused_activation
    def wrapped(x,*args):
        calls.append(x.shape)
        return actual(x,*args)
    g.fused_activation = wrapped
    try:
        with mx.stream(dev):
            mx.random.seed(43)
            mel = mx.random.normal((1,100,9),key=mx.random.key(5))
            model = g.BigVGAN(tiny).prepare_for_inference()
            plain = np.array(model(mel))
            out = np.array(model.use_fused_activations()(mel))
            diff = float(np.max(np.abs(out-plain)))
            assert diff <= float(1e-4*np.abs(plain).max())
            return {'fused_calls_in_generator':len(calls),'max_abs_vs_polyphase':diff}
    finally:
        g.fused_activation = actual

def run():
    checks = {}
    for g in (original,patched):
        checks[g.__name__] = {'cpu':trace(g,mx.cpu),'gpu':trace(g,mx.gpu)}
    rng = np.random.default_rng(245)
    peaks = []
    failures = []
    for c in (1,5,15,16,17,24,32,48,96,768):
        for t in (1,2,3,7,15,16,17,31,32,33,62,300):
            a = patched.Activation1d(c)
            a.act.update({k:mx.array(rng.normal(size=c)*.5,dtype=mx.float32) for k in ('alpha','beta')})
            x = mx.array(rng.normal(size=(2,t,c)).astype(np.float32)*2)
            for xx in (x, mx.contiguous(x.transpose(0,2,1)).transpose(0,2,1)):
                ref = np.array(a(xx))
                args = a.act.coefficients()
                try:
                    old = np.array(original.fused_activation(xx,*args))
                except RuntimeError as exc:
                    if 'const constant float' not in str(exc):
                        raise
                    failures.append([t,c])
                    old = None
                new = np.array(patched.fused_activation(xx,*args))
                np.testing.assert_allclose(new,ref,atol=1e-5,rtol=1e-6)
                if old is not None:
                    np.testing.assert_allclose(new,old,atol=1e-5,rtol=1e-6)
                peaks.append([float(np.max(np.abs(new-y))) for y in (ref,old) if y is not None])
    checks.update(original_compile_failures_tc=failures,cases=len(peaks),max_abs_vs_polyphase=max(p[0] for p in peaks),max_abs_vs_previous_metal=max(p[1] for p in peaks if len(p)>1))
    print(json.dumps(checks,indent=2))
if __name__=="__main__":
    run()

