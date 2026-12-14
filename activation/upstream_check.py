"""Run the drop-in on an unmodified upstream checkout, with and without mx.compile."""
from pathlib import Path
import time, hashlib, json, os, sys
import numpy as np
import mlx.core as mx
import mlx_bigvgan
from mlx_bigvgan import BigVGAN,load_audio,log_mel_spectrogram
from fused import install
import subprocess
assert Path(mlx_bigvgan.__file__).resolve().is_relative_to(Path("upstream").resolve())
sha=subprocess.check_output(['git','-C','upstream','rev-parse','HEAD'],text=True).strip()
assert sha=='62a89425f07b1cc109cd7752ef50ba3c2cece06f'
def sec(fn,x):
    t=time.perf_counter_ns()
    y=fn(x)
    mx.eval(y)
    return (time.perf_counter_ns()-t)/1e6,y

audio=load_audio("upstream/test/Female_24khz.wav",24000)
x=log_mel_spectrogram(audio,n_fft=1024,n_mels=100,sample_rate=24000,
          hop_length=256,fmin=0,fmax=None,padding=384,mel_norm="slaney",mel_scale="slaney",power=1.0)[None,:,:]
mx.eval(x)
model=BigVGAN.from_pretrained('checkpoint',local_files_only=True)
model.eval()
fast=BigVGAN.from_pretrained('checkpoint',local_files_only=True)
fast.eval()
assert install(fast)==109
mx.eval(fast.parameters(),model.parameters())
functions={'default':model, 'new':fast,
           'compiled_default':mx.compile(lambda t:model(t)),
           'compiled_new':mx.compile(lambda t:fast(t))}
info={'version':mx.__version__,'chip':mx.device_info()['device_name'],'sha':sha,'results':[]}
for a,b in [(371,435),(128,256)]:
    z=mx.contiguous(x[:,a:b,:]);mx.eval(z)
    outputs={};cold={};timings={k:[] for k in functions}
    for key,fn in functions.items():
        cold[key],y=sec(fn,z)
        outputs[key]=np.asarray(y,dtype=np.float64)
        sec(fn,z)
    order=list(functions)
    for i in range(8):
        for k in order:
            ms,y=sec(functions[k],z)
            timings[k].append(ms)
        order=order[1:]+order[:1]
    med={k:float(np.median(v)) for k,v in timings.items()}
    err={k:float(np.max(np.abs(y-outputs['default']))) for k,y in outputs.items()}
    assert all(np.isfinite(e) and e<1e-3 for e in err.values())
    print(a,b,med,err,flush=True)
    info['results'].append({'interval':[a,b],'first_ms':cold,'median_ms':med,
       'max_abs_diff_from_eager_default':err,'samples_ms':timings})
    Path('upstream-check.json').write_text(json.dumps(info,indent=2)+'\n')
