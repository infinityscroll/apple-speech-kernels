"""Interleaved full-vocoder measurement. Never writes the sample or generated audio."""
import os, argparse, time, json, hashlib, random
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_bigvgan import BigVGAN, log_mel_spectrogram, load_audio, Activation1d
from mlx_bigvgan.precision import PreciseConv1d,PhaseConvTranspose1d
from fused import FusedActivation,install
from collections import Counter

def inventory(model):
    mods=[v for k,v in model.named_modules()]
    return {k.__name__:sum(type(x) is k for x in mods) for k in
             (Activation1d,FusedActivation,nn.Conv1d,PreciseConv1d,nn.ConvTranspose1d,PhaseConvTranspose1d)}
def load_models():
    models={}
    for name,precise,use in [('original',False,False),('submitted',True,False),('fused',False,True),('both',True,True)]:
        m=BigVGAN.from_pretrained('checkpoint',local_files_only=True,use_precise_ops=precise)
        if use: assert install(m)==109
        mx.eval(m.parameters());models[name]=m
        print(name,inventory(m),flush=True)
    return models

def mel():
    path=Path('work/test/Female_24khz.wav')
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='0caae6617cbb77809c017dd0c22fa3c3fec0279b07352f4ab5fadb6f42a72f14'
    audio=load_audio(str(path),24000)
    features=log_mel_spectrogram(audio,n_fft=1024,n_mels=100,sample_rate=24000,
          hop_length=256,fmin=0,fmax=None,padding=384,mel_norm='slaney',mel_scale='slaney',power=1.0)[None,:,:]
    mx.eval(features)
    return features
def difference(a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    e=np.abs(a-b)
    return dict(mae=float(e.mean()),max_abs=float(e.max()),rms=float(np.sqrt((e**2).mean())),
                signal_to_delta_db=round(float(20*np.log10(np.linalg.norm(a)/np.linalg.norm(e))),3) if e.max() else None,
                same_bytes=a.tobytes()==b.tobytes())
def run(m,x):
    start=time.perf_counter_ns()
    z=m(x)
    mx.eval(z)
    return (time.perf_counter_ns()-start)/1e6,z
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repeat',type=int,default=12)
    p.add_argument('--sizes',default='16,64,256,all')
    p.add_argument('--out',default='timings.json')
    a=p.parse_args()
    models=load_models()
    audio=mel();print('mel',audio.shape,flush=True)
    data=dict(mlx=mx.__version__,device=mx.device_info()['device_name'],tf32=os.getenv('MLX_ENABLE_TF32'),
              counts={k:inventory(v) for k,v in models.items()},fixture_frames=audio.shape[1],tests=[])
    seed=random.Random(777)
    for size in a.sizes.split(','):
        n=audio.shape[1] if size=='all' else int(size)
        if n>audio.shape[1]:continue
        x=mx.contiguous(audio[:,0:n,:]);mx.eval(x)
        check={}
        for k,m in models.items():
            for _ in range(3):elapsed,z=run(m,x)
            assert z.shape==(1,n*256,1)
            check[k]=np.array(z)
        diff={f'{k}/{b}':difference(check[b],check[k]) for k,b in
              [('fused','original'),('both','submitted'),('submitted','original')]}
        order=list(models)
        times={k:[] for k in order}
        for i in range(a.repeat):
            if not i%len(order):seed.shuffle(order)
            for k in order:
                ms,z=run(models[k],x);times[k].append(ms)
            order=order[1:]+order[:1]
        med={k:float(np.median(v)) for k,v in times.items()}
        ratio={f'{k}/{b}':med[k]/med[b] for k,b in [('original','fused'),('submitted','both'),('original','submitted')]}
        print(n,med,ratio,diff,flush=True)
        data['tests'].append(dict(frames=n,median_ms=med,ratio=ratio,error=diff,samples_ms=times))
        Path(a.out).write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':main()
