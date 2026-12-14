"""Smoke-test two locally installed wheels, with short real speech on the GPU."""
from importlib.metadata import version
import hashlib, json, time
from pathlib import Path
import mlx.core as mx
from mlx_bigvgan import BigVGAN, load_audio, log_mel_spectrogram
from bigvgan_metal import install, FusedActivation
import numpy as np

assert version('mlx-bigvgan')=='0.1.1' and version('bigvgan-metal-activation')=='0.1.0'
assert mx.default_device()==mx.gpu
path=Path("upstream/test/Female_24khz.wav")
assert hashlib.sha256(path.read_bytes()).hexdigest()=="0caae6617cbb77809c017dd0c22fa3c3fec0279b07352f4ab5fadb6f42a72f14"
x=load_audio(str(path),24000)
x=log_mel_spectrogram(x,n_fft=1024,n_mels=100,sample_rate=24000,hop_length=256,
                      fmin=0,fmax=None,padding=384,mel_norm='slaney',mel_scale='slaney',power=1.0)
x=mx.contiguous(x[None,266:330,:])
m=BigVGAN.from_pretrained('checkpoint',local_files_only=True)
m.eval()
base=m(x)
mx.eval(base)
count=install(m)
assert count==109
out=m(x);mx.eval(out)
assert out.shape==base.shape==(1,16384,1)
err=mx.max(mx.abs(base-out)).item()
assert err<1e-4
print(json.dumps(dict(mlx=mx.__version__,model=version('mlx-bigvgan'),addon=version('bigvgan-metal-activation'),n=count,
                      frames=64,output_samples=out.size,max_abs_err=err),indent=2))
