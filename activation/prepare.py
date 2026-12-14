"""Retrieve pinned public sources, sample and checkpoint. Writes new files only."""
import hashlib,subprocess
from pathlib import Path

def cmd(*args):
    return subprocess.check_output(args,text=True).strip()

for dirname,owner,sha in [
    ("upstream","yrom","62a89425f07b1cc109cd7752ef50ba3c2cece06f"),
    ("work","infinityscroll","20185368c8d50cc9b294e53fd814132bc8088cec")]:
    p=Path(dirname)
    if not p.exists():
        cmd('git','init','-q',dirname)
        cmd('git','-C',dirname,'fetch','--depth=1',f'https://github.com/{owner}/mlx-bigvgan.git',sha)
        cmd('git','-C',dirname,'checkout','-q','--detach',sha)
    if cmd('git','-C',dirname,'rev-parse','HEAD')!=sha:raise RuntimeError('Wrong revision '+dirname)
    if cmd('git','-C',dirname,'status','--porcelain','--','src'):raise RuntimeError('Source changed in '+dirname)
    wave=p/'test/Female_24khz.wav'
    if hashlib.sha256(wave.read_bytes()).hexdigest()!='0caae6617cbb77809c017dd0c22fa3c3fec0279b07352f4ab5fadb6f42a72f14':
        raise RuntimeError('Sample hash mismatch')
    print('Verified',dirname,sha,flush=True)

folder=Path("checkpoint")
folder.mkdir(exist_ok=True)
base="https://huggingface.co/wyrom/mlx-bigvgan_v2_24khz_100band_256x/resolve/a813bd5846c608ebc3698d0caef3b3c02afebd5f/"
for name,ref in [('config.json','30aabfcbf52da57e0254dc02ada4810929ef03a0'),
                 ('model.safetensors','92af59dade1655d765b9c40d8f190874388e5e8b12120b858672bee51012fb40')]:
    out=folder/name
    tmp=out if out.exists() else folder/(name+'.download')
    if tmp!=out:
        if tmp.exists():raise FileExistsError(tmp)
        cmd('curl','-fLsS','--retry','2','-o',str(tmp),base+name)
    if name.endswith('json'):
        digest=cmd('git','hash-object',str(tmp))
    else:
        with tmp.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    if digest!=ref:raise ValueError('Bad digest for '+name)
    if tmp!=out:tmp.rename(out)
    print('Verified',out,flush=True)
