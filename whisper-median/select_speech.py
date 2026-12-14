"""Select whole recordings on the original public archive by SHA-ranked name."""
from pathlib import Path
import io,hashlib,json,sys,tarfile
from collections import defaultdict
import soundfile as sf
import numpy as np

def digest(file):
    with Path(file).open('rb') as src: return hashlib.file_digest(src,'sha256').hexdigest()


def selection(src):
    if digest(src)!='39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23':
        raise ValueError('Unexpected LibriSpeech test-clean source')
    refs={}
    groups=defaultdict(list)
    with tarfile.open(src,mode='r|gz') as tar:
        for m in tar:
            if m.name.endswith('.trans.txt'):
                for line in tar.extractfile(m).read().decode().splitlines():
                    key,text=line.split(' ',1)
                    assert key not in refs
                    refs[key]=text
            if not m.name.endswith('.flac'):continue
            key=Path(m.name).stem
            speaker=key.split('-')[0]
            h=hashlib.sha256(key.encode()).hexdigest()
            raw=tar.extractfile(m).read()
            info=sf.info(io.BytesIO(raw))
            assert info.samplerate==16000 and info.channels==1
            if info.frames>=32000:
                groups[speaker].append((h,key,info.frames,hashlib.sha256(raw).hexdigest(),raw))
    assert len(groups)==40 and len(refs)==2620
    prior=set(Path('exclude.txt').read_text().splitlines())
    assert prior=={q[1] for g in groups.values() for q in sorted(g)[:13]}
    out=[]
    dest=Path('audio')
    dest.mkdir(exist_ok=True)
    for speaker,g in sorted(groups.items()):
        records=[q for q in sorted(g) if q[1] not in prior and q[2] <=15*16000]
        assert len(records)>=3
        for rank,(h,key,n,sha,raw) in enumerate(records[:3],1):
            (dest/(key+'.flac')).write_bytes(raw)
            out.append(dict(speaker=speaker,id=key,n=n,sha256=sha,ref=refs[key],rank=rank))
    assert len(set(q['id'] for q in out))==120
    return out

if __name__=='__main__':
    source=Path(sys.argv[1] if len(sys.argv)>1 else '../speech-bits-dec14/test-clean.tar.gz')
    rows=selection(source)
    Path('manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(len(rows),sum(q['n'] for q in rows)/16000,sum(len(q['ref'].split()) for q in rows))
