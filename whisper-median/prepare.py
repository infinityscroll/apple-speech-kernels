"""Build a 40-speaker set. Pair the first two eligible test-clean files per speaker."""
import json,hashlib,os
from pathlib import Path
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer
from faster_whisper.audio import pad_or_trim
model_path=Path(os.environ.get('MODEL','../faster-downstream/.external/tiny.en')).resolve()
voice=Path(os.environ.get('DATA','../voice-outcome-dec14'))
model=WhisperModel(str(model_path),device='cpu',compute_type='float32',cpu_threads=2,local_files_only=True)
tokenizer=Tokenizer(model.hf_tokenizer,False)
root=Path('features')
root.mkdir(exist_ok=True)
rows=json.loads((voice/'manifest.json').read_text())
def audio(r):
    p=voice/'audio'/(r['id']+'.flac')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    x,sr=sf.read(p,dtype='float32')
    assert sr==16000 and len(x)==r['n']
    return x
data=[]
for i in range(0,len(rows),3):
    pair=rows[i:i+2]
    assert pair[0]['speaker']==pair[1]['speaker']
    text=' '+' '.join(r['ref'].lower() for r in pair)
    ids=tokenizer.encode(text)
    x=np.concatenate([audio(r) for r in pair])
    nf=len(x)//160
    assert 2<=nf<3000
    features=pad_or_trim(model.feature_extractor(x))
    hidden=np.asarray(model.encode(features))
    assert hidden.shape==(1,1500,384)
    p=root/(pair[0]['speaker']+'.npy')
    np.save(p,hidden)
    data.append(dict(speaker=pair[0]['speaker'],ids=[r['id'] for r in pair],samples=len(x),
                     tokens=ids,frames=nf,start=tokenizer.sot_sequence,sha=hashlib.sha256(p.read_bytes()).hexdigest()))
    if i%30==0:print(i,p,hidden.shape,flush=True)
Path('cases.json').write_text(json.dumps(data,indent=2)+'\n')
