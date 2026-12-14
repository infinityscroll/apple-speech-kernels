"""Interleave five library builds in a predetermined, balanced order."""
from pathlib import Path
import os,json,hashlib,sys,time,subprocess
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(tag):
    import ctranslate2 as ct
    native=Path(ct.__file__).resolve().parent
    assert native==Path(tag,'ctranslate2').resolve(),(tag,native)
    model_path=Path(os.environ.get('MODEL','../faster-downstream/.external/tiny.en')).resolve()
    model=ct.models.Whisper(str(model_path),device='cpu',compute_type='float32',intra_threads=2,inter_threads=1)
    cases=json.loads(Path('cases.json').read_text())
    xs=[]
    for a in cases:
        p=Path('features',a['speaker']+'.npy')
        assert sha(p)==a['sha']
        xs.append(np.load(p))
    inp=[(ct.StorageView.from_array(x),row['start'],[row['tokens']],row['frames']) for x,row in zip(xs,cases)]
    for args in inp[:3]:model.align(*args)
    print(json.dumps(dict(tag=tag,lib=sha(native/'libctranslate2.4.dylib'))),flush=True)
    for line in sys.stdin:
        i=int(line)
        start=time.perf_counter_ns()
        out=model.align(*inp[i])
        elapsed=time.perf_counter_ns()-start
        a=out[0]
        assert len(a.alignments)>0 and len(a.text_token_probs)==len(cases[i]['tokens'])
        sig=hashlib.sha256(json.dumps((a.alignments,a.text_token_probs)).encode()).hexdigest()
        print(json.dumps(dict(elapsed=elapsed,sig=sig,pairs=len(a.alignments))),flush=True)

def schedule(tags,rows,repeat):
    p={}
    try:
        for tag in tags:
            env=dict(os.environ,PYTHONPATH=str(Path(tag).resolve())+os.pathsep+os.environ.get('PYTHONPATH',''))
            proc=subprocess.Popen([sys.executable,'-B','trial.py',tag],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
            p[tag]=proc
            print(json.loads(proc.stdout.readline()),file=sys.stderr)
        start=time.time()
        for r in range(repeat):
            for i in range(rows):
                j=(i+r)%len(tags)
                order=tags[j:]+tags[:j]
                if r%2:order.reverse()
                output={}
                for tag in order:
                    proc=p[tag]
                    print(i,file=proc.stdin,flush=True)
                    output[tag]=json.loads(proc.stdout.readline())
                assert len({s['sig'] for s in output.values()})==1,(r,i,output)
                print(json.dumps(dict(i=i,r=r,out=output)),flush=True)
            print(r,round(time.time()-start,2),file=sys.stderr,flush=True)
    finally:
        for proc in p.values():proc.stdin.close()
        for proc in p.values():proc.wait()

if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1])
    else:schedule(['stock','network','paired','noswap','rolling'],40,5)
