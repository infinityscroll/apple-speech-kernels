from pathlib import Path
import numpy as np,json
def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]
def summary(a):
    d={k:np.median(x,axis=0) for k,x in a.items()}
    rng=np.random.default_rng(83760)
    picks=rng.integers(0,40,size=(10000,40))
    answer=dict()
    for k,x in d.items():
        drop=(1-d['rolling'][picks].sum(1)/x[picks].sum(1))*100
        answer[k]=dict(ms=float(x.sum()*1e-6),passes=(a[k].sum(1)*1e-6).tolist(),
            rolling_pct_time_saved=float((1-d['rolling'].sum()/x.sum())*100),ci95=np.percentile(drop,[2.5,97.5]).tolist(),
            rolling_faster=int((d['rolling']<x).sum()))
    return answer
def stage(filename,r,what):
    data=read(filename)
    assert len(data)==40*r
    assert all(d['i']==i%40 and d['r']==i//40 for i,d in enumerate(data))
    assert all(len({d['out'][k]['sig'] for d in data[i::40] for k in d['out']})==1 for i in range(40))
    a={k:np.array([row['out'][k]['elapsed'] for row in data]).reshape(-1,40) for k in data[0]['out']}
    return dict(count=sum(t['out']['stock'][what] for t in data[:40]),timing=summary(a))
def kernel(filename):
    data=read(filename)
    assert len(data)==40*12*4
    a={k:np.zeros((12,40)) for k in ['rolling','network','noswap','paired']}
    for d in data:a[d['method']][d['r'],d['i']]=d['elapsed']
    assert all(np.all(t>0) for t in a.values())
    return dict(samples=sum(t['n'] for t in data[::48]),rows=sum(t['rows'] for t in data[::48]),
              declined=sum(t['declined'] for t in data[::48]),timing=summary(a))
x={'audio_seconds':sum(x['samples'] for x in json.loads(Path('cases.json').read_text()))/16000}
for f in ('trials','trials-repeat'): x[f]=stage(f+'.jsonl',5,'pairs')
x['application']=stage('app.jsonl',3,'words')
for f in ('kernel','kernel-first'):x[f]=kernel(f+'.jsonl')
for k in list(x)[1:]:
 print(k,{a:v for a,v in x[k].items() if a!='timing'})
 for tag,d in x[k]['timing'].items():
    print(tag,round(d['ms'],3),round(d['rolling_pct_time_saved'],2),np.round(d['ci95'],2),d['rolling_faster'])
Path('summary.json').write_text(json.dumps(x,indent=2)+'\n')
