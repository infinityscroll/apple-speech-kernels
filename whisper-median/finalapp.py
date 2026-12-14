"""Time the public Faster-Whisper API on real 16-kHz audio arrays with word timestamps."""
from pathlib import Path
import os,sys,subprocess,json,time,hashlib
import numpy as np
import soundfile as sf
from dataclasses import asdict
def process(tag):
    from faster_whisper import WhisperModel
    import ctranslate2 as ct
    assert Path(ct.__file__).resolve().parent==Path(tag,'ctranslate2').resolve()
    model=WhisperModel(str(Path(os.environ.get('MODEL','../faster-downstream/.external/tiny.en')).resolve()),
                       device='cpu',compute_type='float32',cpu_threads=2,local_files_only=True)
    root=Path(os.environ.get('DATA','../voice-outcome-dec14'))/'audio'
    meta=json.loads(Path('cases.json').read_text())
    inputs=[np.concatenate([sf.read(root/(name+'.flac'),dtype='float32')[0] for name in case['ids']]) for case in meta]
    def measure(i):
        start=time.perf_counter_ns()
        results=list(model.transcribe(inputs[i],language='en',temperature=0.,beam_size=1,
                  word_timestamps=True,vad_filter=False,condition_on_previous_text=False)[0])
        elapsed=time.perf_counter_ns()-start
        all_words=[(w.word,w.start,w.end,w.probability) for r in results for w in r.words]
        payload=json.dumps([(r.text,r.tokens,r.start,r.end) for r in results]+all_words)
        assert all_words
        return dict(elapsed=elapsed,sig=hashlib.sha256(payload.encode()).hexdigest(),words=len(all_words))
    print(json.dumps(measure(0)),flush=True)
    for line in sys.stdin:print(json.dumps(measure(int(line))),flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:process(sys.argv[1])
    else:
        workers={}
        try:
            for tag in ('stock','network-final','rolling-final'):
                env=dict(os.environ,PYTHONPATH=str(Path(tag).resolve())+os.pathsep+os.environ.get('PYTHONPATH',''))
                proc=subprocess.Popen([sys.executable,'-B','app.py',tag],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
                workers[tag]=proc
                print(tag,json.loads(proc.stdout.readline()),file=sys.stderr,flush=True)
            start=time.time()
            for r in range(1):
                for i in range(40):
                    tags=list(workers)
                    j=(i+r)%len(tags)
                    output={}
                    for tag in tags[j:]+tags[:j]:
                        proc=workers[tag]
                        print(i,file=proc.stdin,flush=True)
                        output[tag]=json.loads(proc.stdout.readline())
                    assert len(set(v['sig'] for v in output.values()))==1
                    print(json.dumps(dict(i=i,r=r,out=output)),flush=True)
                    if i%10==0:print(r,i,round(time.time()-start,2),file=sys.stderr,flush=True)
        finally:
            for p in workers.values():p.stdin.close()
            for p in workers.values():p.wait()
