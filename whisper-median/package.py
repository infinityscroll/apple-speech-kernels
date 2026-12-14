from pathlib import Path
import zipfile,tempfile,subprocess,sys
with zipfile.ZipFile('whisper-median-arm64.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in sorted(Path('.').iterdir()):
        if f.suffix in ('.py','.sh','.json','.jsonl','.h','.cpp','.md','.sha256') or f.name in ('LICENSE','regression.txt','exclude.txt','test.log','upstream.log','upstream-network.log','word-median-network.patch','word-median-rolling.patch'):
            z.write(f,'whisper-median/'+f.name)
with tempfile.TemporaryDirectory(dir='.') as td:
    with zipfile.ZipFile('whisper-median-arm64.zip') as z:
        assert z.testzip() is None
        z.extractall(td)
    p=Path(td)/'whisper-median'
    for name in ['report.py','verify.py']:
        subprocess.run([sys.executable,'-B',name],cwd=p,check=True,stdout=subprocess.DEVNULL)
    assert (p/'summary.json').read_bytes()==Path('summary.json').read_bytes()
print('Archive verified')
