from pathlib import Path
import json
def signatures(file):
    data=[json.loads(x) for x in Path(file+'.jsonl').read_text().splitlines()]
    assert len(data)>=40
    sig=[set() for _ in range(40)]
    for d in data:
        for item in d['out'].values():sig[d['i']].add(item['sig'])
    assert all(len(s)==1 for s in sig)
    return sig
assert signatures('trials')==signatures('trials-repeat')==signatures('final')
assert signatures('app')==signatures('finalapp')
print('All alignment and application result hashes agree through both final builds.')
