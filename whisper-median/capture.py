"""Instrument a separate stock build to save median inputs for controlled kernel timing."""
from pathlib import Path
import os,sys,subprocess
root=Path(os.environ.get('CT2_SOURCE','../ct2/source'))
src=(root/'src/ops/median_filter_cpu.cc').read_text()
src='#include <cstdio>\n'+src
where='      cpu::parallel_for(0, batch_size, 1,'
payload='''      {
        FILE* handle=std::fopen("tensors.bin","ab");
        const int64_t shape[2]={batch_size,depth};
        std::fwrite(shape,sizeof(int64_t),2,handle);
        std::fwrite(src,sizeof(float),batch_size*depth,handle);
        std::fclose(handle);
      }
'''
assert src.count(where)==1
Path('capture.cc').write_text(src.replace(where,payload+where))
subprocess.run([sys.executable,'-B','link.py','capture'],check=True)
env=dict(os.environ,PYTHONPATH=str(Path('capture').resolve())+os.pathsep+os.environ.get('PYTHONPATH',''))
assert not Path('tensors.bin').exists()
subprocess.run([sys.executable,'-B','trial.py','capture'],env=env,input=''.join(f'{i}\n' for i in range(40)),text=True,check=True)
