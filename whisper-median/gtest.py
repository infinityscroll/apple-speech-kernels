"""Link the stock test suite against the new operator and include its regression test."""
from pathlib import Path
import os,sys,subprocess,shlex
source=Path(os.environ.get('CT2_SOURCE','../ct2/source')).resolve()
build=Path(os.environ.get('CT2_BUILD','../ct2/mps')).resolve()
cmds=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ctranslate2_test'],text=True).splitlines()
compile_cmd=shlex.split(next(s for s in cmds if ' -c ' in s and s.endswith('/ops_test.cc')))
flags=compile_cmd[:compile_cmd.index('-MD')]+['-I'+str(source/'tests')]
link=shlex.split(next(s for s in cmds if ' -o tests/ctranslate2_test ' in s).strip().removeprefix(': && ').removesuffix(' && :'))
obj=Path('ops_test.o').resolve()
subprocess.run(flags+['-o',str(obj),'-c',str(Path('ops_test.cc').resolve())],cwd=build,check=True)
cmd=[str(obj) if a.endswith('/ops_test.cc.o') else a for a in link]
cmd[cmd.index('-o')+1]=str(Path('gtest').resolve())
cmd.insert(1,'-Wl,-rpath,'+str(Path('rolling-final/ctranslate2').resolve()))
subprocess.run(cmd,cwd=build,check=True)
subprocess.run(['./gtest','--gtest_filter=*MedianFilter*',str(source/'tests'/'data')],check=True)
