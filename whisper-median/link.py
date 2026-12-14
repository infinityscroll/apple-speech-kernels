"""Fast local rebuild from a *completed* stock CMake Ninja build. No changes to the build tree."""
from pathlib import Path
import shutil,subprocess,shlex,os,sys
import ctranslate2
ct=Path(ctranslate2.__file__).parent
build=Path(os.environ.get('CT2_BUILD','../ct2/mps')).resolve()
cmds=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ctranslate2'],text=True).splitlines()
compile_cmd=shlex.split(next(s for s in cmds if ' -c ' in s and s.endswith('/median_filter_cpu.cc')))
flags=compile_cmd[:compile_cmd.index('-MD')]
link=shlex.split(next(s for s in cmds if ' -dynamiclib ' in s and 'median_filter_cpu.cc.o' in s).strip().removeprefix(': && ').removesuffix(' && :'))
for tag in sys.argv[1:]:
    path=Path(tag).resolve()/'ctranslate2'
    shutil.copytree(ct,path,dirs_exist_ok=True)
    obj=Path(tag+'.o').resolve()
    d=path/'libctranslate2.4.dylib'
    if tag!='stock':
        subprocess.run(flags+['-o',str(obj),'-c',str(Path(tag+'.cc').resolve())],cwd=build,check=True)
        cmd=[str(obj) if a.endswith('/median_filter_cpu.cc.o') else a for a in link]
        cmd[cmd.index('-o')+1]=str(d)
        subprocess.run(cmd,cwd=build,check=True)
    print(tag,d,flush=True)
