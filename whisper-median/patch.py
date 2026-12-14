"""Generate drop-in patch for the exact pinned source."""
from pathlib import Path
import difflib,sys
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path('../ct2/source')
name='src/ops/median_filter_cpu.cc'
orig=(src/name).read_text()
kernel=Path('kernels.h').read_text().replace('#pragma once\n','')
def source(i):
    k=kernel
    if i==6:
        k=k[:k.index('// Interior six')]+k[k.index('template<bool shortcut>\ninline int64_t'):]
        k=k.replace('template<bool shortcut>\n','').replace('shortcut?hi(c,e):hi(a,hi(c,e))','hi(c,e)').replace('shortcut?lo(b,f):lo(d,lo(b,f))','lo(b,f)')
        k=k[:k.index('  int64_t j=4;\n  if constexpr')]+ '  int64_t j=rolling(in,out,n);\n'+k[k.index('  for(;j+8<=n;'):]
        k=k.replace('template<int impl> inline bool','inline bool')
    k='#if defined(__aarch64__)\n'+k+'#endif\n'
    r=orig.replace('namespace ctranslate2 {',k+'\nnamespace ctranslate2 {')
    row='row' if i==6 else f'row<{i}>'
    where='          for (dim_t j = 0; j < depth; ++j) {'
    insert=f'''#if defined(__aarch64__)
          if (_width == 7 && src != dst && m7::{row}(in, out, depth))
            continue;
#endif
'''
    return r.replace(where,insert+where)
def patch(i):
    return ''.join(difflib.unified_diff(orig.splitlines(True),source(i).splitlines(True),fromfile='a/'+name,tofile='b/'+name))
Path('word-median.patch').write_text(patch(6))
for tag,i in [('rolling',6),('network',0),('paired',1),('noswap',7)]:
    Path(tag+'.cc').write_text(source(i))
