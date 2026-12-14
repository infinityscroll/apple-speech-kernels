"""Generate two standalone patches from the two measured source variants."""
import difflib,subprocess,os
from pathlib import Path
root=Path(os.environ.get('CT2_SOURCE','../ct2/source'))
testpath='tests/ops_test.cc'
old=(root/testpath).read_text()
needle='TEST_P(OpDeviceFPTest, MedianFilterShortAxis)'
test=old.replace(needle,Path('regression.txt').read_text()+needle)
Path('ops_test.cc').write_text(test)
def diff(path,orig,target):
    return ''.join(difflib.unified_diff(orig.splitlines(True),target.splitlines(True),fromfile='a/'+path,tofile='b/'+path))
for tag in ('rolling','network'):
    s=Path('rolling.cc').read_text()
    src='src/ops/median_filter_cpu.cc'
    orig=(root/src).read_text()
    start=s.index('namespace m7')
    end=s.index('#endif',start)
    code=s[start:end].replace('// Reflect the first and final seven outputs only.', '// Use a local reflected halo for the first and last four outputs.')
    if tag=='network':
        code=code[:code.index('inline int64_t rolling')]+code[code.index('// Check exceptional'):]
        code=code.replace('int64_t j=rolling(in,out,n);','int64_t j=4;')
        code=code[:code.index('inline V clamp')]+code[code.index('// Independent'):]
    else:
        code=code.replace('inline int64_t rolling','''// For each adjacent pair of windows, split the six common samples
// into three ordered pairs. Recover the third and fourth smallest
// values and clamp each unshared endpoint to that interval.
// Carry the next four pairs between iterations. AArch64 loads two
// deinterleaved vectors (eight floats) starting at j+6.
inline int64_t rolling''').replace('    const V max_lo=hi(c,e);','''    // a <= c and b <= d, so the extremes need only two operations.
    const V max_lo=hi(c,e);''')
    code=code.replace('namespace m7 {','namespace {\nnamespace median7 {')+'}\n'
    style='{BasedOnStyle: LLVM, ColumnLimit: 100, NamespaceIndentation: All, PointerAlignment: Left}'
    code=subprocess.check_output(['clang-format','--style='+style],input=code,text=True)
    s=s[:start].replace('#include <arm_neon.h>\n#include <cmath>\n#include <algorithm>\n#include <cstdint>', '#  include <arm_neon.h>\n#  include <cmath>\n#  include <cstdint>')+code+s[end:]
    s=s.replace('m7::row','median7::row')
    Path(tag+'-final.cc').write_text(s)
    Path('word-median-'+tag+'.patch').write_text(diff(src,orig,s)+diff(testpath,old,test))
