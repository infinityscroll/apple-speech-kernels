"""Inference-only Metal implementation of the stock 2x, 12-tap activation."""
import mlx.core as mx
import mlx.nn as nn
from mlx_bigvgan import Activation1d, Snake, SnakeBeta

# A threadgroup owns 16 time steps x 16 channels. The downsampler needs
# 42 activated positions (32 + five on either side). Clamp the upsampled
# index independently before calculating the six contributing source taps.
source=r"""
const int c0 = int(threadgroup_position_in_grid.x)*16;
const int t0 = int(threadgroup_position_in_grid.y)*16;
const int b = int(threadgroup_position_in_grid.z);
const int lc = int(thread_position_in_threadgroup.x);
const int lt = int(thread_position_in_threadgroup.y);
const int c = c0+lc;
const int T = int(x_shape[1]);
const int C = int(x_shape[2]);
threadgroup float scratch[42*16];
if(c<C){
    float a = alpha[c], z = inv[c];
    for(int i=lt;i<42;i+=16){
        int u = metal::clamp(t0*2+i-5,0,2*T-1);
        float acc=0;
        // After the left pad and crop, a kernel tap k contributes iff
        // k=u+5-2*j, for a source sample j extended by edge replication.
        for(int k=(u+5)&1;k<12;k+=2){
            int j=metal::clamp((u+5-k)/2,0,T-1);
            acc=metal::fma(x[(b*T+j)*C+c],up[k],acc);
        }
        float v=2.0f*acc;
        float s=metal::precise::sin(a*v);
        scratch[i*16+lc]=v+z*(s*s);
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if(c<C && t0+lt<T){
    float acc=0;
    for(int k=0;k<12;k++){
        acc=metal::fma(scratch[(lt*2+k)*16+lc],down[k],acc);
    }
    out[(b*T+t0+lt)*C+c]=acc;
}
"""

_kernel=mx.fast.metal_kernel(name="activation2x12",input_names=["x","up","down","alpha","inv"],
                              output_names=["out"],source=source)
class FusedActivation(nn.Module):
    def __init__(self, unit):
        super().__init__()
        u,d,act=unit.upsample,unit.downsample.lowpass,unit.act
        if not (type(unit) is Activation1d and type(act) in (Snake,SnakeBeta)
                and unit.up_ratio==unit.down_ratio==u.ratio==u.stride==d.stride==2
                and u.kernel_size==d.kernel_size==12 and d.padding and d.padding_mode=='edge'
                and (u.pad,u.pad_left,u.pad_right,d.pad_left,d.pad_right)==(5,15,15,5,6)):
            raise ValueError("Expected the stock 2x, 12-tap Snake or SnakeBeta activation")
        self.up,self.down=u.filter,d.filter
        alpha=act.alpha
        beta=act.beta if type(act) is SnakeBeta else alpha
        if act.alpha_logscale:alpha,beta=mx.exp(alpha),mx.exp(beta)
        self.alpha=alpha
        self.inv=1.0/(beta+act.no_div_by_zero)
        if not all(x.dtype==mx.float32 for x in (alpha,beta,self.up,self.down)):
            raise ValueError("Only float32 activation parameters are supported")
        if self.up.size!=12 or self.down.size!=12 or alpha.shape!=beta.shape or alpha.shape!=(act.channels,):
            raise ValueError("Weight shapes do not match")
        mx.eval(self.alpha,self.inv,self.up,self.down)
        self.eval()

    def __call__(self,x):
        if x.ndim!=3 or x.dtype!=mx.float32 or x.shape[2]!=self.alpha.size or x.size>=2**31 or x.shape[1]>=2**30-32 or min(x.shape)<=0:
            raise ValueError("Expected nonempty float32 [batch, time, channels] with matching channels")
        b,t,c=x.shape
        if mx.default_device()!=mx.gpu:raise ValueError("Select the Metal GPU first")
        return _kernel(inputs=[x,self.up,self.down,self.alpha,self.inv],
                       grid=((c+15)//16*16,(t+15)//16*16,b),threadgroup=(16,16,1),
                       output_shapes=[x.shape],output_dtypes=[mx.float32])[0]

def install(model):
    """Install after loading. Activations and parameters are frozen snapshots."""
    if model.training:raise ValueError("Call eval before installing")
    pending=[]
    for block in model.resblocks:
        for seq in block.layers:
            for j,unit in enumerate(seq.layers):
                if type(unit) is Activation1d:pending.append((seq.layers,j,FusedActivation(unit)))
    last=FusedActivation(model.activation_post)
    for seq,j,op in pending:seq[j]=op
    model.activation_post=last
    return 1+len(pending)
