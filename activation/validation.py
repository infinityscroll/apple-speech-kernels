"""Small inference tests for the 2x/12-tap Metal activation, without checkpoints."""
import hashlib
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mlx.core as mx
from mlx_bigvgan import Activation1d, BigVGAN, Snake, SnakeBeta
import fused

SEED = 1743
N = np.random.default_rng(SEED)
ATOL = 2e-5
RTOL = 2e-5


def ref(unit, value):
    """Independent float64 reference. Form the entire padded convolution by scattering."""
    x = np.asarray(value).astype(np.float64)
    batch, length, channels = x.shape
    h = np.asarray(unit.upsample.filter).astype(np.float64).reshape(12)
    g = np.asarray(unit.downsample.lowpass.filter).astype(np.float64).reshape(12)
    a = np.asarray(unit.act.alpha).astype(np.float64).reshape(channels)
    b = np.asarray(getattr(unit.act, 'beta', unit.act.alpha)).astype(np.float64).reshape(channels)
    if unit.act.alpha_logscale:
        a, b = np.exp(a), np.exp(b)

    # Padding replicates ordinary samples before interpolation. Each is at
    # an even offset with its own 12-tap impulse response. No parity gather.
    extended = np.pad(x, ((0,0),(5,5),(0,0)), mode='edge')
    full = np.zeros((batch, 2*(extended.shape[1]-1)+12, channels))
    for i in range(extended.shape[1]):
        full[:, 2*i:2*i+12] += extended[:, i:i+1] * h[None,:,None]
    up = 2 * full[:,15:-15]
    assert up.shape == (batch, 2*length, channels)
    activated = up + np.square(np.sin(up*a))/(b+unit.act.no_div_by_zero)
    # Replicate AFTER cropping, correlate in forward filter order and decimate.
    extended = np.pad(activated, ((0,0),(5,6),(0,0)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(extended, 12, axis=1)
    return np.sum(windows[:,::2]*g, axis=-1)


def evaluate(unit, value):
    unit.eval()
    native = unit(value)
    candidate = fused.FusedActivation(unit)(value)
    mx.eval(native, candidate)
    assert native.shape == candidate.shape == value.shape
    assert native.dtype == candidate.dtype == mx.float32
    return np.asarray(native), np.asarray(candidate), ref(unit, value)


def exact_taps():
    # With alpha=0 and beta=1, SnakeBeta is the identity. One-hot 1/2 and
    # 1 filters select a single source word exactly, or give the absent phase.
    # Unique integer samples identify every batch, time and channel.
    x = mx.array(np.arange(1,2*19*17+1,dtype=np.float32).reshape(2,19,17))
    unit = Activation1d(SnakeBeta(17))
    unit.act.alpha = mx.zeros((17,))
    eye = np.eye(12,dtype=np.float32)
    for i,j in product(range(12), repeat=2):
        unit.upsample.filter = mx.array(eye[i]*0.5)
        unit.downsample.lowpass.filter = mx.array(eye[j])
        native, candidate, reference = evaluate(unit, x)
        np.testing.assert_array_equal(native, reference)
        np.testing.assert_array_equal(candidate, reference)
    print("144/144 exact asymmetric one-hot tap pairs passed bit-value equality on 2x19x17.")


def make_input(b,t,c,mode):
    def random(shape):
        return mx.array(N.normal(size=shape).astype(np.float32))
    if mode == 'strided':
        return random((b,t*2,c*2))[:,1::2,::2]
    if mode == 'broadcast':
        return mx.broadcast_to(random((1,t,c)),(b,t,c))
    if mode == 'transposed':
        return random((b,c,t)).transpose(0,2,1)
    if mode == 'edges':
        x = np.zeros((b,t,c),dtype=np.float32)
        x[:,[0,-1],:] = N.uniform(-2,2,(b,2,c))
        return mx.array(x)
    if mode == 'reversed':
        return random((b,t,c))[:,::-1,:]
    return random((b,t,c))


def unit_for(c, cls, log, asymmetric):
    act = cls(c,alpha_logscale=log)
    for key in (['alpha','beta'] if cls is SnakeBeta else ['alpha']):
        values = N.uniform(0.25,3.0,size=c)
        setattr(act,key,mx.array((np.log(values) if log else values).astype(np.float32)))
    unit = Activation1d(act)
    if asymmetric:
        for op in (unit.upsample,unit.downsample.lowpass):
            # Independent nonsymmetric channel-shared FIR kernels.
            taps = N.uniform(-1,1,(12,))
            op.filter = mx.array((taps/np.linalg.norm(taps,1)*1.5).astype(np.float32))
    return unit


def nonlinear():
    cases = [
        (1,1,1,'normal'),(2,2,3,'edges'),(1,3,7,'normal'),(1,5,2,'strided'),
        (2,11,8,'broadcast'),(1,12,4,'reversed'),(2,15,15,'transposed'),
        (1,16,16,'normal'),(3,17,17,'edges'),(3,18,23,'strided'),
        (2,31,24,'normal'),(1,32,48,'transposed'), (1,33,96,'normal'),
        (1,63,192,'broadcast'),(1,17,384,'normal'),(1,7,768,'strided'),
        (1,65,33,'reversed'),(3,19,31,'normal'),(1,129,17,'edges')]
    names = ['native_numpy','metal_numpy','metal_native']
    maxabs, total, unequal, n = np.zeros(3), 0, 0, 0
    for (b,t,c,mode),cls,log,asym in product(cases,[Snake,SnakeBeta],[False,True],[False,True]):
        x = make_input(b,t,c,mode)
        a,f,r = evaluate(unit_for(c,cls,log,asym),x)
        assert all(np.isfinite(z).all() for z in (a,f,r))
        for i,(one,two) in enumerate([(a,r),(f,r),(f,a)]):
            maxabs[i] = max(maxabs[i], np.abs(one.astype(np.float64)-two).max())
            np.testing.assert_allclose(one,two,atol=ATOL,rtol=RTOL)
        total += f.size
        unequal += int(np.count_nonzero(a!=f))
        n += 1
    print(f'{n} nonlinear cases, {total} outputs, {unequal} unequal native/Metal float32 values.')
    print("max absolute errors",dict(zip(names,map(float,maxabs))))
    print(f"atol={ATOL}, rtol={RTOL}, alpha and beta in [0.25,3] before log representation")


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected ValueError")


def model_test():
    mx.random.seed(SEED)
    deltas = []
    for cls, block in product(['snake','snakebeta'],['1','2']):
        cfg=SimpleNamespace(activation=cls, resblock=block, snake_logscale=True,
                            num_mels=8, upsample_initial_channel=32, upsample_rates=[2],
                            upsample_kernel_sizes=[4], resblock_kernel_sizes=[3],
                            resblock_dilation_sizes=[[1,3]])
        model=BigVGAN(cfg)
        reject(lambda:fused.install(model))
        model.eval()
        x=make_input(1,13,8,'normal')
        before=model(x)
        mx.eval(before)
        assert fused.install(model)==(5 if block=='1' else 3)
        after=model(x)
        mx.eval(after)
        np.testing.assert_allclose(np.asarray(after),np.asarray(before),atol=ATOL,rtol=RTOL)
        deltas.append(float(mx.max(mx.abs(after-before)).item()))
    print('4 small model conversions cover AMPBlock1/2 and Snake/SnakeBeta. Max native difference',max(deltas))


def guards():
    unit = Activation1d(Snake(3))
    f = fused.FusedActivation(unit)
    reject(lambda:f(mx.zeros((2,3))))
    reject(lambda:f(mx.zeros((1,2,4))))
    reject(lambda:f(mx.zeros((1,2,3),dtype=mx.float16)))
    reject(lambda:f(mx.zeros((1,0,3))))
    reject(lambda:fused.FusedActivation(Activation1d(Snake(3),up_kernel_size=10)))
    reject(lambda:fused.FusedActivation(Activation1d(Snake(3),down_ratio=3)))
    unit.downsample.lowpass.padding_mode='constant'
    reject(lambda:fused.FusedActivation(unit))
    print('Rejected rank, channels, dtype, empty dimension, up kernel, down ratio and padding mismatches.')


def stress():
    # A conditioning diagnostic, not a guarantee for arbitrary float32 inputs.
    unit=Activation1d(SnakeBeta(17))
    unit.act.beta=mx.full((17,),0.5)
    x=make_input(1,17,17,'normal')
    for gain in [1,100,10000]:
        unit.act.alpha=mx.full((17,),float(gain))
        a,f,r=evaluate(unit,x)
        print(f'alpha={gain}, beta=0.5 diagnostic max abs native/Metal {np.max(np.abs(a-f)):.8g}, '
              f'native/float64 {np.max(np.abs(a-r)):.8g}, Metal/float64 {np.max(np.abs(f-r)):.8g}')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    print("MLX",mx.__version__,"NumPy",np.__version__,mx.device_info()["device_name"],"seed",SEED)
    print("fused.py SHA256",hashlib.sha256(Path(fused.__file__).read_bytes()).hexdigest())
    exact_taps()
    nonlinear()
    model_test()
    guards()
    stress()
    print("All mandatory checks passed.")
