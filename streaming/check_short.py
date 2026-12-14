import numpy as np
import mlx.core as mx
from drifting_tts.mlx.bigvgan import fused_activation
for batch,t,c in [(2,1,1),(1,1,8),(1,1,16),(1,1,24),(2,1,48),(1,9,8)]:
    try:
        x=mx.ones((batch,t,c))
        print((batch,t,c),np.array(fused_activation(x,mx.ones((c,)),mx.ones((c,))))[0,0,0])
    except RuntimeError as e:
        print((batch,t,c),str(e).splitlines()[1])
