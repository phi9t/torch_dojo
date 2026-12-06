"""Reference and checks for Reset positions and reason about RoPE."""
import numpy as np

# Drill 1: Approximately (0,1); rotation preserves Euclidean norm.
# Drill 2: No. Positional coordinates are not visibility constraints.

def rotary_positions(q, k, position_ids, inv_freq):
    if q.ndim!=2 or q.shape[1]<2 or q.shape[1]%2 or k.shape!=q.shape or position_ids.shape!=(len(q),) or position_ids.dtype.kind not in "iu" or np.any(position_ids<0) or inv_freq.shape!=(q.shape[1]//2,) or any(a.dtype!=np.float64 or not np.isfinite(a).all() for a in (q,k,inv_freq)):
        raise ValueError("invalid RoPE inputs")
    theta=position_ids[:,None]*inv_freq[None,:]
    c,s=np.cos(theta),np.sin(theta)
    def rotate(x):
        y=np.empty_like(x)
        y[:,0::2]=x[:,0::2]*c-x[:,1::2]*s
        y[:,1::2]=x[:,0::2]*s+x[:,1::2]*c
        return y
    return rotate(q),rotate(k)


# %% [verifiers]
def verify_baseline_core(rotary_positions):
    q=np.array([[1.,0.],[1.,0.]])
    a,b=rotary_positions(q,q,np.array([0,1]),np.array([np.pi/2]))
    np.testing.assert_allclose(a,[[1,0],[0,1]],atol=1e-14)
    np.testing.assert_allclose(b,a)


def verify_followup_edges(rotary_positions):
    rng=np.random.default_rng(145)
    q,k=[rng.normal(size=(4,4)) for _ in range(2)]
    f=np.array([.3,.1]); p=np.array([0,1,0,1])
    a,b=rotary_positions(q,k,p,f)
    c,d=rotary_positions(q,k,p+123,f)
    np.testing.assert_allclose(a@b.T,c@d.T,atol=1e-13)
    for x in rotary_positions(q[:0],k[:0],p[:0],f):
        assert x.shape==(0,4)


def verify_production_contract(rotary_positions):
    rng=np.random.default_rng(19)
    q,k=[rng.normal(size=(5,4)) for _ in range(2)]
    f=np.array([1.,.2]); p=np.array([0,1,2,0,1])
    old=q.copy()
    a,b=rotary_positions(q,k,p,f)
    c,d=rotary_positions(q,k,p+np.array([10,10,10,21,21]),f)
    for sl in (slice(0,3),slice(3,5)):
        np.testing.assert_allclose(a[sl]@b[sl].T,c[sl]@d[sl].T,atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(q,axis=1),np.linalg.norm(a,axis=1))
    np.testing.assert_array_equal(q,old)
    try:
        rotary_positions(q,k,p-1,f)
    except ValueError:
        return
    raise AssertionError("negative position accepted")


# %%
from torch_judge import evaluate
if not evaluate("0145_packed_rotary_positions_eval.py", rotary_positions):
    raise SystemExit(1)
