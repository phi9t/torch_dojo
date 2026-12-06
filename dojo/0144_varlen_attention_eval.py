"""Reference and checks for Attend using cumulative sequence lengths."""
import numpy as np

# Drill 1: Lengths 3,2,4.
# Drill 2: The isolated logical pair count is roughly four times smaller; actual GPU wall time depends on tiling.

def varlen_attention(q, k, v, cu_seqlens):
    if q.ndim!=2 or q.shape[1]<1 or any(a.shape!=q.shape or a.dtype!=np.float64 or not np.isfinite(a).all() for a in (q,k,v)):
        raise ValueError("invalid qkv")
    if cu_seqlens.ndim!=1 or cu_seqlens.dtype.kind not in "iu" or not len(cu_seqlens) or cu_seqlens[0]!=0 or cu_seqlens[-1]!=len(q) or np.any(cu_seqlens[1:]<=cu_seqlens[:-1]):
        raise ValueError("invalid offsets")
    out=np.empty_like(q)
    pairs=0
    for start,end in zip(cu_seqlens[:-1],cu_seqlens[1:]):
        start,end=int(start),int(end)
        n=end-start
        s=q[start:end]@k[start:end].T/np.sqrt(q.shape[1])
        s=np.where(np.tri(n,dtype=bool),s,-np.inf)
        e=np.exp(s-s.max(axis=1,keepdims=True))
        out[start:end]=(e/e.sum(axis=1,keepdims=True))@v[start:end]
        pairs+=n*(n+1)//2
    return out,pairs


# %% [verifiers]
def verify_baseline_core(varlen_attention):
    q=np.zeros((4,1)); v=np.array([[100.],[200.],[1.],[3.]])
    o,n=varlen_attention(q,q,v,np.array([0,2,4]))
    np.testing.assert_allclose(o[:,0],[100,150,1,2])
    assert n==6


def verify_followup_edges(varlen_attention):
    q=np.zeros((5,2)); v=np.arange(10,dtype=float).reshape(5,2)
    o,n=varlen_attention(q,q,v,np.array([0,1,5]))
    np.testing.assert_allclose(o[0],v[0])
    np.testing.assert_allclose(o[4],v[1:].mean(axis=0))
    assert n==11
    o,n=varlen_attention(q[:0],q[:0],v[:0],np.array([0]))
    assert o.shape==(0,2) and n==0


def verify_production_contract(varlen_attention):
    rng=np.random.default_rng(144)
    q,k,v=[rng.normal(size=(9,4)) for _ in range(3)]
    offsets=np.array([0,3,5,9])
    expected=[]
    for a,b in zip(offsets[:-1],offsets[1:]):
        for i in range(a,b):
            s=k[a:i+1]@q[i]/2
            p=np.exp(s-s.max())
            expected.append(p@v[a:i+1]/p.sum())
    o,n=varlen_attention(q,k,v,offsets)
    np.testing.assert_allclose(o,expected)
    assert n==19
    for c in ([0,2,2,9],[1,9],[0,8],[0,5,3,9],[]):
        try:
            varlen_attention(q,k,v,np.array(c,dtype=int))
        except ValueError:
            continue
        raise AssertionError("bad offsets accepted")


# %%
from torch_judge import evaluate
if not evaluate("0144_varlen_attention_eval.py", varlen_attention):
    raise SystemExit(1)
