"""Reference and checks for Differentiate packed causal attention."""
import numpy as np

# Drill 1: Isolated attention yields 2, not 76.
# Drill 2: No. Cross-document weights and score gradients are zero.

def packed_attention_vjp(q, k, v, document_ids, upstream):
    if q.ndim!=2 or q.shape[1]<1 or document_ids.shape!=(len(q),) or document_ids.dtype.kind not in "iu" or any(a.shape!=q.shape or a.dtype!=np.float64 or not np.isfinite(a).all() for a in (q,k,v,upstream)):
        raise ValueError("invalid attention inputs")
    t,d=q.shape
    starts=np.ones(t,dtype=bool)
    starts[1:]=document_ids[1:]!=document_ids[:-1]
    runs=np.cumsum(starts)
    valid=document_ids>=0
    allowed=(runs[:,None]==runs[None,:])&valid[:,None]&valid[None,:]&np.tri(t,dtype=bool)
    p=np.zeros((t,t))
    s=np.where(allowed[valid],(q@k.T)[valid]/np.sqrt(d),-np.inf)
    if valid.any():
        e=np.exp(s-s.max(axis=1,keepdims=True))
        p[valid]=e/e.sum(axis=1,keepdims=True)
    dp=upstream@v.T
    ds=p*(dp-(dp*p).sum(axis=1,keepdims=True))/np.sqrt(d)
    return p@v,ds@k,ds.T@q,p.T@upstream


# %% [verifiers]
def verify_baseline_core(packed_attention_vjp):
    q=np.zeros((4,1))
    v=np.array([[100.],[200.],[1.],[3.]])
    o,dq,dk,dv=packed_attention_vjp(q,q,v,np.array([0,0,1,1]),np.ones_like(q))
    np.testing.assert_allclose(o[:,0],[100,150,1,2])
    np.testing.assert_array_equal(dq,np.zeros_like(q))
    np.testing.assert_array_equal(dk,np.zeros_like(q))
    np.testing.assert_allclose(dv[:,0],[1.5,.5,1.5,.5])


def verify_followup_edges(packed_attention_vjp):
    rng=np.random.default_rng(143)
    q,k,v,g=[rng.normal(size=(7,3)) for _ in range(4)]
    docs=np.array([0,0,-1,0,1,1,-1])
    actual=packed_attention_vjp(q,k,v,docs,g)
    for x in actual:
        np.testing.assert_array_equal(x[[2,6]],np.zeros((2,3)))
    for i,j in [(0,2),(3,4),(4,6)]:
        isolated=packed_attention_vjp(q[i:j],k[i:j],v[i:j],np.zeros(j-i,dtype=int),g[i:j])
        for a,b in zip(actual,isolated):
            np.testing.assert_allclose(a[i:j],b)
    g[:4]=0
    for x in packed_attention_vjp(q,k,v,docs,g)[1:]:
        np.testing.assert_array_equal(x[:4],np.zeros((4,3)))


def verify_production_contract(packed_attention_vjp):
    rng=np.random.default_rng(7)
    q,k,v,g=[rng.normal(size=(5,3)) for _ in range(4)]
    docs=np.array([0,0,1,1,-1])
    args=[q,k,v]
    actual=packed_attention_vjp(q,k,v,docs,g)
    for i in range(3):
        direction=rng.normal(size=q.shape)
        plus,minus=args.copy(),args.copy()
        plus[i]=args[i]+1e-5*direction
        minus[i]=args[i]-1e-5*direction
        p=packed_attention_vjp(*plus,docs,g)[0]
        m=packed_attention_vjp(*minus,docs,g)[0]
        np.testing.assert_allclose(((p-m)*g).sum()/2e-5,(actual[i+1]*direction).sum(),atol=1e-8)
    for a in packed_attention_vjp(q[:0],k[:0],v[:0],docs[:0],g[:0]):
        assert a.shape==(0,3)
    try:
        packed_attention_vjp(q,k,v,docs.astype(float),g)
    except ValueError:
        return
    raise AssertionError("invalid IDs accepted")


# %%
from torch_judge import evaluate
if not evaluate("0143_packed_attention_vjp_eval.py", packed_attention_vjp):
    raise SystemExit(1)
