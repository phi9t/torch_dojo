"""Reference and checks for Train an isolated packed attention LM."""
import numpy as np

# Drill 1: Uniform logits give ln(4).
# Drill 2: Scatter-add accumulates both contributions; ordinary advanced indexing assignment may overwrite.

def packed_lm(tokens, document_ids, assistant_tokens, embedding, head):
    if tokens.ndim!=1 or document_ids.shape!=tokens.shape or assistant_tokens.shape!=tokens.shape or tokens.dtype.kind not in "iu" or document_ids.dtype.kind not in "iu" or assistant_tokens.dtype!=bool or embedding.ndim!=2 or min(embedding.shape)<1 or head.shape!=embedding.shape[::-1] or any(a.dtype!=np.float64 or not np.isfinite(a).all() for a in (embedding,head)):
        raise ValueError("invalid model inputs")
    real=document_ids>=0
    vocab,d=embedding.shape
    if np.any(tokens[real]<0) or np.any(tokens[real]>=vocab):
        raise ValueError("invalid real token")
    x=np.zeros((len(tokens),d))
    x[real]=embedding[tokens[real]]
    starts=np.ones(len(tokens),dtype=bool)
    starts[1:]=document_ids[1:]!=document_ids[:-1]
    runs=np.cumsum(starts)
    allowed=(runs[:,None]==runs[None,:])&real[:,None]&real[None,:]&np.tri(len(tokens),dtype=bool)
    p=np.zeros(allowed.shape,dtype=float)
    s=np.where(allowed[real],(x@x.T)[real]/np.sqrt(d),-np.inf)
    if real.any():
        e=np.exp(s-s.max(axis=1,keepdims=True))
        p[real]=e/e.sum(axis=1,keepdims=True)
    h=x+p@x
    idx=np.flatnonzero(real[:-1]&(runs[:-1]==runs[1:])&assistant_tokens[1:])
    if not len(idx):
        return 0.,np.zeros_like(embedding),np.zeros_like(head)
    y=tokens[idx+1]
    z=h[idx]@head
    z=z-z.max(axis=1,keepdims=True)
    e=np.exp(z)
    total=e.sum(axis=1,keepdims=True)
    rows=np.arange(len(idx))
    loss=(np.log(total[:,0])-z[rows,y]).mean()
    dz=e/total
    dz[rows,y]-=1
    dz/=len(idx)
    dw=h[idx].T@dz
    dh=np.zeros_like(x)
    dh[idx]=dz@head.T
    dp=dh@x.T
    ds=p*(dp-(p*dp).sum(axis=1,keepdims=True))/np.sqrt(d)
    dx=dh+p.T@dh+ds@x+ds.T@x
    de=np.zeros_like(embedding)
    np.add.at(de,tokens[real],dx[real])
    return float(loss),de,dw


# %% [verifiers]
def verify_baseline_core(packed_lm):
    t=np.array([0,1]); docs=np.array([0,0]); a=np.ones(2,dtype=bool)
    e=np.array([[1.,2.],[3.,4.]])
    w=np.zeros((2,2))
    loss,de,dw=packed_lm(t,docs,a,e,w)
    np.testing.assert_allclose(loss,np.log(2))
    np.testing.assert_array_equal(de,np.zeros_like(e))
    np.testing.assert_allclose(dw,[[1.,-1.],[2.,-2.]])


def verify_followup_edges(packed_lm):
    rng=np.random.default_rng(148)
    e=rng.normal(size=(5,3)); w=rng.normal(size=(3,5))
    t=np.array([0,1,1,2,-999,3,4,3]); d=np.array([0,0,0,0,-1,0,0,0])
    a=np.array([False,False,True,True,True,False,True,False])
    packed=packed_lm(t,d,a,e,w)
    first=packed_lm(t[:4],d[:4],a[:4],e,w)
    second=packed_lm(t[5:],d[5:],a[5:],e,w)
    for x,y,z in zip(packed,first,second):
        np.testing.assert_allclose(x,(2*y+z)/3)
    loss,de,dw=packed_lm(t,d,np.zeros_like(a),e,w)
    assert loss==0 and not de.any() and not dw.any()
    loss,de,dw=packed_lm(t[:0],d[:0],a[:0],e,w)
    assert loss==0 and not de.any() and not dw.any()


def verify_production_contract(packed_lm):
    rng=np.random.default_rng(20)
    e=rng.normal(size=(4,3)); w=rng.normal(size=(3,4))
    t=np.array([0,0,1,-99,2,3]); d=np.array([0,0,0,-1,1,1])
    a=np.array([False,False,True,False,False,True])
    before=[x.copy() for x in (t,d,a,e,w)]
    loss,de,dw=packed_lm(t,d,a,e,w)
    assert np.linalg.norm(de[0])>0
    for i,grad in enumerate((de,dw)):
        direction=rng.normal(size=grad.shape)
        plus=[e,w]; minus=[e,w]
        plus[i]=plus[i]+1e-5*direction
        minus[i]=minus[i]-1e-5*direction
        fd=(packed_lm(t,d,a,*plus)[0]-packed_lm(t,d,a,*minus)[0])/2e-5
        np.testing.assert_allclose(fd,(grad*direction).sum(),atol=1e-8)
    for x,y in zip((t,d,a,e,w),before):
        np.testing.assert_array_equal(x,y)
    bad=t.copy(); bad[0]=99
    try:
        packed_lm(bad,d,a,e,w)
    except ValueError:
        return
    raise AssertionError("invalid real token accepted")


# %%
from torch_judge import evaluate
if not evaluate("0148_packed_lm_equivalence_eval.py", packed_lm):
    raise SystemExit(1)
