"""Reference and checks for Normalize masked losses across ranks."""
import numpy as np

# Drill 1: 1.333... rather than 2.
# Drill 2: R/N=0.5; DDP divides the sum of rank gradients by R.

def global_token_mean(losses, token_grads, masks):
    r=len(losses)
    if not r or len(token_grads)!=r or len(masks)!=r or not losses[0] or not token_grads[0] or token_grads[0][0].ndim!=2:
        raise ValueError("invalid ranks")
    p=token_grads[0][0].shape[1]
    if p<1:
        raise ValueError("invalid parameter width")
    sums=np.zeros((r,p))
    total,count=0.,0
    for i,(ls,gs,ms) in enumerate(zip(losses,token_grads,masks)):
        if not ls or len(ls)!=len(gs) or len(ls)!=len(ms):
            raise ValueError("invalid microbatches")
        for l,g,m in zip(ls,gs,ms):
            if l.ndim!=1 or g.shape!=(len(l),p) or m.shape!=l.shape or l.dtype!=np.float64 or g.dtype!=np.float64 or m.dtype!=bool or not np.isfinite(l[m]).all() or not np.isfinite(g[m]).all():
                raise ValueError("invalid token data")
            total+=l[m].sum()
            sums[i]+=g[m].sum(axis=0)
            count+=int(m.sum())
    if not count:
        return 0.,sums
    return float(total/count),sums*(r/count)


# %% [verifiers]
def verify_baseline_core(global_token_mean):
    l=[[np.array([1.,1.,1.])],[np.array([3.])]]
    g=[[np.array([[1.],[1.],[1.]])],[np.array([[3.]])]]
    m=[[np.ones(3,dtype=bool)],[np.ones(1,dtype=bool)]]
    loss,local=global_token_mean(l,g,m)
    assert loss==1.5
    np.testing.assert_allclose(local,[[1.5],[1.5]])


def verify_followup_edges(global_token_mean):
    l=[[np.array([1.,99.]),np.array([2.,3.])],[np.array([6.]),np.zeros(0)]]
    g=[[np.array([[1.],[99.]]),np.array([[2.],[3.]])],[np.array([[6.]]),np.zeros((0,1))]]
    m=[[np.array([True,False]),np.ones(2,dtype=bool)],[np.ones(1,dtype=bool),np.zeros(0,dtype=bool)]]
    loss,local=global_token_mean(l,g,m)
    assert loss==3.
    np.testing.assert_allclose(local,[[3.],[3.]])
    loss,local=global_token_mean(l,g,[[np.zeros_like(x) for x in row] for row in m])
    assert loss==0 and not local.any()


def verify_production_contract(global_token_mean):
    l=[[np.array([np.nan])],[np.array([1.,2.,3.,4.])]]
    g=[[np.array([[np.nan]])],[np.full((4,1),2.)]]
    m=[[np.array([False])],[np.ones(4,dtype=bool)]]
    loss,local=global_token_mean(l,g,m)
    assert loss==2.5
    np.testing.assert_allclose(local,[[0.],[4.]])
    assert np.isnan(l[0][0][0])
    rng=np.random.default_rng(147)
    g=[[rng.normal(size=(n,3)) for n in (3,7)],[rng.normal(size=(1,3))]]
    l=[[np.abs(x[:,0]) for x in row] for row in g]
    m=[[rng.random(len(x))>.3 for x in row] for row in g]
    loss,local=global_token_mean(l,g,m)
    expected=np.concatenate([x[y] for row,mask in zip(g,m) for x,y in zip(row,mask)])
    np.testing.assert_allclose(local.mean(axis=0),expected.mean(axis=0))
    try:
        global_token_mean(l,g,[])
    except ValueError:
        return
    raise AssertionError("missing rank masks accepted")


# %%
from torch_judge import evaluate
if not evaluate("0147_global_token_mean_eval.py", global_token_mean):
    raise SystemExit(1)
