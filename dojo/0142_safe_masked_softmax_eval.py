"""Reference and checks for Normalize only visible keys."""
import numpy as np

# Drill 1: The blocked key receives half the probability: exp(0)=1.
# Drill 2: Define its row to be zero instead of evaluating 0/0.

def masked_softmax_vjp(scores, allowed, upstream):
    if scores.ndim!=2 or scores.shape!=allowed.shape or scores.shape!=upstream.shape or allowed.dtype!=bool or any(a.dtype!=np.float64 or not np.isfinite(a).all() for a in (scores,upstream)):
        raise ValueError("invalid softmax inputs")
    p=np.zeros_like(scores)
    rows=allowed.any(axis=1)
    x=np.where(allowed[rows],scores[rows],-np.inf)
    if rows.any():
        e=np.exp(x-x.max(axis=1,keepdims=True))
        p[rows]=e/e.sum(axis=1,keepdims=True)
    return p,p*(upstream-(p*upstream).sum(axis=1,keepdims=True))


# %% [verifiers]
def verify_baseline_core(masked_softmax_vjp):
    s=np.array([[0.,100.,0.]])
    a=np.array([[True,False,True]])
    p,g=masked_softmax_vjp(s,a,np.array([[2.,99.,4.]]))
    np.testing.assert_allclose(p,[[.5,0,.5]])
    np.testing.assert_allclose(g,[[-.5,0,.5]])


def verify_followup_edges(masked_softmax_vjp):
    s=np.array([[2.,3.],[4.,5.]])
    a=np.array([[False,False],[True,False]])
    p,g=masked_softmax_vjp(s,a,np.ones_like(s))
    np.testing.assert_array_equal(p,[[0,0],[1,0]])
    np.testing.assert_array_equal(g,np.zeros_like(s))
    for shape in ((3,0),(0,3)):
        p,g=masked_softmax_vjp(np.zeros(shape),np.zeros(shape,dtype=bool),np.zeros(shape))
        assert p.shape==g.shape==shape


def verify_production_contract(masked_softmax_vjp):
    s=np.array([[1000.,999.,2000.],[-1000.,1000.,1.]])
    a=np.array([[True,True,False],[True,True,False]])
    u=np.array([[1.,2.,3.],[4.,5.,6.]])
    p,g=masked_softmax_vjp(s,a,u)
    q,h=masked_softmax_vjp(s+np.array([[4000.],[-3000.]]),a,u)
    np.testing.assert_allclose(p,q)
    np.testing.assert_allclose(g,h)
    np.testing.assert_allclose(g.sum(axis=1),0,atol=1e-14)
    d=np.array([[.3,-.2,.7],[.1,.5,-.8]])
    plus=masked_softmax_vjp(s+1e-4*d,a,u)[0]
    minus=masked_softmax_vjp(s-1e-4*d,a,u)[0]
    np.testing.assert_allclose(((plus-minus)*u).sum()/2e-4,(g*d).sum(),atol=1e-8)
    for args in [(s,a.astype(int),u),(s[:,:2],a,u),(s,a,u.astype(int))]:
        try:
            masked_softmax_vjp(*args)
        except ValueError:
            continue
        raise AssertionError("bad inputs accepted")


# %%
from torch_judge import evaluate
if not evaluate("0142_safe_masked_softmax_eval.py", masked_softmax_vjp):
    raise SystemExit(1)
