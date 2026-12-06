"""Reference and checks for Supervise assistant targets, retain prompt context."""
import numpy as np

# Drill 1: Positions 1 and 2: the source before a response token owns its prediction.
# Drill 2: Yes; prompt representations can receive indirect gradients.

def sft_masks(document_ids, assistant_tokens):
    if document_ids.ndim!=2 or document_ids.dtype.kind not in "iu" or assistant_tokens.shape!=document_ids.shape or assistant_tokens.dtype!=bool:
        raise ValueError("invalid SFT metadata")
    b,t=document_ids.shape
    starts=np.ones((b,t),dtype=bool)
    starts[:,1:]=document_ids[:,1:]!=document_ids[:,:-1]
    runs=np.cumsum(starts,axis=1)
    valid=document_ids>=0
    att=(runs[:,:,None]==runs[:,None,:])&valid[:,:,None]&valid[:,None,:]&np.tri(t,dtype=bool)
    supervised=np.zeros((b,t),dtype=bool)
    supervised[:,:-1]=valid[:,:-1]&(runs[:,:-1]==runs[:,1:])&assistant_tokens[:,1:]
    return att,supervised


# %% [verifiers]
def verify_baseline_core(sft_masks):
    d=np.array([[0,0,0,0]])
    a=np.array([[False,False,True,True]])
    m,s=sft_masks(d,a)
    np.testing.assert_array_equal(m[0],np.tri(4,dtype=bool))
    np.testing.assert_array_equal(s,[[0,1,1,0]])


def verify_followup_edges(sft_masks):
    d=np.array([[0,0,1,1,-1,1]])
    a=np.array([[False,True,True,True,True,True]])
    m,s=sft_masks(d,a)
    np.testing.assert_array_equal(s,[[1,0,1,0,0,0]])
    assert not m[0,5,3] and m[0,5,5] and not m[0,4].any()
    assert m[0,1,0]


def verify_production_contract(sft_masks):
    d=np.array([[0,0,1,1]])
    a=np.zeros_like(d,dtype=bool)
    m,s=sft_masks(d,a)
    n,t=sft_masks(d,~a)
    np.testing.assert_array_equal(m,n)
    assert not s.any()
    np.testing.assert_array_equal(t,[[1,0,1,0]])
    assert not a.any()
    m,s=sft_masks(d[:,:0],a[:,:0])
    assert m.shape==(1,0,0) and s.shape==(1,0)
    for args in ((d,a.astype(int)),(d[0],a[0]),(d,a[:,:2])):
        try:
            sft_masks(*args)
        except ValueError:
            continue
        raise AssertionError("invalid SFT masks accepted")


# %%
from torch_judge import evaluate
if not evaluate("0146_sft_target_mask_eval.py", sft_masks):
    raise SystemExit(1)
