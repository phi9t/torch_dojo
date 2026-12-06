"""Reference and checks for Construct block-causal attention masks."""
import numpy as np

# Drill 1: Causality alone allows it; document isolation blocks it.
# Drill 2: Rows are queries, columns are keys.

def packed_causal_mask(document_ids):
    if document_ids.ndim!=2 or document_ids.dtype.kind not in "iu":
        raise ValueError("expected integer [B,T]")
    b,t = document_ids.shape
    starts = np.ones((b,t),dtype=bool)
    starts[:,1:] = document_ids[:,1:]!=document_ids[:,:-1]
    runs = np.cumsum(starts,axis=1)
    valid = document_ids>=0
    return (runs[:,:,None]==runs[:,None,:]) & valid[:,:,None] & valid[:,None,:] & np.tri(t,dtype=bool)


# %% [verifiers]
def verify_baseline_core(packed_causal_mask):
    m=packed_causal_mask(np.array([[0,0,1,1]]))
    np.testing.assert_array_equal(m,[[[1,0,0,0],[1,1,0,0],[0,0,1,0],[0,0,1,1]]])
    assert m.dtype==bool


def verify_followup_edges(packed_causal_mask):
    d=np.array([[7,7,-1,7],[-1,2,2,2]])
    m=packed_causal_mask(d)
    np.testing.assert_array_equal(m[0],[[1,0,0,0],[1,1,0,0],[0,0,0,0],[0,0,0,1]])
    np.testing.assert_array_equal(m[1],[[0,0,0,0],[0,1,0,0],[0,1,1,0],[0,1,1,1]])


def verify_production_contract(packed_causal_mask):
    rng=np.random.default_rng(141)
    d=rng.integers(-1,3,size=(3,12))
    before=d.copy()
    expected=np.zeros((3,12,12),dtype=bool)
    for b,row in enumerate(d):
        for q in range(12):
            for k in range(q+1):
                expected[b,q,k]=row[q]>=0 and np.all(row[k:q+1]==row[q])
    np.testing.assert_array_equal(packed_causal_mask(d),expected)
    np.testing.assert_array_equal(d,before)
    for shape in ((0,3),(2,0)):
        assert packed_causal_mask(np.empty(shape,dtype=int)).shape==(*shape,shape[-1])
    for bad in (np.zeros(3,dtype=int),np.zeros((2,3))):
        try:
            packed_causal_mask(bad)
        except ValueError:
            continue
        raise AssertionError("bad metadata accepted")


# %%
from torch_judge import evaluate
if not evaluate("0141_packed_causal_mask_eval.py", packed_causal_mask):
    raise SystemExit(1)
