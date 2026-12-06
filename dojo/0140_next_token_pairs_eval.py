"""Reference and checks for Align next-token labels and masks."""
import numpy as np

# Drill 1: The correct target is 11.
# Drill 2: Only source positions 0 and 2.

def next_token_pairs(tokens, document_ids, ignore_index=-100):
    if tokens.ndim!=2 or tokens.shape!=document_ids.shape or any(a.dtype.kind not in "iu" for a in (tokens,document_ids)) or not isinstance(ignore_index,(int,np.integer)):
        raise ValueError("invalid token metadata")
    y = np.full(tokens.shape,ignore_index,dtype=np.int64)
    m = np.zeros(tokens.shape,dtype=bool)
    m[:,:-1] = (document_ids[:,:-1]>=0)&(document_ids[:,:-1]==document_ids[:,1:])
    y[:,:-1][m[:,:-1]] = tokens[:,1:][m[:,:-1]]
    return y,m


# %% [verifiers]
def verify_baseline_core(next_token_pairs):
    y,m=next_token_pairs(np.array([[10,11,12]]),np.array([[0,0,0]]))
    np.testing.assert_array_equal(y,[[11,12,-100]])
    np.testing.assert_array_equal(m,[[1,1,0]])


def verify_followup_edges(next_token_pairs):
    x=np.array([[10,11,20,21,-99,-99]])
    d=np.array([[0,0,1,1,-1,-1]])
    y,m=next_token_pairs(x,d)
    np.testing.assert_array_equal(y,[[11,-100,21,-100,-100,-100]])
    np.testing.assert_array_equal(m,[[1,0,1,0,0,0]])
    for shape in ((3,0),(2,1)):
        y,m=next_token_pairs(np.zeros(shape,dtype=int),np.zeros(shape,dtype=int))
        assert y.shape==m.shape==shape and not m.any()


def verify_production_contract(next_token_pairs):
    x=np.array([[3,-100,4,5]])
    d=np.array([[0,0,-1,-1]])
    y,m=next_token_pairs(x,d)
    assert y.dtype==np.int64 and m.dtype==bool
    np.testing.assert_array_equal(m,[[1,0,0,0]])
    np.testing.assert_array_equal(x,[[3,-100,4,5]])
    np.testing.assert_array_equal(d,[[0,0,-1,-1]])
    for args in ((x[0],d[0]),(x,d[:,:2]),(x.astype(float),d),(x,d,2.5)):
        try:
            next_token_pairs(*args)
        except ValueError:
            continue
        raise AssertionError("bad token metadata accepted")


# %%
from torch_judge import evaluate
if not evaluate("0140_next_token_pairs_eval.py", next_token_pairs):
    raise SystemExit(1)
