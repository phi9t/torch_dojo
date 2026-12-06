"""Reference and checks for Pad a ragged batch."""
import numpy as np

# Drill 1: Six of twelve slots are real.
# Drill 2: No. Validity comes from the sequence length, not the token value.

def pad_batch(sequences, width, pad_id=0):
    if not isinstance(width,(int,np.integer)) or width<0 or not isinstance(pad_id,(int,np.integer)):
        raise ValueError("invalid width or pad ID")
    x = np.full((len(sequences),width),pad_id,dtype=np.int64)
    m = np.zeros(x.shape,dtype=bool)
    for b,s in enumerate(sequences):
        if len(s)>width or any(not isinstance(t,(int,np.integer)) for t in s):
            raise ValueError("invalid sequence")
        x[b,:len(s)] = s
        m[b,:len(s)] = True
    return x,m


# %% [verifiers]
def verify_baseline_core(pad_batch):
    x,m = pad_batch([[1,2,3],[4]],4)
    np.testing.assert_array_equal(x,[[1,2,3,0],[4,0,0,0]])
    np.testing.assert_array_equal(m,[[1,1,1,0],[1,0,0,0]])
    assert x.dtype == np.int64 and m.dtype == bool


def verify_followup_edges(pad_batch):
    for seq,w in [([],3),([[],[]],0),([[],[0]],2)]:
        x,m = pad_batch(seq,w)
        assert x.shape == m.shape == (len(seq),w)
        assert m.sum() == sum(map(len,seq))


def verify_production_contract(pad_batch):
    seq = [[0,7],[]]
    x,m = pad_batch(seq,4)
    np.testing.assert_array_equal(m,[[1,1,0,0],[0,0,0,0]])
    assert seq == [[0,7],[]]
    for args in [([[1,2]],1),([[1.5]],2),([], -1),([],1.5),([],2,1.5)]:
        try:
            pad_batch(*args)
        except ValueError:
            continue
        raise AssertionError("invalid arguments accepted")


# %%
from torch_judge import evaluate
if not evaluate("0137_pad_ragged_batch_eval.py", pad_batch):
    raise SystemExit(1)
