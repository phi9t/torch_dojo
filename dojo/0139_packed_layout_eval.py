"""Reference and checks for Build packed layout metadata."""
import numpy as np

# Drill 1: Position resets at the start of each run.
# Drill 2: [0,3,5,9] describes three half-open intervals.

def packed_layout(document_ids):
    if document_ids.ndim!=2 or document_ids.dtype.kind not in "iu":
        raise ValueError("expected integer [B,T]")
    pos = np.zeros(document_ids.shape,dtype=np.int64)
    lengths = []
    for b,row in enumerate(document_ids):
        run,prev = 0,-1
        for t,doc in enumerate(row):
            doc = int(doc)
            if run and doc!=prev:
                lengths.append(run)
                run = 0
            if doc>=0:
                pos[b,t] = run
                run += 1
            prev = doc
        if run:
            lengths.append(run)
    return pos,np.flatnonzero(document_ids.ravel()>=0).astype(np.int64),np.r_[0,np.cumsum(lengths,dtype=np.int64)].astype(np.int64)


# %% [verifiers]
def verify_baseline_core(packed_layout):
    p,i,c = packed_layout(np.array([[7,7,9,9,-1]]))
    np.testing.assert_array_equal(p,[[0,1,0,1,0]])
    np.testing.assert_array_equal(i,[0,1,2,3])
    np.testing.assert_array_equal(c,[0,2,4])


def verify_followup_edges(packed_layout):
    p,i,c = packed_layout(np.array([[4,4,-1,4],[4,4,-1,-1]]))
    np.testing.assert_array_equal(p,[[0,1,0,0],[0,1,0,0]])
    np.testing.assert_array_equal(i,[0,1,3,4,5])
    np.testing.assert_array_equal(c,[0,2,3,5])
    for d in (np.empty((3,0),dtype=int),np.full((2,3),-1)):
        p,i,c = packed_layout(d)
        assert p.shape==d.shape and i.size==0
        np.testing.assert_array_equal(c,[0])


def verify_production_contract(packed_layout):
    d=np.array([[4,4],[4,4]])
    p,i,c=packed_layout(d)
    np.testing.assert_array_equal(c,[0,2,4])
    np.testing.assert_array_equal(p,[[0,1],[0,1]])
    np.testing.assert_array_equal(d,[[4,4],[4,4]])
    assert all(a.dtype==np.int64 for a in (p,i,c))
    for bad in (np.zeros(4,dtype=int),np.zeros((2,3))):
        try:
            packed_layout(bad)
        except ValueError:
            continue
        raise AssertionError("invalid metadata accepted")


# %%
from torch_judge import evaluate
if not evaluate("0139_packed_layout_eval.py", packed_layout):
    raise SystemExit(1)
