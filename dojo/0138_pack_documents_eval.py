"""Reference and checks for Pack whole documents."""
import numpy as np

# Drill 1: Row 0 has room, so first-fit reuses it.
# Drill 2: IDs refer to the original input documents.

def pack_documents(sequences, width, pad_id=0):
    if not isinstance(width,(int,np.integer)) or width<=0 or not isinstance(pad_id,(int,np.integer)):
        raise ValueError("invalid width or pad ID")
    rows,docs,used = [],[],[]
    for i,s in enumerate(sequences):
        n = len(s)
        if n>width or any(not isinstance(x,(int,np.integer)) for x in s):
            raise ValueError("invalid document")
        if not n:
            continue
        b = next((j for j,u in enumerate(used) if width-u>=n),len(rows))
        if b==len(rows):
            rows.append(np.full(width,pad_id,dtype=np.int64))
            docs.append(np.full(width,-1,dtype=np.int64))
            used.append(0)
        a = used[b]
        rows[b][a:a+n] = s
        docs[b][a:a+n] = i
        used[b] += n
    return np.array(rows,dtype=np.int64).reshape(-1,width),np.array(docs,dtype=np.int64).reshape(-1,width)


# %% [verifiers]
def verify_baseline_core(pack_documents):
    x,d = pack_documents([[1,2],[3,4],[5,6,7]],4)
    np.testing.assert_array_equal(x,[[1,2,3,4],[5,6,7,0]])
    np.testing.assert_array_equal(d,[[0,0,1,1],[2,2,2,-1]])


def verify_followup_edges(pack_documents):
    x,d = pack_documents([[],[0,1],[],[2]],3)
    np.testing.assert_array_equal(x,[[0,1,2]])
    np.testing.assert_array_equal(d,[[1,1,3]])
    assert all(a.shape==(0,5) for a in pack_documents([[],[]],5))


def verify_production_contract(pack_documents):
    seq = [[0,1,2],[3,4,5],[6,7]]
    x,d = pack_documents(seq,5)
    np.testing.assert_array_equal(d,[[0,0,0,2,2],[1,1,1,-1,-1]])
    np.testing.assert_array_equal(x,[[0,1,2,6,7],[3,4,5,0,0]])
    assert seq == [[0,1,2],[3,4,5],[6,7]]
    rng = np.random.default_rng(138)
    seq = [rng.integers(0,10,size=int(n)).tolist() for n in rng.integers(0,9,size=20)]
    x,d = pack_documents(seq,8)
    for i,s in enumerate(seq):
        np.testing.assert_array_equal(x[d==i],s)
        assert np.any(d==i,axis=1).sum()==bool(s)
    for args in [([[1,2]],1),([[.5]],4),([],0)]:
        try:
            pack_documents(*args)
        except ValueError:
            continue
        raise AssertionError("invalid packing accepted")


# %%
from torch_judge import evaluate
if not evaluate("0138_pack_documents_eval.py", pack_documents):
    raise SystemExit(1)
