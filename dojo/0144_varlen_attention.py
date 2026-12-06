# %%
# 0144 · Attend using cumulative sequence lengths
# Goal: Write a segmented NumPy attention reference that does not allocate a global score matrix. This models the logical work of a varlen kernel, not GPU tiling.
#
# Baseline — q,k,v finite float64 [N,D], D>=1. cu_seqlens is a rank-one integer array of strictly increasing offsets from 0 to N. Return (out,pairs) where out is causal attention within each interval and pairs is the number of logical causal query-key pairs.
#
# Follow-up — Uneven and length-one segments are valid. N=0 is represented by [0]. Count sum(l*(l+1)//2). Never form cross-document scores.
#
# Production — Reject invalid inputs and malformed offsets (including duplicates) with ValueError. Preserve inputs. Match a scalar-loop oracle.

# %%
import numpy as np

# %% [drill]
# Decode offsets
# What lengths do [0,3,5,9] represent?
import numpy as np
print(np.diff([0,3,5,9]))

# %% [drill]
# Logical work
# Four length-1024 documents versus one length-4096 sequence: count causal pairs.
import numpy as np
print(4*1024*1025//2,4096*4097//2)

# %% [answer]
def varlen_attention(q, k, v, cu_seqlens):
    pass

# %%
from torch_judge import check
check("0144_varlen_attention_eval.py", stage="baseline")

# %%
check("0144_varlen_attention_eval.py", stage="followup")

# %%
check("0144_varlen_attention_eval.py", stage="production")
