# %%
# 0143 · Differentiate packed causal attention
# Goal: Implement packed single-head scaled dot-product attention and its analytic backward, preserving independent-document semantics in both directions.
#
# Baseline — q,k,v,upstream are finite float64 [T,D] with D>=1, docs integer [T]. Return (out,dq,dk,dv) [T,D] for causal attention and the VJP against upstream.
#
# Follow-up — Each contiguous nonnegative run is independent. Padding has zero output and q/k/v gradients even with nonzero upstream. Repeated raw IDs after a boundary are separate.
#
# Production — Reject invalid shapes, dtypes or nonfinite arrays with ValueError. Support T=0 and preserve inputs. Verify against finite differences and independent sequences.

# %%
import numpy as np

# %% [drill]
# Isolated values
# Zero scores; V=[100,200,1,3]. Final output of doc B?
import numpy as np
print(np.mean([1.,3.]),np.mean([100.,200.,1.,3.]))

# %% [drill]
# Backward isolation
# Only doc B has nonzero upstream. Can doc A get key gradients?
import numpy as np
print(np.zeros(2))

# %% [answer]
def packed_attention_vjp(q, k, v, document_ids, upstream):
    pass

# %%
from torch_judge import check
check("0143_packed_attention_vjp_eval.py", stage="baseline")

# %%
check("0143_packed_attention_vjp_eval.py", stage="followup")

# %%
check("0143_packed_attention_vjp_eval.py", stage="production")
