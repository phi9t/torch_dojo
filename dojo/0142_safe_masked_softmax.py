# %%
# 0142 · Normalize only visible keys
# Goal: Implement stable masked softmax and its backward pass without NaNs on fully blocked rows.
#
# Baseline — Given finite float64 scores/upstream [R,K] and bool allowed [R,K], return (p,ds). Softmax normalizes allowed entries only. ds differentiates sum(p*upstream).
#
# Follow-up — Fully blocked rows have zero probability and gradient; blocked entries are exactly zero. Handle R=0 or K=0. Mask before exponentiating.
#
# Production — Validate ranks, matching shapes, dtypes and finiteness; raise ValueError on invalid inputs. Preserve inputs. Support logits around ±1000 and row shifts.

# %%
import numpy as np

# %% [drill]
# Zero score is not blocked
# What if you multiply scores by the mask?
import numpy as np
x=np.array([0.,100.])*[True,False]; print(np.exp(x)/np.exp(x).sum())

# %% [drill]
# All-masked query
# What weights should a padding query return?
import numpy as np
print(np.zeros(3))

# %% [answer]
def masked_softmax_vjp(scores, allowed, upstream):
    pass

# %%
from torch_judge import check
check("0142_safe_masked_softmax_eval.py", stage="baseline")

# %%
check("0142_safe_masked_softmax_eval.py", stage="followup")

# %%
check("0142_safe_masked_softmax_eval.py", stage="production")
