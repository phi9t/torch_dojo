# %%
# 0140 · Align next-token labels and masks
# Goal: Construct source-aligned targets and eligibility before evaluating vocabulary cross-entropy.
#
# Baseline — Return (labels, mask), int64 and bool [B,T]. Logit t predicts token t+1. Last source is ignored. Set ignored labels to ignore_index.
#
# Follow-up — Score only adjacent tokens in the same nonnegative document; padding never counts even if IDs match. Empty time axes and single-token rows are valid.
#
# Production — Require matching rank-two integer arrays and integer ignore_index; reject errors with ValueError. Preserve inputs. Explicit mask is authoritative even if a real token equals ignore_index.

# %%
import numpy as np

# %% [drill]
# Shift direction
# Tokens [10,11,12]: what does logit row 0 predict?
import numpy as np
print(np.array([10,11,12])[1:])

# %% [drill]
# Boundary mask
# Which sources in [0,0,1,1,-1,-1] count?
import numpy as np
d=np.array([0,0,1,1,-1,-1]); print(np.flatnonzero((d[:-1]>=0)&(d[:-1]==d[1:])))

# %% [answer]
def next_token_pairs(tokens, document_ids, ignore_index=-100):
    pass

# %%
from torch_judge import check
check("0140_next_token_pairs_eval.py", stage="baseline")

# %%
check("0140_next_token_pairs_eval.py", stage="followup")

# %%
check("0140_next_token_pairs_eval.py", stage="production")
