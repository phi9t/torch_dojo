# %%
# 0146 · Supervise assistant targets, retain prompt context
# Goal: Separate the attention graph from the objective: prompt tokens remain visible even when their target labels are ignored.
#
# Baseline — Return (attention_allowed, supervised), bool [B,T,T] and [B,T], given integer document_ids [B,T] and bool assistant_tokens [B,T] aligned to targets. Attention is causal within each contiguous nonnegative run. Source t is supervised when t+1 is an assistant target in the same run.
#
# Follow-up — Padding and the final source are ignored. A prompt source directly before an assistant target IS supervised. Reused IDs separated by boundaries are independent.
#
# Production — Reject shape/dtype/rank errors with ValueError. Handle empty axes and all-prompt batches. Preserve inputs. Attention must not depend on assistant_tokens.

# %%
import numpy as np

# %% [drill]
# First response token
# Roles=[prompt,prompt,assistant,assistant]. Which source positions train?
import numpy as np
a=np.array([False,False,True,True]); print(np.flatnonzero(a[1:]))

# %% [drill]
# Visibility vs supervision
# Can a response token read an ignored prompt?
import numpy as np
print(np.tri(4,dtype=bool)[3,0])

# %% [answer]
def sft_masks(document_ids, assistant_tokens):
    pass

# %%
from torch_judge import check
check("0146_sft_target_mask_eval.py", stage="baseline")

# %%
check("0146_sft_target_mask_eval.py", stage="followup")

# %%
check("0146_sft_target_mask_eval.py", stage="production")
