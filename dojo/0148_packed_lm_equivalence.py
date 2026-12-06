# %%
# 0148 · Train an isolated packed attention LM
# Goal: Combine attention isolation, shifted supervision, repeated-token embedding gradients and global token weighting. This is a minimal one-head residual attention LM, not a full GPT.
#
# Baseline — tokens, document_ids are integer [T], assistant_tokens bool [T] (all true for pretraining). embedding E float64 [V,D], head W float64 [D,V], V,D>=1. For real tokens gather X=E[tokens], padding X=0. Use Q=K=V=X (parameter sharing), scaled dot-product causal attention within each contiguous nonnegative run, H=X+P@X, logits=H@W. Return (mean_loss, dE, dW) with source t predicting t+1 only for same-document assistant targets. Use stable cross-entropy.
#
# Follow-up — Ignore padding IDs even if sentinel; no supervision gives zero loss and gradients. Prompt tokens are visible and can receive indirect gradients. Scatter-add repeated embedding IDs. Multiple runs with repeated raw IDs are independent.
#
# Production — Require matching ranks/shapes, integer IDs, boolean roles, finite float64 parameters, and real tokens in [0,V). Reject errors with ValueError. Preserve inputs. Gradients must match finite differences and token-weighted independent processing.

# %%
import numpy as np

# %% [drill]
# One valid target
# A two-token document with vocab size 4 and zero output head: loss?
import numpy as np
print(np.log(4))

# %% [drill]
# Repeated tokens
# Two occurrences of the same embedding receive gradients 2 and 3. What is the table update?
import numpy as np
a=np.zeros(2); np.add.at(a,[0,0],[2,3]); print(a)

# %% [answer]
def packed_lm(tokens, document_ids, assistant_tokens, embedding, head):
    pass

# %%
from torch_judge import check
check("0148_packed_lm_equivalence_eval.py", stage="baseline")

# %%
check("0148_packed_lm_equivalence_eval.py", stage="followup")

# %%
check("0148_packed_lm_equivalence_eval.py", stage="production")
