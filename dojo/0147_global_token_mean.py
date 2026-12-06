# %%
# 0147 · Normalize masked losses across ranks
# Goal: Simulate data-parallel training with uneven supervised-token counts across ranks and microbatches.
#
# Baseline — Inputs are nested lists [rank][microbatch]. Each losses is float64 [T], token_grads float64 [T,P] at a common parameter snapshot, masks bool [T]. Return (mean_loss, local_grads [R,P]). Scale each rank's gradient sum by R/global_count, so averaging local gradients gives the global token mean.
#
# Follow-up — Unequal lengths/counts and empty/all-masked microbatches are valid. Each rank contains at least one microbatch, P>=1 consistent. With no supervision return zero loss and zero local gradients.
#
# Production — Validate nested lengths, ranks, dtypes, shapes and finite scored values; masked values may be NaN. Reject errors with ValueError; preserve inputs. Do not average local means.

# %%
import numpy as np

# %% [drill]
# Means are not additive
# 100 tokens of loss 1 and 20 tokens of loss 3: global mean?
import numpy as np
print((100+60)/120,(1+3)/2)

# %% [drill]
# Cancel the reducer
# Two ranks with four total valid targets: scale each local sum by what?
import numpy as np
print(2/4)

# %% [answer]
def global_token_mean(losses, token_grads, masks):
    pass

# %%
from torch_judge import check
check("0147_global_token_mean_eval.py", stage="baseline")

# %%
check("0147_global_token_mean_eval.py", stage="followup")

# %%
check("0147_global_token_mean_eval.py", stage="production")
