# %%
# 0145 · Reset positions and reason about RoPE
# Goal: Implement adjacent-pair rotary embeddings and verify the invariance of within-document scores under a common shift of positions.
#
# Baseline — q,k float64 [T,D], even D>=2; position_ids integer [T]; inv_freq float64 [D/2]. Return rotated q,k. For pair (x,y), theta=position*inv_freq, rotate to (x*cos(theta)-y*sin(theta), x*sin(theta)+y*cos(theta)).
#
# Follow-up — Handle T=0 and repeated or reset positions. Verify a common offset preserves QK^T; position resets do not themselves mask attention.
#
# Production — Reject shape/dtype errors, negative positions and nonfinite inputs with ValueError. Preserve inputs; verify norms and separate per-segment shifts. Cross-segment scores need not be invariant.

# %%
import numpy as np

# %% [drill]
# One rotation
# Rotate (1,0) by pi/2.
import numpy as np
print(np.cos(np.pi/2),np.sin(np.pi/2))

# %% [drill]
# Reset is not isolation
# Two identical vectors at position 0: does their dot product vanish?
import numpy as np
print(np.dot([1.,0.],[1.,0.]))

# %% [answer]
def rotary_positions(q, k, position_ids, inv_freq):
    pass

# %%
from torch_judge import check
check("0145_packed_rotary_positions_eval.py", stage="baseline")

# %%
check("0145_packed_rotary_positions_eval.py", stage="followup")

# %%
check("0145_packed_rotary_positions_eval.py", stage="production")
