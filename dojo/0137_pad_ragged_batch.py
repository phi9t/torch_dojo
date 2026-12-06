# %%
# 0137 · Pad a ragged batch
# Goal: Turn variable-length token sequences into rectangular tensors and distinguish valid tokens from padding independently of their token IDs.
#
# Baseline — Return (tokens, valid), int64 and bool [B,width]. Left-align each integer list and fill unused slots with pad_id; True marks real tokens.
#
# Follow-up — Empty sequences and empty batches are valid; width zero is valid for empty sequences. A real token equal to pad_id is still valid.
#
# Production — Reject noninteger/negative width, noninteger pad_id or tokens, and sequences longer than width with ValueError. Preserve inputs.

# %%
import numpy as np

# %% [drill]
# Count slots
# Lengths 3,1,2 at width 4: what fraction is real?
import numpy as np
print(6/12)

# %% [drill]
# A real zero token
# Does x != pad_id identify all real tokens?
import numpy as np
print(np.array([0,7,0,0])!=0, np.arange(4)<2)

# %% [answer]
def pad_batch(sequences, width, pad_id=0):
    pass

# %%
from torch_judge import check
check("0137_pad_ragged_batch_eval.py", stage="baseline")

# %%
check("0137_pad_ragged_batch_eval.py", stage="followup")

# %%
check("0137_pad_ragged_batch_eval.py", stage="production")
