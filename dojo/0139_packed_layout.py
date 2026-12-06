# %%
# 0139 · Build packed layout metadata
# Goal: Translate a padded document layout into logical position IDs, a gather map, and cumulative segment offsets.
#
# Baseline — Return (positions, flat_indices, cu_seqlens), int64 arrays. positions [B,T] restarts at zero for each maximal contiguous run of nonnegative IDs, zero for padding. flat_indices selects real tokens from the row-major flattened layout. cu_seqlens begins at 0 and gives cumulative lengths of these runs.
#
# Follow-up — Row boundaries and negative IDs separate runs. Repeated raw IDs in disjoint runs are separate segments. Empty layouts and all-padding return offsets [0].
#
# Production — Require rank-two integer document_ids; reject other ranks/dtypes with ValueError. Preserve inputs.

# %%
import numpy as np

# %% [drill]
# Logical position
# For [7,7,9,9,-1], predict positions.
import numpy as np
print([0,1,0,1,0])

# %% [drill]
# Exclusive offsets
# Lengths [3,2,4]: what are the boundaries?
import numpy as np
print(np.r_[0,np.cumsum([3,2,4])])

# %% [answer]
def packed_layout(document_ids):
    pass

# %%
from torch_judge import check
check("0139_packed_layout_eval.py", stage="baseline")

# %%
check("0139_packed_layout_eval.py", stage="followup")

# %%
check("0139_packed_layout_eval.py", stage="production")
