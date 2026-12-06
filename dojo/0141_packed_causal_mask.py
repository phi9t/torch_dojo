# %%
# 0141 · Construct block-causal attention masks
# Goal: Build the query-key adjacency matrix for independently packed documents. True means the query may read the key.
#
# Baseline — Return bool [B,T,T] from integer document_ids [B,T]. Axes are batch, query, key. Only past/current keys within the query's document are allowed.
#
# Follow-up — Negative IDs block queries and keys. Each maximal contiguous nonnegative run is independent, even if a raw ID reappears later.
#
# Production — Reject noninteger/non-rank-two arrays with ValueError. Handle B=0 and T=0, preserve input, and broadcast rather than looping over query-key pairs.

# %%
import numpy as np

# %% [drill]
# Read a query row
# Can query 3 read key 1 for [0,0,1,1]?
import numpy as np
d=np.array([0,0,1,1]); print(np.tri(4,dtype=bool)[3,1],(d[:,None]==d[None,:])[3,1])

# %% [drill]
# Broadcast direction
# Which axis holds the queries?
import numpy as np
p=np.arange(3); print((p[:,None]>=p[None,:]).astype(int))

# %% [answer]
def packed_causal_mask(document_ids):
    pass

# %%
from torch_judge import check
check("0141_packed_causal_mask_eval.py", stage="baseline")

# %%
check("0141_packed_causal_mask_eval.py", stage="followup")

# %%
check("0141_packed_causal_mask_eval.py", stage="production")
