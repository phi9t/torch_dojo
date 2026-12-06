# %%
# 0138 · Pack whole documents
# Goal: Use deterministic first-fit bin packing to reduce unused token slots without splitting documents.
#
# Baseline — Return (tokens, document_ids), int64 [R,width]. Visit input documents in order. Put each in the earliest row with space or open a new row. IDs are original input indices; padding has ID -1.
#
# Follow-up — Skip empty documents without renumbering IDs; empty input returns [0,width]. Real tokens can equal pad_id.
#
# Production — Require positive integer width, integer pad_id/tokens. Reject oversize documents with ValueError. Preserve inputs. First-fit must reuse earlier rows, not just the current row.

# %%
import numpy as np

# %% [drill]
# First-fit vs next-fit
# Width 5, lengths [3,3,2]. Which row gets doc 2?
import numpy as np
print(np.flatnonzero(np.array([2,2])>=2)[0])

# %% [drill]
# Identity survives
# Doc 2 fills a hole next to doc 0. What IDs are written?
import numpy as np
print(np.repeat([0,2],[3,2]))

# %% [answer]
def pack_documents(sequences, width, pad_id=0):
    pass

# %%
from torch_judge import check
check("0138_pack_documents_eval.py", stage="baseline")

# %%
check("0138_pack_documents_eval.py", stage="followup")

# %%
check("0138_pack_documents_eval.py", stage="production")
