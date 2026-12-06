# %%
# 0134 · Score the next token
# Goal: Turn vocabulary logits into a language-model training signal.
# Return the mean next-token negative log-likelihood and its logit gradient.
#
# Baseline — Logits have shape [B,T,V]. At time t, score the token at t+1.
# Use natural logarithms. The last logit row in each sequence has no target.
# Predict: With uniform logits over four tokens, what is the loss?
#
# Follow-up — A pair contributes only if both positions belong to the same
# nonnegative document ID. A negative document ID denotes padding, whose
# token ID may be a sentinel. Exclude transitions between packed documents.
# Average over all contributing pairs across the batch. Return zero loss
# and a zero gradient when there are none. Masked logit rows have zero gradient.
#
# Production — Use stable log-sum-exp on the vocabulary axis. A large
# constant added independently to each logit row leaves both outputs unchanged.
# Inputs are finite float64 logits and integer [B,T] token and document IDs.
# Require V >= 1 and valid target IDs in [0,V). Reject shape, dtype or scored
# target errors with ValueError. Leave inputs intact.
#
# For focused practice on masking and packing, see workouts 0137–0148.

# %%
import numpy as np

# %% [drill]
# Where does one document stop?
# Document IDs [0,0,1,1,-1] hold two documents and padding. Which source positions predict a token?
import numpy as np
docs = np.array([0, 0, 1, 1, -1])
print(np.flatnonzero((docs[:-1] >= 0) & (docs[:-1] == docs[1:])))

# %% [drill]
# Two batches of different lengths
# One document contributes losses [1,2,3], another contributes [6]. Predict the reported token loss.
import numpy as np
print(np.mean([1., 2., 3., 6.]))

# %%
tokens = np.array([[2, 1, 3, 0]])
document_ids = np.array([[0, 0, 0, -1]])
logits = np.zeros((1, 4, 4), dtype=np.float64)

# %% [answer]
def next_token_loss(logits: np.ndarray, tokens: np.ndarray,
                    document_ids: np.ndarray) -> tuple[float, np.ndarray]:
    """Return mean loss and dlogits [B,T,V] for within-document next-token pairs."""
    pass

# %%
from torch_judge import check
check("0134_next_token_loss_eval.py", stage="baseline")

# %%
check("0134_next_token_loss_eval.py", stage="followup")

# %%
check("0134_next_token_loss_eval.py", stage="production")
