# %%
# 0135 · Differentiate causal attention
# Goal: Backpropagate through a single attention operation. The forward pass
# cached probabilities P = masked_softmax(Q @ K.T / sqrt(D)) and returned
# O = P @ V. Given dO, return (dQ, dK, dV) with NumPy.
#
# Baseline — One head. Q and K have shape [T,D], V and dO have [T,E],
# and P has [T,T]. Row i contains the weights of query i. In a two-token
# causal sequence the first query has exactly one possible key.
# Predict: Can changing the first query alter its softmax row?
#
# Follow-up — Support [B,H,T,D] with independent heads and examples.
# Some rows may be empty (P is zero); some keys may be unreachable.
# A zero probability carries no gradient through its score. Use the
# exact cached P, which already includes all masks used in the forward pass.
#
# Production — Differentiate rowwise without allocating a softmax Jacobian
# or a tensor of shape [T,T,T]. Preserve all inputs, accept strided arrays,
# and compare against a float64 directional derivative of an independent
# forward loop. Shapes are compatible, inputs finite, and D is positive.

# %%
import numpy as np

# %% [drill]
# A forced choice
# A query can see exactly one key. Double its score. How much does its attention output move?
import numpy as np
for score in (1., 2.):
    print(np.exp(score) / np.exp(score) * 7.)

# %% [drill]
# Two reads of one value
# Upstream values are 2 and 4. Row 0 reads only value 0. Row 1 splits its vote equally. Predict dV.
import numpy as np
p = np.array([[1., 0.], [.5, .5]])
print(p.T @ np.array([2., 4.]))

# %%
q = np.array([[0.], [1.]])
k = np.array([[2.], [2.]])
v = np.array([[1.], [3.]])
weights = np.array([[1., 0.], [.5, .5]])
grad_out = np.array([[2.], [4.]])

# %% [answer]
def attention_vjp(q: np.ndarray, k: np.ndarray, v: np.ndarray,
                  weights: np.ndarray, grad_out: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dQ, dK and dV in that order. Transpose only the last two axes."""
    pass

# %%
from torch_judge import check
check("0135_attention_vjp_eval.py", stage="baseline")

# %%
check("0135_attention_vjp_eval.py", stage="followup")

# %%
check("0135_attention_vjp_eval.py", stage="production")
