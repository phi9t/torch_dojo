# %%
# 0136 · Assemble a pre-norm decoder block
# Goal: Turn token states X[B,T,D] into their next representation. The
# supplied helpers handle RMS normalization and multi-head causal mixing.
# Your job is to wire the two residual branches with NumPy.
#
# Baseline — Normalize X with gain g1. Project this state into queries,
# keys and values with Wq, Wk and Wv. Pass the three projections and
# heads to causal_mix, then project with Wo and add X. Call the result H.
# Normalize H with g2. Apply Wup, ReLU and Wdown, then add H and return.
# Gains `g1` and `g2` have shape [D]. Wq, Wk, Wv and Wo are [D,D].
# Wup is [D,F] and Wdown is [F,D]. The norm uses epsilon 1e-5.
# Predict: Set Wo and Wdown to zero. What reaches the next block?
#
# Follow-up — Split D channels across heads. Include every diagonal
# attention entry. A suffix change may only affect the changed position
# and positions to its right. Each batch item has its own sequence.
#
# Production — Stack two blocks and compare prefix activations with a full
# pass. Accept a strided input or a zero-length sequence. Preserve X and
# the parameters. D and heads are positive, heads divides D, and inputs
# are finite float64. The block has no dropout and no biases.
#

# %%
import numpy as np

# %% [drill]
# The untouched highway
# Predict the output when both branches emit zeros.
import numpy as np
x = np.array([2., -3.])
print(x + np.zeros_like(x) + np.zeros_like(x))

# %% [drill]
# One token receives two updates
# The attention branch adds 2. The feed-forward branch returns half the updated residual. Where does 4 end up?
x = 4.
h = x + 2.
print(h + .5*h)

# %%
x = np.array([[[1., 0.], [0., 1.]]])
params = {name: np.eye(2) for name in ("Wq", "Wk", "Wv", "Wo", "Wup", "Wdown")}
params.update(g1=np.ones(2), g2=np.ones(2))
heads = 1

# %% [answer]
def decoder_block(x: np.ndarray, params: dict[str, np.ndarray], heads: int) -> np.ndarray:
    """Use rms_norm and causal_mix to assemble one bias-free decoder block."""
    pass

# %% [setup]
def rms_norm(x, gain):
    return x * gain / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def causal_mix(q, k, v, heads):
    """Split projected channels into heads, attend within each prefix, and rejoin."""
    batch, time, width = q.shape
    if time == 0:
        return np.zeros_like(q)
    per_head = width // heads

    def split(x):
        return x.reshape(batch, time, heads, per_head).transpose(0, 2, 1, 3)

    qh, kh, vh = split(q), split(k), split(v)
    scores = (qh @ kh.swapaxes(-1, -2)) / np.sqrt(per_head)
    visible = np.arange(time)[:, None] >= np.arange(time)[None, :]
    scores = np.where(visible, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    mixed = (weights / weights.sum(axis=-1, keepdims=True)) @ vh
    return mixed.transpose(0, 2, 1, 3).reshape(batch, time, width)

# %%
from torch_judge import check
check("0136_decoder_block_eval.py", stage="baseline")

# %%
check("0136_decoder_block_eval.py", stage="followup")

# %%
check("0136_decoder_block_eval.py", stage="production")
