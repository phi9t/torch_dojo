# %%
# 0034 · Speculative acceptance and residual sampling
# This exercise handles one drafted block; no extra target-model token.

# %%
import torch

# %%
# Baseline: target_probs and draft_probs are [K,V] probability rows;
# draft_tokens is [K]. For each proposed token t, accept with probability
# min(1, p[t]/q[t]); stop at the first rejection. Return accepted tokens
# followed by ONE replacement from normalize(max(p-q,0)). Predict the
# acceptance probability when p[t]=.3, q[t]=.6.
print("acceptance chance:", .3 / .6)

# %% [answer]
def speculative_decode(target_probs, draft_probs, draft_tokens):
    pass

# %%
from torch_judge import check
check("0034_speculative_decoding_eval.py", stage="baseline")

# %%
# Follow-up: if p=q, every draft token is accepted. K=0 returns [].
# Suppose p=[.125,.25,.375,.25], q=[.5,.25,.125,.125] and the proposal
# is token 0. Predict its acceptance chance, then the conditional probability
# of each replacement. Which tokens could sampling from p incorrectly emit?
check("0034_speculative_decoding_eval.py", stage="followup")

# %%
# Production: accept signed integer token tensors, including int8 IDs for a
# large vocabulary. Reject malformed shape, token IDs, negative/nonfinite values,
# or a draft token with q[t]=0. Check each row's mass before drawing randomness.
# Allow a mass error up to max(1e-6, dtype epsilon / 2) from storing probabilities,
# then normalize accepted rows before computing ratios and residuals. A float16
# input can use float32 working arithmetic. Seeded torch RNG must replay outcomes;
# leave the input tensors unchanged.
# Iterating K rows is natural; use only O(V) working memory per rejection.
check("0034_speculative_decoding_eval.py", stage="production")
