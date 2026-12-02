# %%
# 0132 · Vocabulary-parallel cross-entropy
# The language-model head is split across tensor-parallel ranks. Each rank has
# logits for every token but only some vocabulary columns. Compute one loss per
# token without gathering the vocabulary. Use a list of tensors on one device
# to model the ranks; a CPU is sufficient.

# %%
import torch
from torch_judge import check

# %% [drill]
# A token has unnormalized weights [1, 3 | 1, 1] and label 1. Which rank owns
# the label? Predict its probability if you normalize locally, then globally.
# Which per-token quantities would you communicate between real ranks?

# %%
# Each floating shard has shape [tokens, local_vocab] with positive width.
# Columns are consecutive in list order. Targets are global int64 IDs [tokens]
# on the same device. Return unreduced negative log probabilities [tokens].
shards = [torch.tensor([[1., 3.]]).log(), torch.tensor([[1., 1.]]).log()]
targets = torch.tensor([1])
ignore_index = -100

# %% [answer]
def vocab_parallel_cross_entropy(
    shards: list[torch.Tensor], targets: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    pass

# %%
# Baseline: one or more equally wide shards. For the drill above, the global
# probability is 3/6 and the loss is log(2). Use this value to debug your sum.
check("0132_vocab_parallel_cross_entropy_eval.py", stage="baseline")

# %%
# Follow-up: widths may differ. Ignore the chosen sentinel even if it names a
# real vocabulary column. Ignored tokens have exactly zero loss and gradient.
# Compare gradients on each shard with the corresponding dense columns.
check("0132_vocab_parallel_cross_entropy_eval.py", stage="followup")

# %%
# Production: support non-contiguous inputs and zero tokens. Float16/bfloat16
# inputs return float32 losses; float32/float64 keep their dtype. Inputs are
# finite. Preserve precision when all logits have a large common offset.
# For multiple shards, keep the computation shard-local with per-token
# reductions. The verifier measures whether an operation builds all [T,V]
# entries. Reject malformed shards, targets or non-ignored IDs with ValueError.
check("0132_vocab_parallel_cross_entropy_eval.py", stage="production")
