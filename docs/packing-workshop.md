# Masking and packing workshop

Packing is a representation optimization only when the logical attention graph, target alignment, positional coordinates, and token weights match the intended objective. This track assumes independent contiguous document runs. Continuous-stream pretraining across EOS boundaries is another valid objective, not the policy tested here.

Start at [0137](../dojo/0137_pad_ragged_batch.py); all twelve workouts use NumPy and have baseline, follow-up and production verifiers. The browser catalog has a dedicated learning path under Masking and packing, reachable from the Transformer Workshop. The canonical 0134 next-token cross-entropy workout remains a prerequisite/companion.

| Workouts | Focus |
| --- | --- |
| 0137–0139 | Physical layout, first-fit, run identity, offsets and position IDs |
| 0140–0142 | Source-aligned targets, causal visibility and stable masked softmax |
| 0143–0145 | Attention VJP, segmented attention work, rotary positions |
| 0146–0148 | Assistant-only SFT, global token means, packed LM equivalence |

Invariants: no lost/reordered within-document tokens; padding never defines a scored target or visible key; valid attention rows sum to one and fully masked rows are zero; independent documents cannot influence each other; packed and independently processed losses/gradients agree when weighted by valid target count.

The varlen reference is a CPU NumPy model of segmentation, not a FlashAttention benchmark. The capstone is a minimal one-head residual language model with Q=K=V and trainable embedding/readout weights, not a full GPT. DDP is simulated with explicitly supplied per-token gradients, not a collective runtime. The exercises use adjacent-pair RoPE, not the half-split coordinate convention. For actual PyTorch kernels, verify API mask polarity and offset dtype/device against the selected implementation.
