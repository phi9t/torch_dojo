# %%
# microgpt · Teach a tiny decoder a repeating pattern
# Goal: Continue the cycle A B A C. After A, the answer depends on what came before it. Open Explore and run the working decoder to see its guesses before and after training. Then choose one checkpoint and replace just that function in the answer cell.
# Why: The same one-block Transformer runs throughout: token and position embeddings, two causal attention heads, a ReLU feedforward layer, pre-RMSNorm residuals and a tied vocabulary head. After an Explore run, inspect `_microgpt_run["losses"]` or `_microgpt_run["params"]["embedding"]` in Scratch. Every parameter has a hand-written NumPy backward pass. IDs 0, 1, 2 mean A, B, C.
#
# Shift — `next_token_pairs(tokens, valid)` takes integer IDs and boolean validity, both $[B,L]$ with $L \ge 1$. Return inputs and targets of shape $[B,L-1]$. Keep every input ID; replace a target with `-100` if either endpoint of the pair is invalid.
# Predict: In A B A C, which three tokens become targets? Which two targets disappear if the second A is padding?
#
# Attention — `causal_weights(scores, valid)` turns finite float64 scores $[B,H,T,T]$ ($T \ge 1$) into attention probabilities. Query i can see valid keys through i, inclusive, only if i is valid. Use a stable row softmax. An empty row contains zeros.
# Predict: If all scores are equal, can token 2 attend equally to keys 0 and 2 when key 1 is padding?
#
# Loss — `token_loss(logits, targets)` returns (mean negative log likelihood, gradient w.r.t. logits). Logits are float64 $[B,T,V]$; integer targets $[B,T]$ are valid IDs or `-100`. Average over supervised tokens. For zero supervised tokens, return zero loss and a zero gradient.
# Watch out: Subtract a per-row maximum and use the log normalizer directly. The true class can be 2000 logit units below the winner.
#
# Backward — `softmax_vjp(weights, upstream)` returns the score gradient given attention probabilities and their incoming gradient. Work on the final axis. Masked entries and entirely masked rows get zero gradient. Use elementwise operations and one reduction per row.
# Predict: Adding a constant to every score leaves a softmax row unchanged. What must the score gradients sum to?
#
# Train — `sgd_step(params, grads, learning_rate)` applies one simultaneous SGD update. Return a dictionary with a fresh array for every parameter (also at a zero rate) and preserve both input dictionaries. The embedding gradient already includes the input lookup and output projection contributions.
# Why: The checker runs your update on real gradients from the decoder, then evaluates the same tokens again.
#
# Generate — `greedy_decode(prompt, steps, context, predict)` returns a new 1-D integer sequence consisting of the nonempty prompt plus exactly `steps` greedy IDs. Call `predict` once per step with the last `context` tokens as $[1,T]$. Read the final vocabulary row of its $[1,T,V]$ logits, breaking ties at the lowest ID.
# Watch out: Keep the whole returned sequence while cropping only the input to the next prediction. Zero steps needs zero decoder calls.
#
# Diagnose — `first_leak(before, after, changed_at, atol)` compares float64 logits $[T,V]$ for two runs whose inputs first differ at `changed_at`. Return the earliest position strictly before that index where any absolute logit difference exceeds `atol`, or `None` if the prefix agrees.
# Why: A future-token perturbation is a behavioral test for causality. The checker runs it on the real decoder and on one with its causal mask removed.

# %% [drill]
# What comes after A?
# Both prefixes end in the same letter. Predict the next token for each in the repeating cycle A B A C.
cycle = "ABAC" * 3
for prefix in ("BA", "CA"):
    print(prefix, "→", cycle[cycle.index(prefix) + len(prefix)])

# %% [drill]
# Which target gets an update?
# With a two-token vocabulary and equal logits, predict the gradient on a valid B target and on padding.
import numpy as np
p = np.array([0.5, 0.5])
print("B", p - np.array([0, 1]))
print("padding", np.zeros_like(p))

# %% [drill]
# Can the first token see the edit?
# Three tokens have scalar values 1, 2, 3. Change the final value to 30. Predict the first output of uniform full and causal attention.
for values in ([1, 2, 3], [1, 2, 30]):
    print("full", sum(values) / len(values), "causal", values[0])
