"""Reference and staged verifiers for assembling a pre-norm decoder block."""
import numpy as np

# Drill 1: The output is [2, -3]. The residual stream carries the input forward.
# Drill 2: The output is 9. Both the input to the second branch and its skip connection use 6.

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


def decoder_block(x: np.ndarray, params: dict[str, np.ndarray], heads: int) -> np.ndarray:
    norm = rms_norm(x, params["g1"])
    q = norm @ params["Wq"]
    k = norm @ params["Wk"]
    v = norm @ params["Wv"]
    h = x + causal_mix(q, k, v, heads) @ params["Wo"]
    hidden = rms_norm(h, params["g2"]) @ params["Wup"]
    return h + np.maximum(hidden, 0.) @ params["Wdown"]


# %% [verifiers]
def _weights(rng, width, hidden):
    params = {name: rng.normal(scale=.35, size=(width, width))
              for name in ("Wq", "Wk", "Wv", "Wo")}
    params["Wup"] = rng.normal(scale=.35, size=(width, hidden))
    params["Wdown"] = rng.normal(scale=.35, size=(hidden, width))
    for gain in ("g1", "g2"):
        params[gain] = rng.uniform(.4, 1.2, size=width)
    return params


def _one_sequence(x, p, heads):
    # Treat each query's visible prefix as a short independent softmax.
    # This oracle never constructs the triangular mask used by causal_mix.
    rows, width = x.shape
    per_head = width // heads
    unit = x / np.sqrt((x*x).sum(-1, keepdims=True)/width + 1e-5) * p["g1"]
    q, k, v = (unit @ p[name] for name in ("Wq", "Wk", "Wv"))
    context = np.empty_like(x)
    for t in range(rows):
        for i in range(heads):
            channels = slice(i*per_head, (i+1)*per_head)
            scores = (k[:t+1, channels] @ q[t, channels]) / np.sqrt(per_head)
            probs = np.exp(scores - max(scores))
            context[t, channels] = (probs/probs.sum()) @ v[:t+1, channels]
    h = x + context @ p["Wo"]
    z = h / np.sqrt((h*h).sum(-1, keepdims=True)/width + 1e-5) * p["g2"]
    wide = z @ p["Wup"]
    return h + np.where(wide > 0, wide, 0) @ p["Wdown"]


def verify_baseline_residuals_survive_zero_branches(decoder_block):
    rng = np.random.default_rng(136)
    x = rng.normal(size=(1, 3, 4))
    p = _weights(rng, 4, 7)
    p["Wo"][:] = 0.
    p["Wdown"][:] = 0.
    np.testing.assert_array_equal(decoder_block(x, p, 1), x)


def verify_baseline_one_token_two_residuals(decoder_block):
    x = np.array([[[-3., 4.]]])
    p = {name: np.eye(2) for name in ("Wq", "Wk", "Wv", "Wo", "Wup", "Wdown")}
    p.update(g1=np.array([2., .5]), g2=np.array([.5, 2.]))
    h = x + x*p["g1"]/np.sqrt(12.5 + 1e-5)
    expected = h.copy()
    expected[0,0,1] += 2*h[0,0,1] / np.sqrt((h*h).mean() + 1e-5)
    np.testing.assert_allclose(decoder_block(x, p, 1), expected, atol=1e-12)


def verify_followup_independent_heads_and_examples(decoder_block):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(2, 5, 6))
    p = _weights(rng, 6, 9)
    for heads in (1, 2, 3):
        expected = np.stack([_one_sequence(seq, p, heads) for seq in x])
        np.testing.assert_allclose(decoder_block(x, p, heads), expected, atol=1e-10)


def verify_followup_future_tokens_stay_hidden(decoder_block):
    rng = np.random.default_rng(12)
    x = rng.normal(size=(2, 6, 4))
    p = _weights(rng, 4, 5)
    before = decoder_block(x, p, 2)
    x[0, 3:] = rng.normal(size=(3, 4))*8.
    after = decoder_block(x, p, 2)
    np.testing.assert_allclose(after[0, :3], before[0, :3], atol=1e-12)
    np.testing.assert_allclose(after[1], before[1], atol=1e-12)


def verify_production_two_blocks_preserve_prefixes(decoder_block):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(2, 10, 12))[:, ::2, ::2]
    first, second = (_weights(rng, 6, 8) for _ in range(2))
    saved_x = x.copy()
    saved_params = [{key: value.copy() for key, value in p.items()} for p in (first, second)]
    expected = np.stack([_one_sequence(_one_sequence(seq, first, 2), second, 2) for seq in x])
    for length in (5, 1, 3, 0):
        h = decoder_block(x[:, :length], first, 2)
        got = decoder_block(h, second, 2)
        np.testing.assert_allclose(got, expected[:, :length], atol=1e-10)
    np.testing.assert_array_equal(x, saved_x)
    for p, saved in zip((first, second), saved_params, strict=True):
        for key in p:
            np.testing.assert_array_equal(p[key], saved[key])


# %%
from torch_judge import evaluate
if not evaluate("0136_decoder_block_eval.py", decoder_block):
    raise SystemExit(1)
