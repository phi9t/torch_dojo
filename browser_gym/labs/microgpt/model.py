"""A one-block, two-head autoregressive decoder in float64 NumPy.

The two residual branches use pre-RMSNorm. The vocabulary matrix serves as both
the lookup table and the output head. Every parameter gradient is explicit.
The checkpoint functions are passed in so a single learner implementation can
replace one operation without changing the rest of the model.
"""

import numpy as np


def init_params(seed=4, vocab=3, context=6, width=12):
    rng = np.random.default_rng(seed)

    def weights(rows, cols):
        return rng.normal(size=(rows, cols)) / np.sqrt(rows)

    return {
        "embedding": rng.normal(0, 0.18, (vocab, width)),
        "position": rng.normal(0, 0.08, (context, width)),
        "attention_gain": np.ones(width),
        "q": weights(width, width), "k": weights(width, width),
        "v": weights(width, width), "out": weights(width, width),
        "ffn_gain": np.ones(width),
        "expand": weights(width, 2 * width), "contract": weights(2 * width, width),
        "final_gain": np.ones(width),
    }


def _rms(x, gain):
    inverse_rms = 1.0 / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-5)
    unit = x * inverse_rms
    return unit * gain, (unit, inverse_rms)


def _rms_backward(grad, gain, cache):
    unit, inverse_rms = cache
    weighted = grad * gain
    grad_x = inverse_rms * (weighted - unit * (weighted * unit).mean(-1, keepdims=True))
    return grad_x, (grad * unit).sum(axis=(0, 1))


def _split_heads(x, heads):
    batch, length, width = x.shape
    return x.reshape(batch, length, heads, width // heads).transpose(0, 2, 1, 3)


def _join_heads(x):
    batch, heads, length, head_dim = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, length, heads * head_dim)


def _weight_grad(x, grad):
    return x.reshape(-1, x.shape[-1]).T @ grad.reshape(-1, grad.shape[-1])


def forward(tokens, valid, params, causal_weights, heads=2):
    x = params["embedding"][tokens] + params["position"][:tokens.shape[1]]
    a, att_norm = _rms(x, params["attention_gain"])
    q, k, v = (_split_heads(a @ params[key], heads) for key in ("q", "k", "v"))
    scores = (q @ k.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    prob = causal_weights(scores, valid)
    mix = _join_heads(prob @ v)
    residual = x + mix @ params["out"]
    f, ffn_norm = _rms(residual, params["ffn_gain"])
    hidden = np.maximum(0, f @ params["expand"])
    h, final_norm = _rms(residual + hidden @ params["contract"], params["final_gain"])
    logits = h @ params["embedding"].T
    cache = (tokens, a, att_norm, q, k, v, prob, mix, f, ffn_norm, hidden, h, final_norm)
    return logits, cache


def backward(dlogits, cache, params, softmax_vjp):
    tokens, a, att_norm, q, k, v, prob, mix, f, ffn_norm, hidden, h, final_norm = cache
    grads = {}
    grads["embedding"] = _weight_grad(dlogits, h)
    dh = dlogits @ params["embedding"]
    dr, grads["final_gain"] = _rms_backward(dh, params["final_gain"], final_norm)

    grads["contract"] = _weight_grad(hidden, dr)
    dhidden = (dr @ params["contract"].T) * (hidden > 0)
    grads["expand"] = _weight_grad(f, dhidden)
    dbranch, grads["ffn_gain"] = _rms_backward(dhidden @ params["expand"].T,
                                                params["ffn_gain"], ffn_norm)
    dr = dr + dbranch

    grads["out"] = _weight_grad(mix, dr)
    dmix = _split_heads(dr @ params["out"].T, q.shape[1])
    dv = prob.swapaxes(-1, -2) @ dmix
    ds = softmax_vjp(prob, dmix @ v.swapaxes(-1, -2)) / np.sqrt(q.shape[-1])
    dq = ds @ k
    dk = ds.swapaxes(-1, -2) @ q
    da = np.zeros_like(a)
    for key, grad in (("q", dq), ("k", dk), ("v", dv)):
        grad = _join_heads(grad)
        grads[key] = _weight_grad(a, grad)
        da += grad @ params[key].T
    dx, grads["attention_gain"] = _rms_backward(da, params["attention_gain"], att_norm)
    dx = dx + dr
    grads["position"] = np.zeros_like(params["position"])
    grads["position"][:tokens.shape[1]] = dx.sum(axis=0)
    # The shared embedding already has its output-head gradient. Repeated IDs add here.
    np.add.at(grads["embedding"], tokens, dx)
    return grads


def cycle_batch():
    """All start phases of A B A C. Predicting after A requires the earlier context."""
    cycle = np.array([0, 1, 0, 2])
    return np.stack([cycle[(start + np.arange(7)) % len(cycle)] for start in range(4)])


def experiment(hooks, steps=80, learning_rate=0.06, seed=4, prompt=(1, 0), new_tokens=8):
    """Train from one reproducible initialization and generate greedily from prompt."""
    if not 0 <= steps <= 1000 or not 0 <= new_tokens <= 100:
        raise ValueError("choose 0–1000 updates and 0–100 new tokens")
    if not np.isfinite(learning_rate) or learning_rate < 0:
        raise ValueError("learning_rate must be finite and nonnegative")
    prefix = np.asarray(prompt)
    if prefix.ndim != 1 or not prefix.size or prefix.dtype.kind not in "iu" or ((prefix < 0) | (prefix > 2)).any():
        raise ValueError("prompt must be a nonempty sequence of IDs from 0 to 2")
    batch = cycle_batch()
    tokens, targets = hooks["next_token_pairs"](batch, np.ones_like(batch, dtype=bool))
    valid = np.ones_like(tokens, dtype=bool)
    params = init_params(seed)
    losses = []
    probe_history = []
    probe_ids = np.array([[1, 0], [2, 0]])

    def predict(ids):
        return forward(ids, np.ones_like(ids, dtype=bool), params, hooks["causal_weights"])[0]

    for step in range(steps + 1):
        logits, cache = forward(tokens, valid, params, hooks["causal_weights"])
        loss, grad = hooks["token_loss"](logits, targets)
        losses.append(float(loss))
        # Both prompts end in A, so the decoder needs context to tell them apart.
        probe_logits = predict(probe_ids)[:, -1]
        probe_exp = np.exp(probe_logits - probe_logits.max(-1, keepdims=True))
        probabilities = probe_exp / probe_exp.sum(-1, keepdims=True)
        if not np.isfinite(loss) or not np.all(np.isfinite(probabilities)):
            raise ValueError(f"Non-finite loss or prediction at update {step}.")
        probe_history.append(probabilities.tolist())
        if step < steps:
            gradients = backward(grad, cache, params, hooks["softmax_vjp"])
            params = hooks["sgd_step"](params, gradients, learning_rate)

    generated = hooks["greedy_decode"](prefix, new_tokens, params["position"].shape[0], predict)
    return {"losses": losses, "ids": generated, "params": params, "probe_history": probe_history}
