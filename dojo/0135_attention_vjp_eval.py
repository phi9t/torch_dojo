"""Reference and staged verifiers for a masked-attention pullback."""
import numpy as np

# Drill 1: The result is 7 in both cases. A singleton softmax row is constant.
# Drill 2: dV is [4,2]. Value 0 receives 2 from the first read and 2 from the second.

def attention_vjp(q: np.ndarray, k: np.ndarray, v: np.ndarray,
                  weights: np.ndarray, grad_out: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dv = weights.swapaxes(-1, -2) @ grad_out
    dweights = grad_out @ v.swapaxes(-1, -2)
    center = (weights * dweights).sum(axis=-1, keepdims=True)
    dscores = weights * (dweights - center)
    dproducts = dscores / np.sqrt(q.shape[-1])
    dq = dproducts @ k
    dk = dproducts.swapaxes(-1, -2) @ q
    return dq, dk, dv


# %% [verifiers]
def verify_baseline_two_token_hand_trace(attention_vjp):
    q = np.array([[0.], [1.]])
    k = np.array([[2.], [2.]])
    v = np.array([[1.], [3.]])
    p = np.array([[1., 0.], [.5, .5]])
    g = np.array([[2.], [4.]])
    dq, dk, dv = attention_vjp(q, k, v, p, g)
    np.testing.assert_allclose(dq, [[0.], [0.]])
    np.testing.assert_allclose(dk, [[-2.], [2.]])
    np.testing.assert_allclose(dv, [[4.], [2.]])


def _attend(q, k, v, valid):
    probs = np.zeros((len(q), len(k)))
    for i in range(len(q)):
        keys = np.flatnonzero(valid[:i+1])
        if valid[i] and keys.size:
            logits = (k[keys] @ q[i]) / np.sqrt(q.shape[-1])
            e = np.exp(logits - max(logits))
            probs[i, keys] = e / e.sum()
    return probs, probs @ v


def verify_followup_masked_rows_and_keys(attention_vjp):
    rng = np.random.default_rng(135)
    q, k, v = (rng.normal(size=(4, 2)) for _ in range(3))
    valid = np.array([True, False, True, True])
    p, _ = _attend(q, k, v, valid)
    g = np.zeros((4, 2))
    g[1] = [11., -200.]
    for grad in attention_vjp(q, k, v, p, g):
        np.testing.assert_array_equal(grad, np.zeros_like(grad))
    g[3] = [1., -2.]
    dq, dk, dv = attention_vjp(q, k, v, p, g)
    for grad in (dq, dk, dv):
        np.testing.assert_array_equal(grad[1], [0., 0.])
    assert np.any(dq[3]) and np.any(dk[2]) and np.any(dv[0])


def verify_followup_batch_and_heads_stay_independent(attention_vjp):
    rng = np.random.default_rng(55)
    shape = (2, 3, 4)
    q, k = (rng.normal(size=(*shape, 2)) for _ in range(2))
    v, g = (rng.normal(size=(*shape, 5)) for _ in range(2))
    p = np.zeros((*shape, 4))
    for b, h in np.ndindex(shape[:2]):
        p[b,h], _ = _attend(q[b,h], k[b,h], v[b,h], np.ones(4, dtype=bool))
    grads = attention_vjp(q, k, v, p, g)
    assert tuple(z.shape for z in grads) == (q.shape, k.shape, v.shape)
    for b, h in np.ndindex(shape[:2]):
        single = attention_vjp(q[b,h], k[b,h], v[b,h], p[b,h], g[b,h])
        for all_heads, one in zip(grads, single, strict=True):
            np.testing.assert_allclose(all_heads[b,h], one, atol=1e-12)


def verify_production_directional_derivatives_for_q_k_v(attention_vjp):
    rng = np.random.default_rng(91)
    q, k = (rng.normal(size=(5, 6))[:, ::2] for _ in range(2))
    v, g = (rng.normal(size=(5, 4))[:, ::2] for _ in range(2))
    valid = np.array([False, True, True, True, True])
    p, _ = _attend(q, k, v, valid)
    before = [a.copy() for a in (q, k, v, p, g)]
    grads = attention_vjp(q, k, v, p, g)
    for index, grad in enumerate(grads):
        direction = rng.normal(size=grad.shape)
        losses = []
        for step in (1e-5, -1e-5):
            inputs = [q, k, v]
            inputs[index] = inputs[index] + step*direction
            _, output = _attend(*inputs, valid)
            losses.append(np.sum(output*g))
        np.testing.assert_allclose((grad*direction).sum(), (losses[0]-losses[1])/2e-5,
                                   atol=2e-8, rtol=2e-8)
    for old, new in zip(before, (q, k, v, p, g), strict=True):
        np.testing.assert_array_equal(old, new)


def verify_production_long_sequence(attention_vjp):
    # An identity value lookup on 96 tokens has zero score derivatives.
    # The intended method uses T×T intermediates and never constructs T Jacobians.
    n = 96
    q = np.ones((n, 2))
    k = np.ones((n, 2))
    v = np.arange(n, dtype=np.float64)[:, None]
    p = np.eye(n)
    g = np.full_like(v, 3.)
    dq, dk, dv = attention_vjp(q, k, v, p, g)
    np.testing.assert_array_equal(dq, np.zeros_like(q))
    np.testing.assert_array_equal(dk, np.zeros_like(k))
    np.testing.assert_array_equal(dv, g)


# %%
from torch_judge import evaluate
if not evaluate("0135_attention_vjp_eval.py", attention_vjp):
    raise SystemExit(1)
