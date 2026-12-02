"""Independent checkpoints for swapping one function into a working decoder."""

import traceback

import numpy as np

from browser_gym.labs.microgpt import model, reference


FIXTURE_ID = "microgpt-cycle-v1"
FUNCTIONS = {
    "shift": "next_token_pairs", "attention": "causal_weights", "loss": "token_loss",
    "backward": "softmax_vjp", "train": "sgd_step", "generate": "greedy_decode",
    "diagnose": "first_leak",
}
CHECKPOINTS = tuple(FUNCTIONS)


def _close(actual, expected, message, atol=1e-10):
    actual = np.asarray(actual)
    if actual.shape != np.shape(expected):
        raise AssertionError(f"{message}. Expected shape {np.shape(expected)}, got {actual.shape}.")
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=atol, err_msg=message)


def _shift(fn):
    for ids, valid in (
        (np.array([[0, 1, 2, 0], [2, 2, 1, 1]]), np.array([[1, 1, 1, 1], [0, 1, 0, 1]], bool)),
        (np.array([[2]]), np.array([[True]])),
        (np.array([[0, 0, 2]]), np.array([[False, False, False]])),
    ):
        inputs, targets = fn(ids.copy(), valid.copy())
        if np.asarray(inputs).dtype.kind not in "iu" or np.asarray(targets).dtype.kind not in "iu":
            raise AssertionError("Return integer IDs for both inputs and targets.")
        # Build the expected pairs by enumerating adjacent tokens.
        wanted = np.full((len(ids), ids.shape[1] - 1), -100)
        for row, mask in enumerate(valid):
            for t in range(len(mask) - 1):
                if mask[t] and mask[t + 1]:
                    wanted[row, t] = ids[row, t + 1]
        _close(inputs, ids[:, :-1], "Drop the last input token")
        _close(targets, wanted, "Predict the right neighbor only when both positions are valid")
    return {"example": "A B C A", "inputs": [0, 1, 2], "targets": [1, 2, 0]}


def _attention(fn):
    rng = np.random.default_rng(17)
    scores = rng.normal(size=(2, 2, 4, 4)) * 5 + 1000
    valid = np.array([[True, False, True, True], [False] * 4])
    weights = fn(scores.copy(), valid.copy())
    expected = np.zeros_like(scores)
    for batch, mask in enumerate(valid):
        for t in np.flatnonzero(mask):
            keys = np.flatnonzero(mask[:t + 1])
            for head, row in enumerate(scores[batch, :, t]):
                values = np.exp(row[keys] - row[keys].max())
                expected[batch, head, t, keys] = values / values.sum()
    _close(weights, expected, "Rows normalize over valid past and present keys. Empty rows stay zero")
    return {"query": 2, "visible_keys": [0, 2], "second_example_is_all_padding": True}


def _loss(fn):
    logits = np.array([[[1000., 1000., 1000.], [8., 2., 1.]], [[-3., 9., 0.], [1000., -1000., 0.]]])
    targets = np.array([[2, -100], [1, 1]])
    loss, grad = fn(logits.copy(), targets.copy())
    expected = 0.0
    expected_grad = np.zeros_like(logits)
    for b, t in zip(*np.nonzero(targets != -100)):
        row = logits[b, t]
        log_z = np.logaddexp.reduce(row)
        expected += log_z - row[targets[b, t]]
        expected_grad[b, t] = np.exp(row - log_z)
        expected_grad[b, t, targets[b, t]] -= 1
    _close(loss, expected / 3, "Average negative log probability over exactly three valid tokens")
    _close(grad, expected_grad / 3, "Differentiate the valid-token mean, including its denominator")
    empty_loss, empty_grad = fn(logits.copy(), np.full_like(targets, -100))
    _close(empty_loss, 0, "An all-ignored batch has zero loss")
    _close(empty_grad, np.zeros_like(logits), "Ignored tokens have zero gradient")
    return {"valid_tokens": 3, "extreme_wrong_target_loss": 2000, "mean_loss": float(loss)}


def _backward(fn):
    scores = np.random.default_rng(21).normal(size=(2, 2, 4, 4))
    valid = np.array([[1, 1, 1, 1], [0, 1, 1, 0]], bool)
    weights = reference.causal_weights(scores, valid)
    rng = np.random.default_rng(22)
    upstream = rng.normal(size=weights.shape)
    grad = fn(weights.copy(), upstream.copy())
    # Compare to the explicit Jacobian on a tiny row, including all masked rows.
    expected = np.empty_like(weights)
    for idx in np.ndindex(weights.shape[:-1]):
        row = weights[idx]
        expected[idx] = (np.diag(row) - np.outer(row, row)) @ upstream[idx]
    _close(grad, expected, "Contract the softmax Jacobian separately on each row")
    direction = rng.normal(size=scores.shape)
    eps = 1e-5
    plus = reference.causal_weights(scores + eps * direction, valid)
    minus = reference.causal_weights(scores - eps * direction, valid)
    numerical = ((plus - minus) * upstream).sum() / (2 * eps)
    analytic = (grad * direction).sum()
    _close(analytic, numerical, "The directional derivative must match a fresh forward pass", atol=1e-7)
    return {"directional_derivative": float(numerical), "analytic": float(analytic)}


def _train(fn):
    params = model.init_params(seed=5, width=8)
    tokens, targets = reference.next_token_pairs(model.cycle_batch(), np.ones((4, 7), bool))
    valid = np.ones_like(tokens, bool)
    logits, cache = model.forward(tokens, valid, params, reference.causal_weights)
    loss, dlogits = reference.token_loss(logits, targets)
    grads = model.backward(dlogits, cache, params, reference.softmax_vjp)
    for lr in (0.0, 0.015):
        given = {key: value.copy() for key, value in params.items()}
        grad_copy = {key: value.copy() for key, value in grads.items()}
        updated = fn(given, grad_copy, lr)
        if set(updated) != set(params):
            raise AssertionError("Return every parameter block, including the shared embedding.")
        for key, value in updated.items():
            _close(value, params[key] - lr * grads[key], f"Check the update to {key}")
            _close(given[key], params[key], f"Keep the incoming {key} unchanged")
            _close(grad_copy[key], grads[key], f"Keep the gradient for {key} unchanged")
            if np.shares_memory(value, given[key]):
                raise AssertionError(f"Return a fresh array for {key}, including at zero learning rate.")
    after, _ = model.forward(tokens, valid, updated, reference.causal_weights)
    next_loss, _ = reference.token_loss(after, targets)
    return {"loss_before": loss, "loss_after": next_loss, "updated_blocks": len(updated)}


def _generate(fn):
    prompt = np.array([3, 1, 2, 0])
    original = prompt.copy()
    seen = []

    def predict(ids):
        if ids.ndim != 2 or ids.shape[0] != 1 or not 1 <= ids.shape[1] <= 3:
            raise AssertionError("The decoder takes [1,T] with 1 ≤ T ≤ context.")
        seen.append(ids[0].tolist())
        # Every row has two winners, chosen from the sum of its visible prefix.
        base = np.cumsum(ids, axis=1) % 3
        return np.eye(4)[base] + np.eye(4)[base + 1]

    for steps, answer in ((0, [3, 1, 2, 0]), (4, [3, 1, 2, 0, 0, 2, 2, 1])):
        seen.clear()
        generated = fn(prompt, steps, 3, predict)
        if np.asarray(generated).dtype.kind not in "iu":
            raise AssertionError("Return integer token IDs.")
        _close(generated, answer, "Append the final row's lowest-index maximizer")
        _close(prompt, original, "Keep the input prompt unchanged")
        if seen != [answer[max(0, i - 3):i] for i in range(len(prompt), len(answer))]:
            raise AssertionError("Recompute the cropped prefix once for each new token.")
    return {"new_tokens": 4, "window_history": seen, "generated": np.asarray(generated).tolist()}


def _diagnose(fn):
    before = np.zeros((5, 3))
    after = before.copy()
    after[0, 0], after[2, 1], after[3, 1] = 0.01, -0.6, 0.9
    for boundary, tolerance, correct in ((3, 0.1, 2), (2, 0.1, None), (4, 0.01, 2), (0, 0, None)):
        index = fn(before.copy(), after.copy(), boundary, tolerance)
        is_position = isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
        if (index is not None and not is_position) or index != correct:
            raise AssertionError(f"For changed_at={boundary} and atol={tolerance}, expected {correct}, got {index}.")
    # Reproduce a causal leak by letting every position attend to the future.
    def unmasked(scores, valid):
        e = np.exp(scores - scores.max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    params = model.init_params()
    ids = np.array([[1, 0, 2, 0]])
    mutated = ids.copy()
    mutated[0, -1] = 1
    mask = np.ones_like(ids, bool)
    for attention, first in ((reference.causal_weights, None), (unmasked, 0)):
        logits, _ = model.forward(ids, mask, params, attention)
        changed, _ = model.forward(mutated, mask, params, attention)
        found = fn(logits[0].copy(), changed[0].copy(), 3, 1e-9)
        if found != first:
            raise AssertionError(f"The decoder suffix probe expected earliest leak {first}, got {found}.")
    return {"changed_token": 3, "causal_first_leak": None, "unmasked_first_leak": 0}


_CHECKS = {
    "shift": _shift, "attention": _attention, "loss": _loss, "backward": _backward,
    "train": _train, "generate": _generate, "diagnose": _diagnose,
}


def run_checkpoint(name, candidate, reference_overrides=None):
    function = FUNCTIONS[name]
    overrides = sorted(set(reference_overrides or ()))
    unknown = set(overrides) - set(FUNCTIONS.values())
    if unknown:
        raise ValueError(f"Unknown reference override: {sorted(unknown)}")
    assisted = function in overrides
    # Only the chosen hook can be substituted on an independent check. An
    # override left in the answer for another stage never participates here.
    used_overrides = [function] if assisted else []
    substitutions = [{"function": func, "checkpoint": name, "independent_credit": False}
                     for func in used_overrides]
    evidence = {}
    check = {"name": f"checkpoint_{name}"}
    try:
        impl = getattr(reference, function) if assisted else candidate.get(function)
        if not callable(impl):
            raise AssertionError(f"Define {function} in your answer.")
        evidence = _CHECKS[name](impl)
        check.update(status="passed", evidence=evidence)
    except Exception as exc:
        check.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                     traceback=traceback.format_exc(limit=6))
    return {
        "checkpoint": name, "status": check["status"], "checks": [check], "fixture_id": FIXTURE_ID,
        "reference_overrides": used_overrides, "substitutions": substitutions, "evidence": evidence,
        "owned_checkpoint_passed": check["status"] == "passed" and not assisted,
    }
