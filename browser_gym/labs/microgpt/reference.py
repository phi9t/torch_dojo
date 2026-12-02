"""Reference implementations of the seven MicroGPT learner checkpoints."""

import numpy as np


def next_token_pairs(tokens: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inputs = tokens[:, :-1].copy()
    targets = np.where(valid[:, :-1] & valid[:, 1:], tokens[:, 1:], -100)
    return inputs, targets


def causal_weights(scores: np.ndarray, valid: np.ndarray) -> np.ndarray:
    length = scores.shape[-1]
    allowed = (np.tri(length, dtype=bool) & valid[:, None, :, None] & valid[:, None, None, :])
    masked = np.where(allowed, scores, -np.inf)
    row_max = np.where(allowed.any(-1, keepdims=True), masked.max(-1, keepdims=True), 0.0)
    weights = np.exp(masked - row_max)
    denominator = weights.sum(-1, keepdims=True)
    return weights / np.where(denominator > 0, denominator, 1.0)


def token_loss(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    mask = targets != -100
    gradient = np.zeros_like(logits)
    if not mask.any():
        return 0.0, gradient
    z = logits[mask]
    y = targets[mask]
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    partitions = e.sum(-1)
    rows = np.arange(len(y))
    loss = (np.log(partitions) - z[rows, y]).mean()
    probabilities = e / partitions[:, None]
    probabilities[rows, y] -= 1
    gradient[mask] = probabilities / len(y)
    return float(loss), gradient


def softmax_vjp(weights: np.ndarray, upstream: np.ndarray) -> np.ndarray:
    return weights * (upstream - (weights * upstream).sum(-1, keepdims=True))


def sgd_step(params: dict, grads: dict, learning_rate: float) -> dict:
    return {name: param - learning_rate * grads[name] for name, param in params.items()}


def greedy_decode(prompt: np.ndarray, steps: int, context: int, predict) -> np.ndarray:
    result = prompt.copy()
    for _ in range(steps):
        logits = predict(result[-context:][None, :])
        result = np.append(result, np.argmax(logits[0, -1]))
    return result


def first_leak(before: np.ndarray, after: np.ndarray, changed_at: int, atol: float) -> int | None:
    difference = np.abs(before[:changed_at] - after[:changed_at])
    leaking = np.flatnonzero((difference > atol).any(axis=-1))
    return int(leaking[0]) if leaking.size else None
