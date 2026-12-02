"""Reference and staged verifiers for a tensor reverse pass."""
import numpy as np

# Drill 1: The three positions add to 5. Broadcast reused the same number three times.
# Drill 2: The gradients are 5 and 14. Each product contributes twice and the skip adds one.

def _sum_to(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    axes = tuple(i for i, size in enumerate(shape) if size == 1 and grad.shape[i] != 1)
    return grad.sum(axis=axes, keepdims=True) if axes else grad


def tensor_backward(tape: list[tuple[str, tuple[int, ...], np.ndarray]],
                    upstream: np.ndarray) -> list[np.ndarray]:
    grads = [np.zeros_like(value) for _, _, value in tape]
    grads[-1][...] = upstream
    for index in range(len(tape) - 1, -1, -1):
        op, parents, _ = tape[index]
        g = grads[index]
        if op == "input":
            continue
        if op == "sum":
            grads[parents[0]] += g
            continue
        i, j = parents
        a, b = tape[i][2], tape[j][2]
        if op == "add":
            da, db = g, g
        elif op == "mul":
            da, db = g * b, g * a
        elif op == "matmul":
            da, db = g @ b.T, a.T @ g
        else:
            raise ValueError(f"unknown operation {op}")
        grads[i] += _sum_to(da, a.shape)
        grads[j] += _sum_to(db, b.shape)
    return grads


# %% [verifiers]
def verify_baseline_repeated_parent(tensor_backward):
    x = np.array([2., 3.])
    nodes = [("input", (), x), ("mul", (0, 0), x*x), ("add", (1, 0), x*x+x)]
    got = tensor_backward(nodes, np.array([1., 2.]))
    assert isinstance(got, list) and len(got) == 3
    np.testing.assert_array_equal(got, [[5, 14], [1, 2], [1, 2]])


def verify_followup_broadcast_then_reduce(tensor_backward):
    x = np.arange(6.).reshape(2, 3)
    b = np.array([[2.], [-1.]])
    v = np.array([4., 5., 6.])
    z = x*b + v
    nodes = [("input", (), x), ("input", (), b), ("input", (), v),
             ("mul", (0, 1), x*b), ("add", (3, 2), z), ("sum", (4,), z.sum())]
    grad = tensor_backward(nodes, np.array(2.))
    np.testing.assert_array_equal(grad[0], [[4, 4, 4], [-2, -2, -2]])
    np.testing.assert_array_equal(grad[1], [[6], [24]])
    np.testing.assert_array_equal(grad[2], [4, 4, 4])
    for g, (_, _, value) in zip(grad, nodes, strict=True):
        assert np.shape(g) == np.shape(value)


def verify_followup_matmul_rectangular(tensor_backward):
    a = np.arange(6.).reshape(2, 3)
    b = np.array([[3.], [-2.], [4.]])
    g = np.array([[2.], [-1.]])
    grads = tensor_backward([("input", (), a), ("input", (), b), ("matmul", (0, 1), a@b)], g)
    np.testing.assert_array_equal(grads[0], [[6, -4, 8], [-3, 2, -4]])
    np.testing.assert_array_equal(grads[1], [[-3], [-2], [-1]])


def verify_production_directional_derivative(tensor_backward):
    rng = np.random.default_rng(133)
    x, w, b = rng.normal(size=(2, 3)), rng.normal(size=(3, 2)), rng.normal(size=2)
    g = rng.normal(size=(2, 2))
    h = x @ w + b
    nodes = [("input", (), x), ("input", (), w), ("input", (), b),
             ("matmul", (0, 1), x@w), ("add", (3, 2), h),
             ("mul", (4, 4), h*h), ("add", (4, 5), h+h*h)]
    before = [v.copy() for _, _, v in nodes] + [g.copy()]
    grads = tensor_backward(nodes, g)
    for i in range(3):
        delta = rng.normal(size=nodes[i][2].shape)
        losses = []
        for step in (1e-5, -1e-5):
            params = [x, w, b]
            params[i] = params[i] + step * delta
            z = params[0] @ params[1] + params[2]
            losses.append(np.sum((z*z + z) * g))
        np.testing.assert_allclose(np.sum(grads[i] * delta), (losses[0]-losses[1])/2e-5,
                                   atol=2e-7, rtol=2e-7)
    for old, new in zip(before, [v for _, _, v in nodes] + [g], strict=True):
        np.testing.assert_array_equal(new, old)


def verify_production_deep_tape_and_fresh_seed(tensor_backward):
    nodes = [("input", (), np.array(2.)), ("input", (), np.array(-8.)),
             ("add", (0, 0), np.array(4.))]
    nodes.extend(("add", (i-1, 0), np.array(2.*i)) for i in range(3, 1201))
    first = tensor_backward(nodes, np.array(1.))
    second = tensor_backward(nodes, np.array(0.5))
    for grads, factor in ((first, 1.), (second, 0.5)):
        assert len(grads) == len(nodes)
        assert grads[0] == 1200 * factor and grads[1] == 0 and grads[-1] == factor


# %%
from torch_judge import evaluate
if not evaluate("0133_tensor_tape_eval.py", tensor_backward):
    raise SystemExit(1)
