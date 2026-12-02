"""Reference and checks for packed next-token cross-entropy."""
import numpy as np

# Drill 1: Positions 0 and 2 lead to a token in the same document.
# Drill 2: Each token has equal weight. (1+2+3+6)/4 is 3.

def next_token_loss(logits: np.ndarray, tokens: np.ndarray,
                    document_ids: np.ndarray) -> tuple[float, np.ndarray]:
    if logits.ndim != 3 or logits.shape[-1] < 1 or logits.dtype != np.float64:
        raise ValueError("expected float64 logits [B,T,V] with V >= 1")
    if any(a.shape != logits.shape[:2] or a.dtype.kind not in "iu"
           for a in (tokens, document_ids)):
        raise ValueError("token and document IDs must be integer [B,T]")
    eligible = (document_ids[:, :-1] >= 0) & (document_ids[:, :-1] == document_ids[:, 1:])
    batch, time = np.nonzero(eligible)
    grad = np.zeros_like(logits)
    if not len(time):
        return 0., grad
    labels = tokens[batch, time + 1]
    if np.any(labels < 0) or np.any(labels >= logits.shape[-1]):
        raise ValueError("scored target is outside vocabulary")
    rows = logits[batch, time]
    centered = rows - rows.max(axis=-1, keepdims=True)
    exp = np.exp(centered)
    sums = exp.sum(axis=-1, keepdims=True)
    row_ids = np.arange(len(labels))
    loss = (np.log(sums[:, 0]) - centered[row_ids, labels]).mean()
    drows = exp / sums
    drows[row_ids, labels] -= 1.
    grad[batch, time] = drows / len(labels)
    return float(loss), grad


# %% [verifiers]
def verify_baseline_predict_the_next_token(next_token_loss):
    z = np.array([[[0., np.log(3.)], [8., -8.]]])
    t = np.array([[0, 1]])
    loss, grad = next_token_loss(z, t, np.zeros_like(t))
    np.testing.assert_allclose(loss, -np.log(0.75))
    np.testing.assert_allclose(grad, [[[0.25, -0.25], [0., 0.]]])


def verify_followup_boundaries_and_uneven_counts(next_token_loss):
    ids = np.array([[1, 0, 1, 0, -99], [0, 1, 0, 1, 1]])
    docs = np.array([[0, 0, 8, 8, -1], [3, 3, 3, 3, 3]])
    z = np.array([[[1., -1.], [4., 1.], [-1., 3.], [0., 1.], [-3., 6.]],
                  [[2., 1.], [2., -1.], [0., 0.], [3., -3.], [1., 2.]]])
    pairs = [(0, 0, 0), (0, 2, 0), (1, 0, 1), (1, 1, 0), (1, 2, 1), (1, 3, 1)]
    expected = np.zeros_like(z)
    losses = []
    for b, t, target in pairs:
        row = z[b, t]
        losses.append(np.logaddexp(row[0], row[1]) - row[target])
        expected[b, t] = np.exp(row)/np.exp(row).sum()
        expected[b, t, target] -= 1.
    loss, grad = next_token_loss(z, ids, docs)
    np.testing.assert_allclose(loss, np.mean(losses))
    np.testing.assert_allclose(grad, expected / len(pairs))


def verify_followup_empty_or_no_adjacent_pair(next_token_loss):
    for docs in (np.array([[-1, -1, -1]]), np.array([[4, 5, 6]]),
                 np.empty((2, 0), dtype=int), np.array([[3]])):
        z = np.zeros((*docs.shape, 2))
        loss, grad = next_token_loss(z, np.full_like(docs, -100), docs)
        assert loss == 0 and grad.shape == z.shape and np.all(grad == 0)


def verify_production_large_row_shifts(next_token_loss):
    z = np.array([[[-1000., 1000.], [1., 2.], [3., 1.]]])
    t = np.array([[1, 0, 1]])
    docs = np.zeros_like(t)
    z0, t0, docs0 = z.copy(), t.copy(), docs.copy()
    loss, grad = next_token_loss(z, t, docs)
    np.testing.assert_allclose(loss, (2000 + np.log1p(np.exp(-1))) / 2)
    shifted_l, shifted_g = next_token_loss(z + np.array([[[1500.], [-3000.], [7.]]]), t, docs)
    np.testing.assert_allclose(loss, shifted_l)
    np.testing.assert_allclose(grad, shifted_g)
    np.testing.assert_allclose(grad.sum(axis=-1), 0., atol=1e-13)
    for new, old in ((z,z0), (t,t0), (docs,docs0)):
        np.testing.assert_array_equal(new, old)


def verify_production_gradient_matches_direction(next_token_loss):
    rng = np.random.default_rng(134)
    z = rng.normal(size=(2, 5, 4))
    direction = rng.normal(size=z.shape)
    t = rng.integers(0, 4, size=(2, 5))
    docs = np.array([[0, 0, 0, 1, 1], [0, 0, -1, -1, -1]])
    _, grad = next_token_loss(z, t, docs)
    plus = next_token_loss(z + 1e-5*direction, t, docs)[0]
    minus = next_token_loss(z - 1e-5*direction, t, docs)[0]
    np.testing.assert_allclose((plus-minus)/2e-5, (grad*direction).sum(), atol=2e-8)


def verify_production_reject_bad_shapes_and_targets(next_token_loss):
    z = np.zeros((1, 2, 3))
    t = np.array([[0, 1]])
    docs = np.zeros_like(t)
    for args in ((z, np.array([[0, -1]]), docs), (z, np.array([[0, 3]]), docs),
                 (z, t[0], docs), (z, t, docs.astype(float)), (z.astype(int), t, docs),
                 (z[..., :0], t, docs)):
        try:
            next_token_loss(*args)
        except ValueError:
            continue
        raise AssertionError("expected ValueError for invalid shapes, dtype or scored target")


# %%
from torch_judge import evaluate
if not evaluate("0134_next_token_loss_eval.py", next_token_loss):
    raise SystemExit(1)
