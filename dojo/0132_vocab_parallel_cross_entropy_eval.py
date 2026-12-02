"""Reference and staged verifiers for vocabulary-parallel cross-entropy."""
# %%
import math
import torch
import torch.nn.functional as F


# %%
def vocab_parallel_cross_entropy(
    shards: list[torch.Tensor], targets: torch.Tensor, ignore_index: int = -100
) -> torch.Tensor:
    if not shards or targets.ndim != 1 or targets.dtype != torch.int64:
        raise ValueError("expected a nonempty shard list and int64 targets [T]")
    dtype = shards[0].dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("expected floating logits")
    for shard in shards:
        if (shard.ndim != 2 or shard.shape[0] != targets.numel() or shard.shape[1] == 0
                or shard.device != targets.device or shard.dtype != dtype):
            raise ValueError("expected matching [T, local_vocab] shards with positive widths")
    valid = targets != ignore_index
    vocab_size = sum(shard.shape[1] for shard in shards)
    if (valid & ((targets < 0) | (targets >= vocab_size))).any():
        raise ValueError("target outside the vocabulary")

    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    # A MAX all-reduce supplies a shared shift. Its derivative cancels.
    row_max = shards[0].detach().amax(dim=1)
    for shard in shards[1:]:
        row_max = torch.maximum(row_max, shard.detach().amax(dim=1))
    row_max = row_max.to(work_dtype)
    mass = torch.zeros_like(row_max)
    target_logit = torch.zeros_like(row_max)
    start = 0
    for shard in shards:
        width = shard.shape[1]
        shifted = shard.to(work_dtype) - row_max[:, None]
        mass = mass + shifted.exp().sum(dim=1)
        owns = valid & (targets >= start) & (targets < start + width)
        local_ids = (targets - start).clamp(0, width - 1)
        selected = shifted.gather(1, local_ids[:, None]).squeeze(1)
        target_logit = target_logit + torch.where(owns, selected, 0.)
        start += width
    # Both sums above correspond to SUM all-reduces of [T] values.
    return torch.where(valid, mass.log() - target_logit, 0.)


# %% [verifiers]
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


def _dense(shards, targets, ignore_index=-100):
    logits = torch.cat(shards, dim=1)
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(logits, targets, reduction="none", ignore_index=ignore_index)


def verify_baseline_global_denominator(vocab_parallel_cross_entropy):
    shards = [torch.tensor([[1., 3.], [2., 2.]]).log(),
              torch.tensor([[2., 6.], [1., 3.]]).log()]
    targets = torch.tensor([1, 3])
    expected = torch.tensor([math.log(12 / 3), math.log(8 / 3)])
    torch.testing.assert_close(vocab_parallel_cross_entropy(shards, targets), expected)
    torch.testing.assert_close(vocab_parallel_cross_entropy(shards[:1], targets * 0),
                               _dense(shards[:1], targets * 0))


def verify_followup_uneven_shards_mask_and_backward(vocab_parallel_cross_entropy):
    rng = torch.Generator().manual_seed(23)
    shards = [torch.randn(6, width, generator=rng, dtype=torch.float64, requires_grad=True)
              for width in (2, 1, 4)]
    targets = torch.tensor([0, 2, 6, 1, 4, 2])
    weights = torch.tensor([1., -2., .25, 0., 3., 1.], dtype=torch.float64)
    actual = vocab_parallel_cross_entropy(shards, targets, ignore_index=2)
    expected = _dense(shards, targets, ignore_index=2)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, shards, weights),
                               torch.autograd.grad(expected, shards, weights))
    ignored = vocab_parallel_cross_entropy(shards, torch.full_like(targets, -100))
    assert torch.equal(ignored, torch.zeros_like(ignored))
    assert all(torch.count_nonzero(g) == 0 for g in torch.autograd.grad(ignored.sum(), shards))


def verify_production_stability_and_dtype(vocab_parallel_cross_entropy):
    for dtype, offset in ((torch.float16, 8000.), (torch.bfloat16, 8000.),
                          (torch.float32, 1e8), (torch.float64, 1e16)):
        values = torch.tensor([[offset, offset, offset, offset],
                               [offset, -offset, 0., 1.]], dtype=dtype)
        shards = [values[:, ::2], values[:, 1::2]]
        targets = torch.tensor([0, 2])
        torch.testing.assert_close(vocab_parallel_cross_entropy(shards, targets), _dense(shards, targets))


class _LargestResult(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for item in tree_leaves(result):
            if isinstance(item, torch.Tensor):
                self.peak = max(self.peak, item.numel())
        return result


def verify_production_shard_local_workspace(vocab_parallel_cross_entropy):
    rng = torch.Generator().manual_seed(31)
    shards = [torch.randn(13, width, generator=rng) for width in (67, 71, 39, 80)]
    targets = torch.arange(13) * 20
    probe = _LargestResult()
    with probe:
        actual = vocab_parallel_cross_entropy(shards, targets)
    assert probe.peak < 13 * 257, f"an operation produced {probe.peak} elements; full logits have 3341"
    torch.testing.assert_close(actual, _dense(shards, targets))


def verify_production_empty_and_validation(vocab_parallel_cross_entropy):
    x = torch.ones(2, 3)
    y = torch.tensor([0, 1])
    empty = vocab_parallel_cross_entropy([x[:0], x[:0]], y[:0])
    torch.testing.assert_close(empty, torch.empty(0))
    for shards, targets in (([], y), ([x[:, :0]], y), ([x, x[:1]], y),
                            ([x[:, 0]], y), ([x, x.double()], y), ([x.long()], y),
                            ([x], y[:, None]), ([x], y.float()), ([x], y - 2), ([x], y + 3)):
        try:
            vocab_parallel_cross_entropy(shards, targets)
        except ValueError:
            continue
        raise AssertionError("invalid shard layout or labels accepted")


# %%
from torch_judge import evaluate
if not evaluate("0132_vocab_parallel_cross_entropy_eval.py", vocab_parallel_cross_entropy):
    raise SystemExit(1)
