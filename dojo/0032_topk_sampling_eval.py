"""Three-stage reference for deterministic filtering and stochastic sampling."""
# %%
import math
import torch

# %%
def sample_top_k_top_p(logits, top_k=0, top_p=1.0, temperature=1.0):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 1 or logits.numel() == 0 or not logits.is_floating_point():
        raise ValueError("logits must be a nonempty floating vector")
    if torch.isnan(logits).any() or torch.isposinf(logits).any() or torch.isneginf(logits).all():
        raise ValueError("logits need at least one finite value and no NaN/+inf")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if not isinstance(top_p, (float, int)) or not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0,1]")
    if not isinstance(temperature, (float, int)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    # Metal has no float64 tensors. Copy once for the same high-precision
    # filtering and seeded sampling there. CPU and CUDA stay on-device.
    values = logits.detach().cpu() if logits.device.type == "mps" else logits.detach()
    # Stable sorting preserves increasing vocabulary index within each tie.
    order = torch.argsort(values, descending=True, stable=True)
    if top_k:
        order = order[:top_k]
    values = values[order].to(torch.float64)
    if temperature >= 1:
        # Halving both operands and the temperature preserves (x - max) / T
        # while keeping even the difference between opposite extremes in range.
        values = values * .5
        temperature = temperature * .5
    probs = torch.softmax((values - values[0]) / temperature, dim=0)
    if top_p < 1:
        mass_before = torch.cat([probs.new_zeros(1), probs.cumsum(0)[:-1]])
        probs = probs.masked_fill(mass_before >= top_p, 0)
    # multinomial accepts unnormalized weights and never draws a masked entry.
    return order[torch.multinomial(probs, 1)].item()

# %% [verifiers]
def verify_baseline_top_k_and_tie(sample_top_k_top_p):
    x = torch.tensor([0., 4., 4.])
    for _ in range(5):
        token = sample_top_k_top_p(x, top_k=1)
        assert isinstance(token, int) and not isinstance(token, bool), "return the Python int token index"
        assert token == 1
    for seed in range(20):
        torch.manual_seed(seed)
        assert sample_top_k_top_p(x, top_k=2) in (1, 2)


def verify_baseline_invalid_parameters(sample_top_k_top_p):
    for kwargs in ({"top_k": -1}, {"top_k": 1.2}, {"top_p": 0}, {"temperature": 0}):
        try:
            sample_top_k_top_p(torch.zeros(2), **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {kwargs}")


def verify_followup_top_p_keeps_boundary_token(sample_top_k_top_p):
    # Softmax([log(3),log(2),log(1)]) = [1/2,1/3,1/6].
    x = torch.tensor([math.log(3), math.log(2), 0.])
    for seed in range(40):
        torch.manual_seed(seed)
        assert sample_top_k_top_p(x, top_p=.5) == 0
        torch.manual_seed(seed)
        assert sample_top_k_top_p(x, top_p=.8) in (0, 1)


def verify_followup_top_k_precedes_top_p(sample_top_k_top_p):
    # With four equal logits, top-p=.5 would keep two tokens. Applying
    # top-k=2 first renormalizes to [.5,.5], so the first token alone suffices.
    x = torch.zeros(4)
    torch.manual_seed(23)
    assert all(sample_top_k_top_p(x, top_k=2, top_p=.5) == 0 for _ in range(40))


def verify_followup_temperature_changes_nucleus(sample_top_k_top_p):
    x = torch.tensor([math.log(4), 0.])
    torch.manual_seed(31)
    cold = {sample_top_k_top_p(x, top_p=.8, temperature=.5) for _ in range(60)}
    warm = {sample_top_k_top_p(x, top_p=.8, temperature=2.) for _ in range(60)}
    assert cold == {0} and warm == {0, 1}, (cold, warm)


def verify_production_stability_and_immutability(sample_top_k_top_p):
    x = torch.tensor([10000., 10001., float('-inf')])
    before = x.clone()
    for seed in range(20):
        torch.manual_seed(seed)
        assert sample_top_k_top_p(x) in (0, 1)
    assert torch.equal(x, before)


def verify_production_temperature_with_extreme_finite_logits(sample_top_k_top_p):
    # Naively scaling the maximum to 1e310 produces inf before softmax.
    x = torch.tensor([1e308, 9e307], dtype=torch.float64)
    assert sample_top_k_top_p(x, temperature=.01) == 0
    # A direct subtraction overflows even though the scaled difference is -2.
    x = torch.tensor([1e308, -1e308], dtype=torch.float64)
    torch.manual_seed(61)
    draws = {sample_top_k_top_p(x, temperature=1e308) for _ in range(160)}
    assert draws == {0, 1}, draws
    # Dividing these neighboring logits before subtracting rounds their gap
    # to 2, changing the first token's mass from .791 to .881.
    x = torch.tensor([1e308, math.nextafter(1e308, 0.)], dtype=torch.float64)
    draws = {sample_top_k_top_p(x, temperature=1.5e292, top_p=.83) for _ in range(100)}
    assert draws == {0, 1}, draws


def verify_production_replay_and_distribution(sample_top_k_top_p):
    x = torch.tensor([math.log(3), math.log(1)])
    torch.manual_seed(57)
    first = [sample_top_k_top_p(x) for _ in range(300)]
    torch.manual_seed(57)
    assert first == [sample_top_k_top_p(x) for _ in range(300)]
    assert 185 < first.count(0) < 265, first.count(0)


def verify_production_rejects_malformed_logits(sample_top_k_top_p):
    for x in (torch.empty(0), torch.zeros(2, 2), torch.tensor([float('nan'), 1.]),
              torch.tensor([float('inf'), 0.]), torch.tensor([float('-inf')])):
        try:
            sample_top_k_top_p(x)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted malformed {x}")

# %%
from torch_judge import evaluate
if not evaluate("0032_topk_sampling_eval.py", sample_top_k_top_p):
    raise SystemExit(1)
