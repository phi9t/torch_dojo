"""Three-stage reference for speculative acceptance and residual correction."""
# %%
import torch

# %%
def speculative_decode(target_probs, draft_probs, draft_tokens):
    p, q, tokens = target_probs, draft_probs, draft_tokens
    if (not isinstance(p, torch.Tensor) or not isinstance(q, torch.Tensor)
            or not isinstance(tokens, torch.Tensor) or p.ndim != 2 or q.shape != p.shape
            or p.shape[1] < 1 or tokens.shape != (p.shape[0],)
            or not p.is_floating_point() or not q.is_floating_point()
            or tokens.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
            or p.device != q.device or tokens.device != p.device):
        raise ValueError("need probability matrices [K,V] and integer draft tokens [K]")
    work_dtype = torch.promote_types(torch.float32, torch.promote_types(p.dtype, q.dtype))
    p_mass = p.sum(1, dtype=work_dtype)
    q_mass = q.sum(1, dtype=work_dtype)
    for matrix, mass in ((p, p_mass), (q, q_mass)):
        atol = max(1e-6, torch.finfo(matrix.dtype).eps / 2)
        if (not torch.isfinite(matrix).all() or (matrix < 0).any()
                or (mass - 1).abs().gt(atol).any()):
            raise ValueError("rows must be finite probability distributions")
    # Compare and index in a dtype that can represent the vocabulary size.
    tokens = tokens.long()
    if ((tokens < 0) | (tokens >= p.shape[1])).any():
        raise ValueError("draft token outside vocabulary")
    rows = torch.arange(len(tokens), device=tokens.device)
    proposed = q[rows, tokens].to(work_dtype) / q_mass
    if (proposed <= 0).any():
        raise ValueError("draft token must have positive proposal probability")
    target = p[rows, tokens].to(work_dtype) / p_mass
    chances = (target / proposed).clamp(max=1)
    accepted = []
    for i, (t, chance) in enumerate(zip(tokens.tolist(), chances.tolist())):
        if chance == 1 or (chance > 0 and torch.rand((), device=p.device).item() < chance):
            accepted.append(t)
            continue
        residual = (p[i].to(work_dtype) / p_mass[i] - q[i].to(work_dtype) / q_mass[i]).clamp_min(0)
        mass = residual.sum()
        if mass <= 0:
            raise ValueError("rejection requires positive residual mass")
        accepted.append(int(torch.multinomial(residual / mass, 1).item()))
        return accepted
    return accepted

# %% [verifiers]
def verify_baseline_perfect_proposal(speculative_decode):
    p = torch.tensor([[.2, .8], [.7, .3]])
    assert speculative_decode(p, p.clone(), torch.tensor([1, 0])) == [1, 0]


def verify_baseline_reject_and_stop(speculative_decode):
    p = torch.tensor([[0., 1.], [1., 0.]])
    q = torch.tensor([[1., 0.], [1., 0.]])
    assert speculative_decode(p, q, torch.tensor([0, 0])) == [1]


def verify_followup_zero_block_and_positive_residual(speculative_decode):
    assert speculative_decode(torch.empty((0, 2)), torch.empty((0, 2)), torch.empty(0, dtype=torch.long)) == []
    p = torch.tensor([[0., .25, .75]])
    q = torch.tensor([[1., 0., 0.]])
    for seed in range(40):
        torch.manual_seed(seed)
        assert speculative_decode(p, q, torch.tensor([0]))[0] in (1, 2)


def verify_followup_residual_distribution(speculative_decode):
    p = torch.tensor([[0., .25, .75]])
    q = torch.tensor([[1., 0., 0.]])
    torch.manual_seed(3)
    results = [speculative_decode(p, q, torch.tensor([0]))[0] for _ in range(300)]
    assert 195 < results.count(2) < 255, results.count(2)


def verify_followup_partial_acceptance_and_correction(speculative_decode):
    # Conditional on proposing 0, accept with .125/.5 = 1/4. If rejected,
    # only tokens 2 and 3 have excess target mass, in a 2:1 ratio.
    # The certain second proposal is emitted only when the first is accepted.
    p = torch.tensor([[.125, .25, .375, .25], [0., 1., 0., 0.]])
    q = torch.tensor([[.5, .25, .125, .125], [0., 1., 0., 0.]])
    tokens = torch.tensor([0, 1])
    counts = {(0, 1): 0, (2,): 0, (3,): 0}
    torch.manual_seed(103)
    for _ in range(900):
        result = tuple(speculative_decode(p, q, tokens))
        assert result in counts, f"incorrect continuation or residual token: {result}"
        counts[result] += 1
    # Expected counts 225, 450 and 225. Test the two conditional laws
    # separately so one bias cannot hide the other.
    assert 160 <= counts[(0, 1)] <= 290, f"wrong acceptance probability: {counts}"
    rejected = counts[(2,)] + counts[(3,)]
    assert abs(counts[(2,)] / rejected - 2 / 3) < .09, f"wrong residual weights: {counts}"


def verify_production_validation(speculative_decode):
    valid = torch.tensor([[.5, .5]])
    cases = ((valid, valid, torch.tensor([2])),
             (torch.tensor([[-.1, 1.1]]), valid, torch.tensor([0])),
             (torch.tensor([[float('nan'), .5]]), valid, torch.tensor([0])),
             (torch.tensor([[.2, .2]]), valid, torch.tensor([0])),
             (valid, torch.tensor([[0., 1.]]), torch.tensor([0])),
             (valid, valid, torch.tensor([0, 1])))
    for args in cases:
        try:
            speculative_decode(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted malformed inputs {args}")


def verify_production_invalid_tail_preserves_rng(speculative_decode):
    p = torch.tensor([[.25, .75], [.5, .5]])
    q = torch.tensor([[.5, .5], [1., 0.]])
    before = torch.random.get_rng_state()
    try:
        speculative_decode(p, q, torch.tensor([0, 1]))
    except ValueError:
        pass
    else:
        raise AssertionError("validate the entire block before accepting any token")
    assert torch.equal(before, torch.random.get_rng_state()), "invalid block consumed randomness"


def verify_production_narrow_integer_tokens(speculative_decode):
    p = torch.zeros(1, 256)
    p[0, 7] = 1
    assert speculative_decode(p, p, torch.tensor([7], dtype=torch.int8)) == [7]


def verify_production_rounded_probability_rows(speculative_decode):
    # A half-ulp row-mass error can arise after probabilities are stored in
    # fp16. Both rows here normalize to exactly [.5, .5].
    p = torch.tensor([[.499755859375, .499755859375]], dtype=torch.float16)
    q = torch.tensor([[.5, .5]], dtype=torch.float32)
    assert speculative_decode(p, q, torch.tensor([0])) == [0]


def verify_production_replay_and_immutability(speculative_decode):
    p = torch.tensor([[.2, .8], [.3, .7]])
    q = torch.tensor([[.8, .2], [.7, .3]])
    before = p.clone(), q.clone()
    tokens = torch.tensor([0, 0])
    torch.manual_seed(47)
    first = [speculative_decode(p, q, tokens) for _ in range(40)]
    torch.manual_seed(47)
    assert first == [speculative_decode(p, q, tokens) for _ in range(40)]
    assert torch.equal(p, before[0]) and torch.equal(q, before[1])

# %%
from torch_judge import evaluate
if not evaluate("0034_speculative_decoding_eval.py", speculative_decode):
    raise SystemExit(1)
