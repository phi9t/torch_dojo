import json
from pathlib import Path

from browser_gym.build_catalog import DEFAULT_CATALOG_IDS, build


def test_each_staged_workout_features_a_real_production_verifier(tmp_path):
    root = Path(__file__).resolve().parents[2]
    for workout in build(root, tmp_path, DEFAULT_CATALOG_IDS):
        if "production" not in workout["stages"]:
            assert "production_case" not in workout
            continue
        case = workout["production_case"]
        assert len(set(case["choices"])) == 2
        assert case["answer"] in (0, 1)
        assert all(case[key].strip() for key in ("title", "input", "question", "why"))
        bundle = json.loads((tmp_path / workout["checker"]).read_text())
        assert f"verify_production_{case['verifier']}" in {
            verifier["name"] for verifier in bundle["verifiers"]
        }
        steps = workout["reference_steps"]
        lines = workout["solution"].splitlines()
        starts = [step["start"] for step in steps]
        assert starts == sorted(set(starts))
        assert starts[0] == 1 and starts[-1] <= len(lines)
        curated = {
            "0059": ["import", "valid =", "selected =", "row ="],
            "0060": ["import", "valid =", "logits =", "row =", "dW ="],
            "0066": ["import", "upper =", "unique,", "sums ="],
            "0070": ["import", "anchors,", "best_gt =", "claimed ="],
            "0094": ["import", "def sigmoid(", "if method ==", "inverse_scale =", "a = b ="],
            "0100": ["import", "keep =", "for pos in"],
        }
        if anchors := curated.get(workout["id"]):
            assert len(starts) == len(anchors)
            assert all(lines[start - 1].strip().startswith(anchor) for start, anchor in zip(starts, anchors))
            assert all(step["note"].strip() for step in steps)
