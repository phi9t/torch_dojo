"""Qualification for each masking/packing workout, using the real browser checker."""
import pytest
from browser_gym.build_catalog import build
from browser_gym.check_runtime import run_check
from browser_gym.packing_workshop import PACKING_EXERCISES
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Common plausible mistakes, one per workout. Each must fail a named verifier.
MUTATIONS = {
    "0137": ("m[b,:len(s)] = True", "m[b,:len(s)] = x[b,:len(s)] != pad_id", "verify_followup_edges"),
    "0138": ("enumerate(used)", "reversed(list(enumerate(used)))", "verify_production_contract"),
    "0139": ("pos[b,t] = run", "pos[b,t] = t", "verify_baseline_core"),
    "0140": ("tokens[:,1:][m[:,:-1]]", "tokens[:,:-1][m[:,:-1]]", "verify_baseline_core"),
    "0141": ("runs[:,:,None]==runs[:,None,:]", "document_ids[:,:,None]==document_ids[:,None,:]", "verify_followup_edges"),
    "0142": ("np.where(allowed[rows],scores[rows],-np.inf)", "np.where(allowed[rows],scores[rows],0.)", "verify_baseline_core"),
    "0143": ("(runs[:,None]==runs[None,:])&", "", "verify_baseline_core"),
    "0144": ("pairs+=n*(n+1)//2", "pairs+=n*n", "verify_baseline_core"),
    "0145": ("x[:,0::2]*s+x[:,1::2]*c", "x[:,0::2]*s-x[:,1::2]*c", "verify_followup_edges"),
    "0146": ("assistant_tokens[:,1:]", "assistant_tokens[:,:-1]", "verify_baseline_core"),
    "0147": ("sums*(r/count)", "sums/count", "verify_baseline_core"),
    "0148": ("np.add.at(de,tokens[real],dx[real])", "de[tokens[real]] = dx[real]", "verify_production_contract"),
}

@pytest.fixture(scope="module")
def packing_catalog(tmp_path_factory):
    out = tmp_path_factory.mktemp("packing-catalog")
    entries = build(ROOT, out, list(PACKING_EXERCISES))
    return out, {item["id"]: item for item in entries}


@pytest.mark.parametrize("exercise_id", PACKING_EXERCISES)
def test_packing_workout_qualification(exercise_id, packing_catalog):
    out, entries = packing_catalog
    entry = entries[exercise_id]
    assert [item["id"] for item in entry["learning_path"]] == list(PACKING_EXERCISES)
    assert len(entry["drills"]) == 2
    assert len(entry["reference_steps"]) >= 3
    assert entry["stages"] == ["baseline", "followup", "production"]
    reference = entry["solution"]
    for stage, count in (("baseline", 1), ("followup", 2), ("production", 3)):
        passed = run_check(reference, exercise_id, out, stage=stage)
        assert passed["status"] == "passed", passed
        assert len(passed["checks"]) == count
    import json
    notebook = json.loads((out / entry["notebook"]).read_text())
    answer = next(cell for cell in notebook["cells"] if cell["metadata"].get("dojo", {}).get("role") == "solution")
    assert run_check("".join(answer["source"]), exercise_id, out, stage="baseline")["status"] == "failed"
    old, new, failing_verifier = MUTATIONS[exercise_id]
    assert old in reference and old != new
    failed = run_check(reference.replace(old, new, 1), exercise_id, out, stage="production")
    assert failed["status"] == "failed", failed
    assert any(check["name"] == failing_verifier and check["status"] == "failed"
               for check in failed["checks"]), failed


def test_workshop_links_all_packing_workouts():
    source = (ROOT / "site/workshop/index.html").read_text()
    for exercise_id in PACKING_EXERCISES:
        assert f'href="../lab/?exercise={exercise_id}"' in source
        assert f'href="../lab/?exercise={exercise_id}&amp;view=production"' in source
