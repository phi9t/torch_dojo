import json
from pathlib import Path

import pytest

from browser_gym.build_catalog import build
from browser_gym.check_runtime import run_check_bundle


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "browser_gym" / "labs" / "microgpt"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    out = tmp_path_factory.mktemp("microgpt")
    entry, = build(ROOT, out, ["microgpt"], base_url="/torch_dojo/")
    return json.loads((out / entry["checker"]).read_text())


def test_generated_bundle_runs_every_checkpoint_with_real_and_missing_code(bundle):
    for checkpoint in bundle["checkpoints"]:
        correct = run_check_bundle((LAB / "reference.py").read_text(), bundle, stage=checkpoint)
        assert correct["owned_checkpoint_passed"], correct
        assert correct["fixture_id"] == "microgpt-cycle-v1"
        incomplete = run_check_bundle((LAB / "starter.py").read_text(), bundle, stage=checkpoint)
        assert incomplete["status"] == "failed"
        assert not incomplete["owned_checkpoint_passed"]


def test_supplied_checkpoint_is_recorded_and_imports_are_scoped(bundle):
    supplied = run_check_bundle("", bundle, stage="loss", reference_overrides={"token_loss"})
    assert supplied["status"] == "passed"
    assert not supplied["owned_checkpoint_passed"]
    direct = run_check_bundle("from browser_gym.labs.microgpt import reference", bundle, stage="loss")
    assert "reference components are not importable" in direct["error"]
