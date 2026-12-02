"""Exercise the native workout commands in a checkout, including from subdirectories."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase


REPO = Path(__file__).resolve().parents[1]


class WorkoutCommandTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "pyproject.toml").touch()
        self.dojo = self.root / "dojo"
        self.dojo.mkdir()
        (self.dojo / "0002_double.py").write_text(
            "# %%\n"
            "# 0002 · Twice the input\n"
            "raise RuntimeError('teaching probe ran')\n"
            "# %% [answer]\n"
            "def double(x): return 2*x if x > 0 else 0\n"
        )
        (self.dojo / "0002_double_eval.py").write_text(
            "from pathlib import Path\n"
            "Path(__file__).with_suffix('.ran').touch()\n"
            "def double(x): return 2*x\n"
            "# %% [verifiers]\n"
            "with Path(__file__).with_suffix('.loads').open('a') as f: f.write('1')\n"
            "def verify_baseline_positive(double): assert double(2) == 4\n"
            "def verify_followup_negative(double): assert double(-1) == -2\n"
            "# %%\n"
            "from torch_judge import evaluate\n"
            "if not evaluate(__file__, double): raise SystemExit(1)\n"
        )
        self.reference_marker = self.dojo / "0002_double_eval.ran"

    def run_cli(self, *arguments):
        return subprocess.run(
            [sys.executable, "-m", "torch_judge", *arguments],
            cwd=self.dojo, env={**os.environ, "PYTHONPATH": str(REPO)},
            capture_output=True, text=True, timeout=30,
        )

    def test_search_uses_titles_slugs_and_exact_numbers_without_executing_code(self):
        for terms in [("tWiCe", "double"), ("2",), ("0002",)]:
            result = self.run_cli("list", *terms)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("0002_double.py  Twice the input", result.stdout)
        result = self.run_cli("list", "20")
        self.assertEqual(result.returncode, 1)
        self.assertIn("No matching workouts", result.stderr)
        self.assertFalse(self.reference_marker.exists())

    def test_default_checks_only_saved_baseline_and_failed_followup_sets_exit_status(self):
        baseline = self.run_cli("check", "2")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertIn("1/1 passed", baseline.stdout)
        followup = self.run_cli("check", "0002", "--stage", "followup")
        self.assertEqual(followup.returncode, 1, followup.stderr)
        self.assertIn("verify_followup_negative", followup.stdout)
        self.assertIn("1/2 passed", followup.stdout)
        self.assertFalse(self.reference_marker.exists())
        self.assertEqual((self.dojo / "0002_double_eval.loads").read_text(), "11")

    def test_reference_uses_canonical_eval_and_honors_stage(self):
        for flags, summary in [((), "2/2 passed"), (("--stage", "baseline"), "1/1 passed")]:
            result = self.run_cli("check", "2", "--reference", *flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(summary, result.stdout)
        self.assertTrue(self.reference_marker.exists())

    def test_unknown_number_or_stage_is_a_usage_error(self):
        for args in [("4",), ("2", "--stage", "typo")]:
            result = self.run_cli("check", *args)
            self.assertEqual(result.returncode, 2)
            self.assertIn("usage:", result.stderr)

    def test_ambiguous_and_incomplete_checkouts_name_the_files(self):
        duplicate = self.dojo / "0002_other_eval.py"
        duplicate.touch()
        result = self.run_cli("check", "2")
        self.assertEqual(result.returncode, 2)
        self.assertIn("0002_double_eval.py", result.stderr)
        self.assertIn(duplicate.name, result.stderr)
        duplicate.unlink()
        (self.dojo / "0002_double.py").unlink()
        for args in [("list",), ("check", "2")]:
            result = self.run_cli(*args)
            self.assertEqual(result.returncode, 2)
            self.assertIn("missing question script 0002_double.py", result.stderr)

    def test_syntax_error_points_to_the_answer(self):
        (self.dojo / "0002_double.py").write_text("# %% [answer]\ndef double(:\n")
        result = self.run_cli("check", "2")
        self.assertEqual(result.returncode, 1)
        self.assertIn("0002_double.py", result.stderr)
        self.assertIn("SyntaxError", result.stderr)
        self.assertNotIn("torch_judge/engine.py", result.stderr)
