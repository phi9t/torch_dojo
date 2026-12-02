"""Regressions for the replace-one-component lab and the math in its scaffold."""

import sys
import unittest
from types import ModuleType
from unittest.mock import patch

import numpy as np

from browser_gym.labs.microgpt import checks, model, reference, starter
from browser_gym.lessons.microgpt import cells


class MicroGptTest(unittest.TestCase):
    def test_checkpoints_give_credit_only_for_a_working_learner_function(self):
        for checkpoint, function in checks.FUNCTIONS.items():
            with self.subTest(checkpoint=checkpoint):
                owned = checks.run_checkpoint(checkpoint, {function: getattr(reference, function)})
                assert owned["status"] == "passed"
                assert owned["owned_checkpoint_passed"]
                assert owned["evidence"]

                incomplete = checks.run_checkpoint(checkpoint, vars(starter))
                assert incomplete["status"] == "failed"
                assert "NotImplementedError" in incomplete["checks"][0]["error"]

                assisted = checks.run_checkpoint(checkpoint, {}, [function])
                assert assisted["status"] == "passed"
                assert not assisted["owned_checkpoint_passed"]
                assert assisted["substitutions"][0]["function"] == function

    def test_an_override_on_a_different_checkpoint_does_not_change_credit(self):
        receipt = checks.run_checkpoint("shift", vars(reference), ["token_loss"])
        self.assertTrue(receipt["owned_checkpoint_passed"])
        self.assertEqual(receipt["reference_overrides"], [])
        self.assertEqual(receipt["substitutions"], [])

    def test_unknown_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown reference override"):
            checks.run_checkpoint("train", {}, ["wrong"])

    def test_checkers_reject_plausible_mistakes(self):
        mutants = [
            ("shift", lambda tokens, valid: (tokens[:, :-1], tokens[:, 1:])),
            ("attention", lambda scores, valid: np.broadcast_to(1 / scores.shape[-1], scores.shape)),
            ("loss", lambda logits, targets: (0.0, np.zeros_like(logits))),
            ("backward", lambda weights, upstream: weights * upstream),
            ("train", lambda params, grads, lr: {k: p + lr * grads[k] for k, p in params.items()}),
            ("generate", lambda prompt, steps, context, predict: prompt.copy()),
            ("diagnose", lambda before, after, changed_at, atol: None),
        ]
        for checkpoint, implementation in mutants:
            with self.subTest(checkpoint=checkpoint):
                result = checks.run_checkpoint(checkpoint, {checks.FUNCTIONS[checkpoint]: implementation})
                assert result["status"] == "failed"
                assert not result["owned_checkpoint_passed"]
                assert "AssertionError" in result["checks"][0]["error"]

    def test_full_reverse_pass_matches_finite_differences_in_each_parameter_block(self):
        params = model.init_params(seed=7)
        tokens = np.array([[1, 2, 1, 0, 0], [2, 0, 1, 0, 2]])
        valid = np.array([[True, True, True, False, False], [False, True, True, True, True]])
        targets = np.array([[2, 1, -100, -100, -100], [-100, 1, 0, 2, 1]])
        logits, cache = model.forward(tokens, valid, params, reference.causal_weights)
        _, dlogits = reference.token_loss(logits, targets)
        derivatives = model.backward(dlogits, cache, params, reference.softmax_vjp)
        assert derivatives.keys() == params.keys()
        rng = np.random.default_rng(103)

        def rerun(changes):
            scores, _ = model.forward(tokens, valid, {**params, **changes}, reference.causal_weights)
            return reference.token_loss(scores, targets)[0]

        for name, value in params.items():
            direction = rng.normal(size=value.shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-5
            numerical = (rerun({name: value + eps * direction})
                         - rerun({name: value - eps * direction})) / (2 * eps)
            analytic = np.sum(derivatives[name] * direction)
            assert derivatives[name].shape == value.shape
            np.testing.assert_allclose(analytic, numerical, atol=1e-7, rtol=1e-5, err_msg=name)

    def test_trained_decoder_generates_two_phases_from_identical_last_tokens(self):
        for prompt, continuation in (([1, 0], [2, 0, 1, 0] * 2), ([2, 0], [1, 0, 2, 0] * 2)):
            trained = model.experiment(vars(reference), steps=40, prompt=prompt)
            np.testing.assert_array_equal(trained["ids"], prompt + continuation)
            assert len(trained["losses"]) == 41
            assert trained["losses"][-1] < trained["losses"][0] / 4
            probes = trained["probe_history"]
            assert len(probes) == 41 and min(probes[-1][0][2], probes[-1][1][1]) > 0.75
            assert probes[-1][1][1] > probes[0][1][1]

    def test_explorer_keeps_the_answer_intact_and_runs_custom_components(self):
        # The static build does not require a native IPython installation.
        displays = []
        display_module = ModuleType("IPython.display")
        display_module.HTML = str
        display_module.display = displays.append
        patcher = patch.dict(sys.modules, {"IPython.display": display_module})
        patcher.start()
        self.addCleanup(patcher.stop)

        def learner_update(params, grads, learning_rate):
            return params

        kernel = {"sgd_step": learner_update}
        cell, = cells("microgpt")
        exec("".join(cell["source"]), kernel)
        assert kernel["sgd_step"] is learner_update
        assert "Continue the cycle" in displays[-1]
        assert kernel["_microgpt_run"]["losses"][-1] < 0.3
        kernel["play_microgpt"]({"sgd_step": learner_update}, steps=3)
        losses = kernel["_microgpt_run"]["losses"]
        assert len(losses) == 4 and len(set(losses)) == 1
        assert "Your functions: sgd_step" in displays[-1]
