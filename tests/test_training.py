import json
import unittest

from agent_eval.training import (
    CheckpointEval,
    TrainingContract,
    evaluate_training_run,
    mixture_drift,
    training_markdown,
)

TARGET = {"web": 0.6, "code": 0.25, "math": 0.15}
BASELINE = {"primary": 0.50, "reasoning": 0.70, "coding": 0.65}


def checkpoint(checkpoint_id="ckpt-1", step=1000, stage="finetune",
               primary=0.62, reasoning=0.69, coding=0.66,
               mixture=None, contamination=0.002, **kwargs):
    scores = {"primary": primary, "reasoning": reasoning,
              "coding": coding}
    scores = {k: v for k, v in scores.items() if v is not None}
    return CheckpointEval(
        checkpoint_id=checkpoint_id,
        step=step,
        stage=stage,
        scores=scores,
        mixture=TARGET if mixture is None else mixture,
        contamination=contamination,
        **kwargs,
    )


def evaluate(checkpoints, **kwargs):
    kwargs.setdefault("target_mixture", TARGET)
    kwargs.setdefault("baseline_scores", BASELINE)
    return evaluate_training_run(checkpoints, **kwargs)


class MixtureDriftTests(unittest.TestCase):
    def test_identical_mixture_has_zero_drift(self):
        self.assertEqual(mixture_drift(TARGET, TARGET), 0.0)

    def test_drift_is_total_variation(self):
        actual = {"web": 0.5, "code": 0.25, "math": 0.25}
        self.assertAlmostEqual(mixture_drift(TARGET, actual), 0.10)

    def test_vanished_source_counts_in_full(self):
        actual = {"web": 0.75, "code": 0.25}
        self.assertAlmostEqual(mixture_drift(TARGET, actual), 0.15)

    def test_shares_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            mixture_drift(TARGET, {"web": 0.5})


class SelectionTests(unittest.TestCase):
    def test_best_eligible_selected(self):
        summary = evaluate([
            checkpoint("a", step=1000, primary=0.60),
            checkpoint("b", step=2000, primary=0.65),
        ])
        self.assertEqual(summary.verdict, "promote")
        self.assertEqual(summary.selected, "b")

    def test_tie_goes_to_earlier_checkpoint(self):
        summary = evaluate([
            checkpoint("a", step=1000, primary=0.65),
            checkpoint("b", step=2000, primary=0.65),
        ])
        self.assertEqual(summary.selected, "a")

    def test_no_eligible_checkpoint_holds(self):
        summary = evaluate([checkpoint(contamination=0.20)])
        self.assertEqual(summary.verdict, "hold")
        self.assertIsNone(summary.selected)

    def test_higher_scoring_ineligible_is_named(self):
        summary = evaluate([
            checkpoint("clean", step=1000, primary=0.60),
            checkpoint("dirty", step=2000, primary=0.90,
                       contamination=0.20),
        ])
        self.assertEqual(summary.selected, "clean")
        self.assertTrue(any("dirty" in r and "contamination" in r
                            for r in summary.reasons))


class ContractCheckTests(unittest.TestCase):
    def test_mixture_drift_fails(self):
        summary = evaluate([checkpoint(
            mixture={"web": 0.9, "code": 0.05, "math": 0.05})])
        self.assertEqual(summary.verdict, "hold")
        self.assertIn("mixture drift",
                      summary.checkpoints[0].failures[0])

    def test_missing_mixture_fails_when_required(self):
        ckpt = CheckpointEval(
            checkpoint_id="x", step=1, stage="pretrain",
            scores={"primary": 0.5}, contamination=0.0)
        summary = evaluate([ckpt])
        self.assertEqual(summary.verdict, "hold")
        self.assertTrue(any("mixture not reported" in f
                            for f in summary.checkpoints[0].failures))

    def test_unmeasured_contamination_fails(self):
        summary = evaluate([checkpoint(contamination=None)])
        self.assertEqual(summary.verdict, "hold")
        self.assertTrue(any("contamination not measured" in f
                            for f in summary.checkpoints[0].failures))

    def test_forgetting_fails_despite_primary_gain(self):
        summary = evaluate([checkpoint(primary=0.80, reasoning=0.55)])
        self.assertEqual(summary.verdict, "hold")
        self.assertTrue(any("forgetting on 'reasoning'" in f
                            for f in summary.checkpoints[0].failures))
        self.assertAlmostEqual(
            summary.checkpoints[0].worst_forgetting, 0.15)

    def test_unscored_capability_fails(self):
        summary = evaluate([checkpoint(reasoning=None)])
        self.assertEqual(summary.verdict, "hold")
        self.assertTrue(any("not scored" in f
                            for f in summary.checkpoints[0].failures))

    def test_reward_hacking_fails(self):
        summary = evaluate([
            checkpoint("base", step=1000, stage="posttrain",
                       reward=0.50, heldout=0.50, kl_from_reference=0.05),
            checkpoint("hacked", step=2000, stage="posttrain",
                       primary=0.70, reward=0.85, heldout=0.48,
                       kl_from_reference=0.20),
        ])
        self.assertEqual(summary.selected, "base")
        hacked = summary.checkpoints[1]
        self.assertFalse(hacked.eligible)
        self.assertTrue(any("reward divergence" in f
                            for f in hacked.failures))

    def test_reward_without_heldout_fails(self):
        summary = evaluate([checkpoint(
            stage="posttrain", reward=0.9, kl_from_reference=0.1)])
        self.assertEqual(summary.verdict, "hold")

    def test_kl_over_limit_fails(self):
        summary = evaluate([checkpoint(
            stage="posttrain", reward=0.6, heldout=0.6,
            kl_from_reference=1.5)])
        self.assertEqual(summary.verdict, "hold")
        self.assertTrue(any("KL from reference" in f
                            for f in summary.checkpoints[0].failures))

    def test_kl_not_required_before_posttrain(self):
        summary = evaluate([checkpoint(stage="pretrain")])
        self.assertEqual(summary.verdict, "promote")

    def test_missing_baseline_warns_not_silent(self):
        summary = evaluate_training_run(
            [checkpoint()], target_mixture=TARGET)
        self.assertTrue(any("forgetting was not checked" in w
                            for w in summary.warnings))

    def test_custom_contract_thresholds(self):
        contract = TrainingContract(max_contamination=0.05)
        summary = evaluate([checkpoint(contamination=0.03)],
                           contract=contract)
        self.assertEqual(summary.verdict, "promote")


class ValidationTests(unittest.TestCase):
    def test_bad_stage_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(stage="deploy")

    def test_score_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            checkpoint(primary=1.5)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([checkpoint("a", step=1), checkpoint("a", step=2)])

    def test_steps_must_increase(self):
        with self.assertRaises(ValueError):
            evaluate([checkpoint("a", step=2000),
                      checkpoint("b", step=1000)])

    def test_stage_must_not_go_backwards(self):
        with self.assertRaises(ValueError):
            evaluate([
                checkpoint("a", step=1000, stage="posttrain",
                           reward=0.5, heldout=0.5,
                           kl_from_reference=0.1),
                checkpoint("b", step=2000, stage="pretrain"),
            ])

    def test_missing_primary_rejected(self):
        ckpt = CheckpointEval(
            checkpoint_id="x", step=1, stage="pretrain",
            scores={"other": 0.5}, contamination=0.0)
        with self.assertRaises(ValueError):
            evaluate([ckpt])

    def test_empty_run_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([])


class OutputTests(unittest.TestCase):
    def test_to_dict_is_json(self):
        summary = evaluate([checkpoint()])
        decoded = json.loads(json.dumps(summary.to_dict()))
        self.assertEqual(decoded["selected"], "ckpt-1")
        self.assertEqual(decoded["eligible"], ["ckpt-1"])

    def test_markdown_names_selection_and_failures(self):
        summary = evaluate([
            checkpoint("clean", step=1000),
            checkpoint("dirty", step=2000, primary=0.9,
                       contamination=0.5),
        ])
        text = training_markdown(summary)
        self.assertIn("promote", text)
        self.assertIn("dirty", text)
        self.assertIn("contamination", text)


if __name__ == "__main__":
    unittest.main()
