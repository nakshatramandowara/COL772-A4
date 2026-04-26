from __future__ import annotations

import sys
import types
import unittest


# Provide minimal stubs so project modules import without heavyweight deps.
if "vllm" not in sys.modules:
    vllm_stub = types.ModuleType("vllm")

    class _DummyLLM:  # pragma: no cover
        pass

    class _DummySamplingParams:  # pragma: no cover
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    vllm_stub.LLM = _DummyLLM
    vllm_stub.SamplingParams = _DummySamplingParams
    sys.modules["vllm"] = vllm_stub

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")

    class _DummyDataset:
        @classmethod
        def from_list(cls, rows):
            return rows

    datasets_stub.Dataset = _DummyDataset
    sys.modules["datasets"] = datasets_stub


import dataset_generation as dg
from data.mmlupro import MMLUPro


class TestDatasetGenerationHelpers(unittest.TestCase):
    def test_parse_num_samples_valid(self):
        counts = dg._parse_num_samples("1,2,3,4,5", "--num_samples")
        self.assertEqual(counts, [1, 2, 3, 4, 5])

    def test_parse_num_samples_invalid_length(self):
        with self.assertRaises(ValueError):
            dg._parse_num_samples("1,2,3", "--num_samples")

    def test_parse_num_samples_non_integer(self):
        with self.assertRaises(ValueError):
            dg._parse_num_samples("1,2,a,4,5", "--num_samples")

    def test_parse_num_samples_negative(self):
        with self.assertRaises(ValueError):
            dg._parse_num_samples("1,2,-1,4,5", "--num_samples")

    def test_parse_generation_with_reasoning_and_answer(self):
        raw = "<reasoning>Step 1 then step 2.</reasoning>\n#### ANSWER: [b]"
        out = dg.parse_generation(raw)
        self.assertEqual(out["reasoning"], "Step 1 then step 2.")
        self.assertEqual(out["final_answer"], "B")
        self.assertEqual(out["raw_generation"], raw)

    def test_parse_generation_fallback_reasoning(self):
        raw = "<reasoning>Missing close tag but has text.\n#### ANSWER: (A)"
        out = dg.parse_generation(raw)
        self.assertEqual(out["reasoning"], "Missing close tag but has text.")
        self.assertEqual(out["final_answer"], "A")

    def test_parse_generation_no_answer(self):
        raw = "No answer marker present"
        out = dg.parse_generation(raw)
        self.assertEqual(out["reasoning"], "")
        self.assertEqual(out["final_answer"], "")

    def test_clean_subject(self):
        self.assertEqual(dg._clean_subject("physics_mechanics"), "physics mechanics")
        self.assertEqual(dg._clean_subject("mmlu-history_world"), "history world")
        self.assertEqual(dg._clean_subject("__unknown__"), "")
        self.assertEqual(dg._clean_subject(""), "")

    def test_format_teacher_prompt_template_1(self):
        messages = dg.format_teacher_prompt(
            instruction="Q?",
            language="en",
            subject="mmlu-history_world",
            template_name="1",
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Q?", messages[1]["content"])

    def test_format_teacher_prompt_unknown_template(self):
        with self.assertRaises(ValueError):
            dg.format_teacher_prompt("Q", "en", template_name="999")

    def test_apply_filter_modes(self):
        record = {
            "gold_answer": "C",
            "final_answer": "C",
            "teacher_generation": "work\n#### ANSWER: B",
        }
        self.assertEqual(dg.apply_filter(record, "keep_all"), record)
        self.assertEqual(dg.apply_filter(record, "keep_correct"), record)

        relabeled = dg.apply_filter(record, "relabel")
        self.assertIsNotNone(relabeled)
        self.assertEqual(relabeled["final_answer"], "C")
        self.assertTrue(relabeled["teacher_generation"].endswith("#### ANSWER: C"))

    def test_apply_filter_keep_correct_drops_incorrect(self):
        record = {"gold_answer": "D", "final_answer": "A"}
        self.assertIsNone(dg.apply_filter(record, "keep_correct"))

    def test_carve_val_indices(self):
        rng = __import__("random").Random(123)
        val_set, non_val = dg._carve_val_indices(pool_size=10, val_target=3, rng=rng)
        self.assertEqual(len(val_set), 3)
        self.assertEqual(len(non_val), 7)
        self.assertTrue(val_set.isdisjoint(set(non_val)))


class TestMMLUProHelpers(unittest.TestCase):
    def test_canonical_language_normalization(self):
        self.assertEqual(MMLUPro._canonical_language("EN"), "en")
        self.assertEqual(MMLUPro._canonical_language("Hindi"), "hindi")

    def test_language_matches(self):
        self.assertTrue(MMLUPro._language_matches("en", "en"))
        self.assertFalse(MMLUPro._language_matches("hindi", "en"))
        self.assertTrue(MMLUPro._language_matches("bengali", "bengali"))

    def test_answer_letter_and_idx(self):
        row_idx = {"answer_idx": 2}
        self.assertEqual(MMLUPro.get_answer_letter(row_idx), "C")
        self.assertEqual(MMLUPro.get_answer_idx(row_idx), 2)

        row_letter = {"answer": "(b)"}
        self.assertEqual(MMLUPro.get_answer_letter(row_letter), "B")
        self.assertEqual(MMLUPro.get_answer_idx(row_letter), 1)


if __name__ == "__main__":
    unittest.main()
