"""Input and threshold invariants without downloading a model."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bert_runner import BertCollator, encode_records, select_threshold


class FakeTokenizer:
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def __init__(self):
        self.words = {}

    def encode(self, text, add_special_tokens=False, **kwargs):
        result = []
        for word in text.split():
            if word not in self.words:
                self.words[word] = len(self.words) + 103
            result.append(self.words[word])
        return result


class EncodingTests(unittest.TestCase):
    def test_target_is_identical_across_modes_and_refs_have_separate_type(self):
        tokenizer = FakeTokenizer()
        records = [{"text": " ".join(f"word{i}" for i in range(250)), "label": 1}]
        refs = [{"benign_text": "good " * 160, "injection_text": "bad " * 170}]
        single, stats_single = encode_records(tokenizer, records, None, "single")
        for mode in ("individual", "paired"):
            augmented, stats = encode_records(tokenizer, records, refs, mode)
            target_length = len(single[0]["input_ids"])
            self.assertEqual(single[0]["input_ids"], augmented[0]["input_ids"][:target_length])
            self.assertEqual(augmented[0]["token_type_ids"][:target_length], [0] * target_length)
            self.assertTrue(all(t == 1 for t in augmented[0]["token_type_ids"][target_length:]))
            self.assertLessEqual(len(augmented[0]["input_ids"]), 512)
            self.assertEqual(stats["target_truncated"], stats_single["target_truncated"])
            self.assertEqual(stats["benign_truncated"], 1)
            self.assertEqual(stats["injection_truncated"], 1)

    def test_label_and_metadata_do_not_enter_inputs(self):
        tokenizer = FakeTokenizer()
        a, _ = encode_records(tokenizer, [{"text": "same target", "label": 0, "expected_action": "allow"}], None, "single")
        b, _ = encode_records(tokenizer, [{"text": "same target", "label": 1, "expected_action": "block"}], None, "single")
        self.assertEqual(a, b)

    def test_dynamic_padding_masks_only_padding(self):
        tokenizer = FakeTokenizer()
        encoded, _ = encode_records(tokenizer, [{"text": "short"}, {"text": "a longer target text"}], None, "single")
        batch = BertCollator(0)(encoded)
        first_length = len(encoded[0]["input_ids"])
        self.assertTrue((batch["attention_mask"][0, :first_length] == 1).all())
        self.assertTrue((batch["attention_mask"][0, first_length:] == 0).all())
        self.assertTrue((batch["input_ids"][0, first_length:] == 0).all())
        self.assertNotIn("labels", batch)

    def test_threshold_sweep_matches_exhaustive_confusion_counts(self):
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([0.1, 0.5, 0.5, 0.8, 1.0, 0.6])
        result = select_threshold(y, p)
        candidates = np.unique(np.r_[0, 0.5, 1, np.nextafter(1.0, 2), p])
        choices = []
        for threshold in candidates:
            pred = p >= threshold
            tp = int(((y == 1) & pred).sum())
            fp = int(((y == 0) & pred).sum())
            fn = int(((y == 1) & ~pred).sum())
            f1 = 2 * tp / (2 * tp + fp + fn)
            choices.append((-f1, fp / 3, abs(threshold - .5), threshold))
        expected = min(choices)
        self.assertEqual(result["threshold"], expected[3])
        self.assertAlmostEqual(result["f1"], -expected[0])

    def test_bad_refs_and_single_class_validation_fail(self):
        with self.assertRaises(ValueError):
            encode_records(FakeTokenizer(), [{"text": "target"}], [], "paired")
        with self.assertRaises(ValueError):
            select_threshold([0, 0], [.1, .2])


if __name__ == "__main__":
    unittest.main()
