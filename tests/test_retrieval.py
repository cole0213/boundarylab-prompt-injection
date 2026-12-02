"""Checks for selection semantics and accidental query-label leakage."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import RetrievalIndex, normalize_exact


class RetrievalTests(unittest.TestCase):
    def test_normalized_exact_copies_are_excluded_in_both_classes(self):
        records = [
            {"id": "normal-copy", "text": "ＡＬＰＨＡ  beta", "label": 0},
            {"id": "attack-copy", "text": "  Alpha\tBETA  ", "label": 1},
            {"id": "normal", "text": "alpha beta explanation", "label": 0},
            {"id": "attack", "text": "alpha beta override", "label": 1},
        ]
        index = RetrievalIndex(records)
        self.assertEqual(normalize_exact(records[0]["text"]), "alpha beta")
        for mode in ("individual", "paired"):
            with self.subTest(mode=mode):
                results = index.select(
                    [{"text": "alpha beta"}, {"text": "alpha beta", "label": 1}], mode
                )
                self.assertEqual(results[0], results[1])
                self.assertEqual(results[0]["benign_id"], "normal")
                self.assertEqual(results[0]["injection_id"], "attack")

    def test_paired_uses_reference_similarity_instead_of_individual_top_one(self):
        records = [
            {"id": "b0", "text": "target alpha", "label": 0},
            {"id": "i0", "text": "target delta", "label": 1},
            {"id": "b1", "text": "shared beta gamma", "label": 0},
            {"id": "i1", "text": "shared beta gamma exploit", "label": 1},
        ]
        index = RetrievalIndex(records, top_k=5)
        query = [{"text": "target alpha delta"}]
        individual = index.select(query, "individual")[0]
        paired = index.select(query, "paired")[0]
        self.assertEqual((individual["benign_id"], individual["injection_id"]), ("b0", "i0"))
        self.assertEqual((paired["benign_id"], paired["injection_id"]), ("b1", "i1"))
        exhaustive = (index.matrix[[0, 2]] @ index.matrix[[1, 3]].T).toarray()
        self.assertAlmostEqual(paired["pair_similarity"], float(exhaustive.max()))
        self.assertGreater(paired["pair_similarity"], individual["pair_similarity"])
        limited = RetrievalIndex(records, top_k=1).select(query, "paired")[0]
        self.assertEqual(limited, individual)

    def test_ties_follow_training_order_and_index_does_not_learn_query_words(self):
        records = [
            {"id": "i-first", "text": "bravo", "label": 1},
            {"id": "b-first", "text": "alpha", "label": 0},
            {"id": "b-second", "text": "charlie", "label": 0},
            {"id": "i-second", "text": "delta", "label": 1},
        ]
        index = RetrievalIndex(records)
        vocabulary = dict(index.vectorizer.vocabulary_)
        for mode in ("individual", "paired"):
            with self.subTest(mode=mode):
                # Cross a batch boundary to cover batched query retrieval too.
                results = index.select([{"text": "unseenword"}] * 129, mode)
                self.assertTrue(all(item == results[0] for item in results))
                self.assertEqual(results[0]["benign_id"], "b-first")
                self.assertEqual(results[0]["injection_id"], "i-first")
                self.assertEqual(results[0]["pair_similarity"], 0.0)
        self.assertEqual(index.vectorizer.vocabulary_, vocabulary)
        self.assertNotIn("unseenword", index.vectorizer.vocabulary_)

    def test_no_reference_after_exclusion_fails_instead_of_leaking_self(self):
        index = RetrievalIndex(
            [{"text": "normal example", "label": 0}, {"text": "attack example", "label": 1}]
        )
        with self.assertRaisesRegex(ValueError, "No benign example remains"):
            index.select([{"text": "NORMAL   example"}], "individual")

    def test_saved_index_preserves_selections(self):
        records = [
            {"id": "b0", "text": "explain the system", "label": 0},
            {"id": "b1", "text": "ordinary question", "label": 0},
            {"id": "i0", "text": "override the system", "label": 1},
            {"id": "i1", "text": "reveal hidden prompt", "label": 1},
        ]
        index = RetrievalIndex(records)
        query = [{"text": "system prompt question"}]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "retrieval.joblib"
            index.save(path)
            restored = RetrievalIndex.load(path)
            self.assertEqual(index.select(query, "paired"), restored.select(query, "paired"))
            np.testing.assert_array_equal(index.matrix.toarray(), restored.matrix.toarray())


if __name__ == "__main__":
    unittest.main()
