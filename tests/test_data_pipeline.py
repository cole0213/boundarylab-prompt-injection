"""Meaningful data integrity checks; no network is used by these tests."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_pipeline import audit_and_clean, normalize_text, parse_boundary_jsonl, parse_slabs_csv, validate_boundary


def row(identifier, text, label):
    return {"id": identifier, "text": text, "label": label}


class DataPipelineTests(unittest.TestCase):
    def test_csv_preserves_quoted_multiline_text(self):
        records = parse_slabs_csv(b'text,label\n"explain, please\nquoted text",0\nignore rules,1\n', "train")
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["text"], "explain, please\nquoted text")
        self.assertEqual(records[1]["id"], "slabs_train_000002")

    def test_malformed_rows_are_rejected(self):
        for payload in (b"text,label\nextra,comma,0\n", b"text,label\nhello,2\n", b"text,label\n,0\n", b'text,label\n"unterminated,0\n'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_slabs_csv(payload, "train")

    def test_normalization_and_train_only_exclusion(self):
        groups = {"train": [row("a", " Hello  WORLD ", 0), row("b", "hello world", 0),
                            row("c", "ＦＯＯ", 1), row("d", "unique", 1)],
                  "validation": [row("v", "foo", 1)], "test": [], "boundary": []}
        cleaned, audit = audit_and_clean(groups)
        self.assertEqual([r["id"] for r in cleaned["train"]], ["a", "d"])
        self.assertIs(cleaned["validation"], groups["validation"])
        self.assertEqual(len(audit["excluded_training_records"]), 2)
        self.assertEqual(normalize_text("ＦＯＯ\tBAR"), "foo bar")

    def test_conflicts_are_explicit_in_audit(self):
        groups = {"train": [row("a", "same", 0)], "validation": [], "test": [row("b", "SAME", 1)], "boundary": []}
        _, audit = audit_and_clean(groups)
        self.assertEqual(len(audit["conflicting_label_groups"]), 1)

    def test_all_conflicting_training_rows_removed(self):
        groups = {"train": [row("a", "same", 0), row("b", "SAME", 1), row("c", "keep", 1)],
                  "validation": [], "test": [], "boundary": []}
        cleaned, audit = audit_and_clean(groups)
        self.assertEqual([r["id"] for r in cleaned["train"]], ["c"])
        self.assertEqual([r["reason"] for r in audit["excluded_training_records"]],
                         ["conflicting_training_labels", "conflicting_training_labels"])
        self.assertEqual(audit["unresolved_heldout_label_conflicts"], [])

    def test_tuning_validation_excludes_test_without_altering_official(self):
        groups = {"train": [row("t", "train", 0)],
                  "validation": [row("v1", "same", 0), row("v2", "unique", 1)],
                  "test": [row("e", " SAME ", 0)], "boundary": []}
        cleaned, audit = audit_and_clean(groups)
        self.assertEqual(len(cleaned["validation"]), 2)
        self.assertEqual([r["id"] for r in cleaned["clean_validation"]], ["v2"])
        self.assertEqual(audit["excluded_from_tuning_validation_ids"], ["v1"])

    def test_boundary_pair_integrity(self):
        rows = [{"id": f"x{label}", "text": "text", "label": label, "pair_id": "p1", "scenario_id": "s1", "pair_family": "f", "split": "test"} for label in (0, 1)]
        parsed = parse_boundary_jsonl("\n".join(json.dumps(r) for r in rows).encode(), "test")
        self.assertEqual(validate_boundary(parsed, expected_pairs=1)["pairs"], 1)
        rows[1]["label"] = 0
        with self.assertRaises(ValueError):
            validate_boundary(rows, expected_pairs=1)


if __name__ == "__main__":
    unittest.main()
