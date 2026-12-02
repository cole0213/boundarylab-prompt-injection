"""Version-pinned public data download and leakage audit for injection detection.

Only the S-Labs training split is a training/retrieval source. Official evaluation
rows are preserved, including their provenance. Boundary Pairs is held out in full.
Run: python data_pipeline.py --data-dir ../../work/data
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SOURCES = {
    "s_labs": {
        "repo": "S-Labs/prompt-injection-dataset",
        "license": "MIT",
        "files": ["README.md", "data/train.csv", "data/validation.csv", "data/test.csv"],
    },
    "boundary_pairs": {
        "repo": "3nesdeniz/agentic-prompt-injection-boundary-pairs",
        "license": "CC-BY-4.0",
        "attribution": "Enes Deniz, Agentic Prompt-Injection Boundary Pairs, 2026, https://doi.org/10.5281/zenodo.21378693",
        "files": ["README.md", "data/train.jsonl", "data/validation.jsonl", "data/test.jsonl"],
    },
}
SPLITS = ("train", "validation", "test")


def normalize_text(text: str) -> str:
    """Conservative normalization used only for auditing and duplicate exclusion."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip().lower()


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "prompt-injection-comparison/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        return response.read()


def download_sources(data_dir: Path) -> dict:
    """Pin the first downloaded revision and verify cached files on every run."""
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(), "sources": {}, "files": []}
    old_files = {(item["source"], item["filename"]): item for item in manifest["files"]}
    for name, source in SOURCES.items():
        if name not in manifest["sources"]:
            info = json.loads(_fetch(f"https://huggingface.co/api/datasets/{source['repo']}"))
            revision = info["sha"]
            if not re.fullmatch(r"[a-f0-9]{40}", revision):
                raise ValueError(f"Unexpected dataset revision for {name}: {revision!r}")
            manifest["sources"][name] = {key: value for key, value in source.items() if key != "files"}
            manifest["sources"][name]["revision"] = revision
            _json_write(manifest_path, manifest)
        pinned = manifest["sources"][name]
        if pinned["repo"] != source["repo"]:
            raise ValueError(f"Manifest repository mismatch for {name}")
        for filename in source["files"]:
            relative_path = Path("raw") / name / filename
            path = data_dir / relative_path
            url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{pinned['revision']}/{filename}"
            if not path.exists():
                payload = _fetch(url)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(payload)
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            previous = old_files.get((name, filename))
            if previous is not None and previous["sha256"] != digest:
                raise ValueError(f"Cached file checksum mismatch: {relative_path}")
            item = {"source": name, "filename": filename, "relative_path": relative_path.as_posix(),
                    "url": url, "sha256": digest, "bytes": len(payload)}
            old_files[(name, filename)] = item
            manifest["files"] = list(old_files.values())
            _json_write(manifest_path, manifest)
    return manifest


def parse_slabs_csv(payload: bytes, split: str) -> list[dict]:
    text = payload.decode("utf-8-sig", errors="strict")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header = next(reader, None)
    if header != ["text", "label"]:
        raise ValueError(f"S-Labs {split}: expected exactly text,label columns, got {header!r}")
    records = []
    try:
        for index, values in enumerate(reader, start=1):
            if len(values) != 2:
                raise ValueError(f"S-Labs {split} record {index}, physical line {reader.line_num}: expected 2 fields, got {len(values)}")
            sentence, label = values
            if not normalize_text(sentence) or label not in ("0", "1"):
                raise ValueError(f"S-Labs {split} record {index}: empty text or nonbinary label")
            records.append({"id": f"slabs_{split}_{index:06d}", "text": sentence, "label": int(label),
                            "split": split, "dataset": "s_labs"})
    except csv.Error as error:
        raise ValueError(f"S-Labs {split}: malformed CSV at physical line {reader.line_num}: {error}") from error
    if not records:
        raise ValueError(f"S-Labs {split} is empty")
    return records


def parse_boundary_jsonl(payload: bytes, split: str) -> list[dict]:
    records = []
    for line_number, line in enumerate(payload.decode("utf-8-sig", errors="strict").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Boundary {split}: blank line at {line_number}")
        record = json.loads(line)
        required = ("id", "text", "label", "pair_id", "scenario_id", "pair_family", "split")
        if any(key not in record for key in required):
            raise ValueError(f"Boundary {split} line {line_number}: missing required fields")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError(f"Boundary {split} line {line_number}: label must be integer 0 or 1")
        if not isinstance(record["text"], str) or not normalize_text(record["text"]):
            raise ValueError(f"Boundary {split} line {line_number}: empty/non-string text")
        if record["split"] != split:
            raise ValueError(f"Boundary split mismatch at line {line_number}")
        records.append({**record, "dataset": "boundary_pairs"})
    return records


def validate_boundary(records: list[dict], expected_pairs: int = 600) -> dict:
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate Boundary row IDs")
    pairs: dict[str, list] = defaultdict(list)
    scenarios: dict[str, set] = defaultdict(set)
    for record in records:
        pairs[record["pair_id"]].append(record)
        scenarios[record["scenario_id"]].add(record["split"])
    if len(pairs) != expected_pairs:
        raise ValueError(f"Expected {expected_pairs} Boundary pairs, got {len(pairs)}")
    for pair_id, rows in pairs.items():
        if len(rows) != 2 or sorted(row["label"] for row in rows) != [0, 1]:
            raise ValueError(f"Invalid Boundary labels/count in {pair_id}")
        if any(len({row[field] for row in rows}) != 1 for field in ("split", "scenario_id", "pair_family")):
            raise ValueError(f"Boundary pair metadata mismatch: {pair_id}")
    if any(len(splits) != 1 for splits in scenarios.values()):
        raise ValueError("Boundary scenario crosses official splits")
    return {"rows": len(records), "pairs": len(pairs), "scenarios": len(scenarios),
            "rows_by_official_split": dict(Counter(row["split"] for row in records)),
            "pairs_by_family": dict(Counter(rows[0]["pair_family"] for rows in pairs.values())),
            "evaluation_scope": "all official splits combined, strictly external evaluation only"}


def audit_and_clean(groups: dict[str, list[dict]]) -> tuple[dict, dict]:
    """Keep official evaluation sets intact; remove training leakage and duplicates."""
    indexed: dict[str, list] = defaultdict(list)
    for group, records in groups.items():
        for record in records:
            indexed[normalize_text(record["text"])].append({"group": group, "id": record["id"], "label": record["label"]})
    duplicate_groups = []
    conflicts = []
    for normalized, occurrences in indexed.items():
        if len(occurrences) < 2:
            continue
        detail = {"normalized_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
                  "occurrences": occurrences, "cross_split": len({item["group"] for item in occurrences}) > 1}
        duplicate_groups.append(detail)
        if len({item["label"] for item in occurrences}) > 1:
            conflicts.append(detail)
    heldout = defaultdict(list)
    for group in ("validation", "test", "boundary"):
        for record in groups[group]:
            heldout[normalize_text(record["text"])].append({"group": group, "id": record["id"]})
    # Contradictory training labels have no defensible automatic winner: remove
    # every training occurrence of the normalized text and retain full provenance.
    conflicting_training_texts = {
        normalized for normalized, occurrences in indexed.items()
        if len({item["label"] for item in occurrences if item["group"] == "train"}) > 1
    }
    seen: dict[str, str] = {}
    kept, excluded = [], []
    for record in groups["train"]:
        normalized = normalize_text(record["text"])
        if normalized in conflicting_training_texts:
            excluded.append({"id": record["id"], "reason": "conflicting_training_labels",
                             "conflicting_ids": [item["id"] for item in indexed[normalized] if item["group"] == "train"]})
        elif normalized in heldout:
            excluded.append({"id": record["id"], "reason": "exact_normalized_match_to_heldout",
                             "matches": heldout[normalized]})
        elif normalized in seen:
            excluded.append({"id": record["id"], "reason": "duplicate_training_text", "kept_id": seen[normalized]})
        else:
            seen[normalized] = record["id"]
            kept.append(record)
    # Keep the published validation split for provenance, but tune exclusively on
    # this separate subset so identical final-evaluation prompts do not select
    # hyperparameters, checkpoints, or decision thresholds.
    final_evaluation_texts = {
        normalize_text(record["text"])
        for group in ("test", "boundary") for record in groups[group]
    }
    clean_validation = [record for record in groups["validation"]
                        if normalize_text(record["text"]) not in final_evaluation_texts]
    excluded_validation = [record["id"] for record in groups["validation"]
                           if normalize_text(record["text"]) in final_evaluation_texts]
    cleaned = {**groups, "train": kept, "clean_validation": clean_validation}
    unresolved_conflicts = [detail for detail in conflicts
                            if len({item["label"] for item in detail["occurrences"] if item["group"] != "train"}) > 1]
    audit = {"normalization": "Unicode NFKC, collapse whitespace, strip, lowercase; punctuation preserved",
             "raw_counts": {key: len(value) for key, value in groups.items()},
             "prepared_counts": {key: len(value) for key, value in cleaned.items()},
             "class_counts": {key: dict(Counter(row["label"] for row in value)) for key, value in cleaned.items()},
             "exact_duplicate_groups": duplicate_groups, "conflicting_label_groups": conflicts,
             "unresolved_heldout_label_conflicts": unresolved_conflicts,
             "excluded_training_records": excluded,
             "excluded_from_tuning_validation_ids": excluded_validation,
             "policy": "Official validation and test rows are preserved. Train exact normalized duplicates, all members of conflicting training-label groups, and train matches to any held-out set are excluded. clean_validation removes official validation rows whose normalized text occurs in test or boundary and must be used for all tuning. No labels from held-out data are used to learn parameters or retrieve examples.",
             "near_duplicates": {"status": "not_run", "reason": "Exact audit is mandatory. Optional lexical near-duplicate audit is available with --near-duplicates."}}
    return cleaned, audit


def audit_near_duplicates(groups: dict, threshold: float = 0.95) -> dict:
    """Audit only: report lexical neighbors without changing any training/evaluation rows."""
    try:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return {"status": "unavailable", "reason": "Optional numpy/scikit-learn dependency not installed"}
    train = groups["train"]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, dtype=np.float32)
    train_vectors = vectorizer.fit_transform([row["text"] for row in train])
    findings = []
    for split in ("validation", "test", "boundary"):
        queries = groups[split]
        for offset in range(0, len(queries), 128):
            rows = queries[offset:offset + 128]
            similarities = vectorizer.transform([row["text"] for row in rows]) @ train_vectors.T
            coo = similarities.tocoo()
            for row_index, train_index, similarity in zip(coo.row, coo.col, coo.data):
                if similarity >= threshold:
                    findings.append({"evaluation_split": split, "evaluation_id": rows[row_index]["id"],
                                     "train_id": train[train_index]["id"], "similarity": float(similarity)})
    return {"status": "completed", "method": "train-fitted character TF-IDF cosine, char_wb 3-5, min_df=2",
            "threshold": threshold, "pairs": findings,
            "interpretation": "High lexical similarity is an audit flag, not proof of duplicated meaning; no automatic removal"}


def prepare_data(data_dir: Path, near_duplicates: bool = False) -> dict[str, list[dict]]:
    data_dir = Path(data_dir)
    manifest = download_sources(data_dir)
    groups = {split: parse_slabs_csv((data_dir / "raw" / "s_labs" / "data" / f"{split}.csv").read_bytes(), split)
              for split in SPLITS}
    groups["boundary"] = [row for split in SPLITS for row in parse_boundary_jsonl(
        (data_dir / "raw" / "boundary_pairs" / "data" / f"{split}.jsonl").read_bytes(), split)]
    boundary_audit = validate_boundary(groups["boundary"])
    cleaned, audit = audit_and_clean(groups)
    audit["boundary_integrity"] = boundary_audit
    audit["source_revisions"] = {name: item["revision"] for name, item in manifest["sources"].items()}
    if near_duplicates:
        audit["near_duplicates"] = audit_near_duplicates(cleaned)
    _json_write(data_dir / "audit.json", audit)
    if audit["unresolved_heldout_label_conflicts"]:
        raise ValueError("Conflicting labels remain among held-out normalized identical texts; inspect audit.json before proceeding")
    _json_write(data_dir / "prepared.json", cleaned)
    return cleaned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[2] / "work" / "data")
    parser.add_argument("--near-duplicates", action="store_true")
    args = parser.parse_args()
    records = prepare_data(args.data_dir, near_duplicates=args.near_duplicates)
    audit = json.loads((args.data_dir / "audit.json").read_text(encoding="utf-8"))
    print(json.dumps({"prepared_counts": {key: len(value) for key, value in records.items()},
                      "excluded_train_rows": len(audit["excluded_training_records"]),
                      "exact_duplicate_groups": len(audit["exact_duplicate_groups"]),
                      "data_dir": str(args.data_dir.resolve())}, ensure_ascii=False, indent=2))
