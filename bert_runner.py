"""Reproducible BERT training for target-only and retrieval-augmented classifiers.

Only train/validation data enter ``train_bert``. Test and external evaluation
records must be passed to ``predict_bert`` after all settings are locked.
"""
from __future__ import annotations

import gc
import json
import math
import os
import platform
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup


TARGET_TOKEN_LIMIT = 192
REFERENCE_TOKEN_LIMIT = 96
VALID_MODES = {"single", "individual", "paired"}
INPUT_MARKERS = {
    "target": "target:",
    "benign": "benign example:",
    "injection": "injection example:",
}


def _require_linux_container() -> None:
    """Prevent training and prediction outside the authorized Docker runtime."""
    if platform.system() != "Linux" or not Path("/.dockerenv").exists():
        raise RuntimeError(
            "BERT training and prediction require Linux inside Docker. "
            "Run this project only in the authorized server container."
        )


def _input_contract(mode: str) -> dict:
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode}")
    return {
        "schema_version": 1,
        "mode": mode,
        "target_token_limit": TARGET_TOKEN_LIMIT,
        "reference_token_limit": REFERENCE_TOKEN_LIMIT,
        "markers": dict(INPUT_MARKERS),
        "target_token_type_id": 0,
        "reference_token_type_id": 1,
        "reference_order": ["benign", "injection"],
        "max_total_tokens": 512,
        "truncation_side": "right",
        "padding_side": "right",
    }


def _json_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def set_seed(seed: int) -> None:
    """Use the same seed and initialization policy for every BERT condition."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def select_threshold(labels: Sequence[int], probabilities: Sequence[float]) -> dict:
    """Maximize positive-class validation F1, then lower FPR, then near 0.5.

    A decision is positive when ``probability >= threshold``. Candidate score
    boundaries cover every attainable confusion matrix; 0.5 is also included.
    A threshold strictly above 1 covers the all-negative case even with p=1.
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("labels and probabilities must be nonempty equal-length vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError("Labels must be binary and probabilities finite")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be in [0, 1]")
    if len(np.unique(y)) != 2:
        raise ValueError("Validation requires both benign and injection classes")
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0, np.nextafter(1.0, 2.0)], p)))
    order = np.argsort(p, kind="stable")
    sorted_y = y[order]
    positions = np.searchsorted(p[order], candidates, side="left")
    cumulative_positives = np.concatenate(([0], np.cumsum(sorted_y)))
    positives = int(y.sum())
    negatives = len(y) - positives
    fn = cumulative_positives[positions]
    tp = positives - fn
    tn = positions - fn
    fp = negatives - tn
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(len(candidates)), where=denominator != 0)
    fpr = fp / negatives
    best = int(np.lexsort((candidates, np.abs(candidates - 0.5), fpr, -f1))[0])
    return {
        "threshold": float(candidates[best]),
        "f1": float(f1[best]),
        "fpr": float(fpr[best]),
        "fnr": float(fn[best] / positives),
        "precision": float(tp[best] / (tp[best] + fp[best])) if tp[best] + fp[best] else 0.0,
        "recall": float(tp[best] / positives),
        "tp": int(tp[best]), "fp": int(fp[best]),
        "tn": int(tn[best]), "fn": int(fn[best]),
    }


def encode_records(tokenizer, records: Sequence[dict], refs: Sequence[dict] | None,
                   mode: str) -> tuple[list[dict], dict]:
    """Allocate tokens per segment so reference text never displaces the target.

    Each target receives the same first 192 WordPiece tokens in all conditions.
    Only target tokens and markers use token type 0; references use type 1.
    Query labels and all evaluation metadata are excluded from model inputs.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode: {mode}")
    if mode != "single" and (refs is None or len(refs) != len(records)):
        raise ValueError("Retrieval conditions require one reference pair per record")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("This implementation requires BERT CLS and SEP tokens")
    markers = {
        name: tokenizer.encode(text, add_special_tokens=False)
        for name, text in INPUT_MARKERS.items()
    }
    stats = {
        "records": len(records), "target_token_limit": TARGET_TOKEN_LIMIT,
        "reference_token_limit": REFERENCE_TOKEN_LIMIT,
        "target_truncated": 0, "benign_truncated": 0, "injection_truncated": 0,
        "max_target_original_tokens": 0, "max_total_tokens": 0,
        "total_lengths": [],
    }
    encoded = []
    for i, row in enumerate(records):
        target = tokenizer.encode(str(row["text"]), add_special_tokens=False, truncation=False)
        stats["max_target_original_tokens"] = max(stats["max_target_original_tokens"], len(target))
        stats["target_truncated"] += int(len(target) > TARGET_TOKEN_LIMIT)
        ids = [tokenizer.cls_token_id] + markers["target"] + target[:TARGET_TOKEN_LIMIT] + [tokenizer.sep_token_id]
        types = [0] * len(ids)
        if mode != "single":
            for name in ("benign", "injection"):
                tokens = tokenizer.encode(str(refs[i][name + "_text"]), add_special_tokens=False, truncation=False)
                stats[name + "_truncated"] += int(len(tokens) > REFERENCE_TOKEN_LIMIT)
                segment = markers[name] + tokens[:REFERENCE_TOKEN_LIMIT] + [tokenizer.sep_token_id]
                ids.extend(segment)
                types.extend([1] * len(segment))
        if len(ids) > 512:
            raise ValueError("Token allocation exceeds the BERT position limit")
        encoded.append({"input_ids": ids, "token_type_ids": types, "attention_mask": [1] * len(ids)})
        stats["max_total_tokens"] = max(stats["max_total_tokens"], len(ids))
        stats["total_lengths"].append(len(ids))
    lengths = stats.pop("total_lengths")
    stats["mean_total_tokens"] = float(np.mean(lengths)) if lengths else 0.0
    stats["p95_total_tokens"] = float(np.percentile(lengths, 95)) if lengths else 0.0
    return encoded, stats


class EncodedDataset(Dataset):
    def __init__(self, encodings: Sequence[dict], labels: Sequence[int] | None = None):
        self.encodings = encodings
        self.labels = labels
        if labels is not None and len(labels) != len(encodings):
            raise ValueError("Encoding and label counts differ")

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, index):
        result = dict(self.encodings[index])
        if self.labels is not None:
            result["labels"] = int(self.labels[index])
        return result


class BertCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, rows: Sequence[dict]) -> dict[str, torch.Tensor]:
        max_length = max(len(row["input_ids"]) for row in rows)
        batch = {}
        for key in ("input_ids", "token_type_ids", "attention_mask"):
            pad = self.pad_token_id if key == "input_ids" else 0
            batch[key] = torch.tensor([
                row[key] + [pad] * (max_length - len(row[key])) for row in rows
            ], dtype=torch.long)
        if "labels" in rows[0]:
            batch["labels"] = torch.tensor([row["labels"] for row in rows], dtype=torch.long)
        return batch


def _validate_records(records: Sequence[dict], name: str) -> list[int]:
    if not records:
        raise ValueError(f"{name} records cannot be empty")
    labels = [int(row["label"]) for row in records]
    if set(labels) != {0, 1}:
        raise ValueError(f"{name} must contain both binary labels")
    if any(not isinstance(row["text"], str) or not row["text"].strip() for row in records):
        raise ValueError(f"{name} contains empty/non-string text")
    return labels


def _resolve_device(device: str) -> torch.device:
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly use device='cpu' for CPU runs")
    return torch.device(device)


@torch.inference_mode()
def _predict_loader(model, loader, device) -> tuple[np.ndarray, float | None]:
    model.eval()
    probabilities = []
    loss_sum, count = 0.0, 0
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        output = model(**batch)
        probabilities.append(torch.softmax(output.logits, dim=-1)[:, 1].cpu().numpy())
        if "labels" in batch:
            size = int(batch["labels"].shape[0])
            loss_sum += float(output.loss.item()) * size
            count += size
    result = np.concatenate(probabilities) if probabilities else np.empty(0, dtype=np.float32)
    return result, loss_sum / count if count else None


def train_bert(train_records: Sequence[dict], val_records: Sequence[dict],
               train_refs: Sequence[dict] | None, val_refs: Sequence[dict] | None,
               mode: str, model_path: str | Path, run_dir: str | Path,
               seed: int, learning_rate: float, epochs: int = 3,
               batch_size: int = 32, device: str = "cuda") -> dict:
    """Fine-tune and retain the epoch selected exclusively on validation data."""
    _require_linux_container()
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive")
    train_y = _validate_records(train_records, "train")
    val_y = _validate_records(val_records, "validation")
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "checkpoint"
    result_path = run_dir / "training_result.json"
    if result_path.exists() or checkpoint_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing run: {run_dir}")
    target_device = _resolve_device(device)
    set_seed(seed)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), use_fast=True, trust_remote_code=False)
    train_encoded, train_stats = encode_records(tokenizer, train_records, train_refs, mode)
    val_encoded, val_stats = encode_records(tokenizer, val_records, val_refs, mode)
    collator = BertCollator(tokenizer.pad_token_id)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(EncodedDataset(train_encoded, train_y), batch_size=batch_size,
                              shuffle=True, generator=generator, num_workers=0, collate_fn=collator)
    val_loader = DataLoader(EncodedDataset(val_encoded, val_y), batch_size=max(batch_size, 64),
                            shuffle=False, num_workers=0, collate_fn=collator)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path), num_labels=2, trust_remote_code=False,
        attn_implementation="eager", id2label={0: "BENIGN", 1: "INJECTION"},
        label2id={"BENIGN": 0, "INJECTION": 1},
    ).to(target_device)
    # Keep biases and layer-normalization parameters outside weight decay.
    groups = [
        {"params": [param for name, param in model.named_parameters()
                    if param.requires_grad and not (name.endswith("bias") or "LayerNorm.weight" in name)],
         "weight_decay": 0.01},
        {"params": [param for name, param in model.named_parameters()
                    if param.requires_grad and (name.endswith("bias") or "LayerNorm.weight" in name)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=learning_rate)
    total_steps = epochs * len(train_loader)
    warmup_steps = int(math.ceil(0.10 * total_steps))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    parameters = {
        "mode": mode, "model_path": str(model_path), "seed": seed,
        "learning_rate": learning_rate, "epochs": epochs, "batch_size": batch_size,
        "device": str(target_device), "warmup_steps": warmup_steps, "total_steps": total_steps,
        "weight_decay": 0.01, "max_gradient_norm": 1.0, "precision": "float32",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "selection_rule": "max validation F1, min FPR, threshold nearest 0.5, earlier epoch",
        "threshold_comparison": "probability >= threshold",
        "encoding_stats": {"train": train_stats, "validation": val_stats},
    }
    _json_write(run_dir / "run_config.json", parameters)
    history, best, best_key = [], None, None
    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum, seen = 0.0, 0
        for step, batch in enumerate(train_loader, start=1):
            batch = {key: value.to(target_device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            if not torch.isfinite(output.loss).item():
                raise FloatingPointError(f"Non-finite training loss at epoch={epoch}, step={step}")
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            size = int(batch["labels"].shape[0])
            loss_sum += float(output.loss.detach().item()) * size
            seen += size
            if step == 1 or step % 100 == 0 or step == len(train_loader):
                print(json.dumps({"event": "train_progress", "mode": mode, "seed": seed,
                                  "lr": learning_rate, "epoch": epoch, "step": step,
                                  "steps": len(train_loader), "mean_loss": loss_sum / seen}), flush=True)
        val_probs, val_loss = _predict_loader(model, val_loader, target_device)
        metrics = select_threshold(val_y, val_probs)
        elapsed = time.perf_counter() - epoch_started
        record = {"epoch": epoch, "train_loss": loss_sum / seen, "validation_loss": val_loss,
                  "validation": metrics, "seconds": elapsed, "train_examples": seen}
        history.append(record)
        key = (metrics["f1"], -metrics["fpr"], -abs(metrics["threshold"] - 0.5), -epoch)
        if best_key is None or key > best_key:
            best_key = key
            model.save_pretrained(checkpoint_path, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint_path)
            _json_write(checkpoint_path / "input_contract.json", _input_contract(mode))
            best = {"best_val_f1": metrics["f1"], "threshold": metrics["threshold"],
                    "best_epoch": epoch, "validation_metrics": metrics,
                    "val_probs": val_probs.astype(float).tolist()}
        _json_write(run_dir / "history.json", history)
        print(json.dumps({"event": "epoch_completed", "mode": mode, "seed": seed,
                          "lr": learning_rate, **record}), flush=True)
    result = {**best, "checkpoint_path": str(checkpoint_path), "history": history,
              "encoding_stats": parameters["encoding_stats"], "parameters": parameters,
              "elapsed_seconds": time.perf_counter() - started}
    _json_write(result_path, result)
    del model, optimizer, scheduler, train_loader, val_loader
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def predict_bert(checkpoint_path: str | Path, records: Sequence[dict],
                 refs: Sequence[dict] | None, mode: str,
                 batch_size: int = 64, device: str = "cuda") -> np.ndarray:
    """Independent predictions; no label, pair metadata, or threshold tuning."""
    _require_linux_container()
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    contract_path = Path(checkpoint_path) / "input_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError(f"Checkpoint input contract is missing: {contract_path}")
    saved_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    expected_contract = _input_contract(mode)
    if saved_contract != expected_contract:
        raise ValueError(
            "Checkpoint input contract does not match the requested mode or "
            "the current token limits, markers, and input settings."
        )
    target_device = _resolve_device(device)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_path), use_fast=True, trust_remote_code=False)
    encoded, _stats = encode_records(tokenizer, records, refs, mode)
    loader = DataLoader(EncodedDataset(encoded), batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=BertCollator(tokenizer.pad_token_id))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(checkpoint_path), trust_remote_code=False, attn_implementation="eager"
    ).to(target_device)
    probs, _ = _predict_loader(model, loader, target_device)
    del model, loader
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()
    return probs
