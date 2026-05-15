#!/usr/bin/env python3
"""
Transform an existing synthetic dataset split without regenerating questions.

Policy:
- Evaluation set: 30 random moderate + 30 random difficult questions
- Training set: all easy + remaining moderate + remaining difficult

This rewrites split artifacts in-place and creates .bak backups first.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass
class SplitResult:
    total_questions: int
    easy_total: int
    moderate_total: int
    difficult_total: int
    easy_eval: int
    moderate_eval: int
    difficult_eval: int
    easy_train: int
    moderate_train: int
    difficult_train: int
    evaluation_count: int
    training_count: int


def _read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _backup(path: Path, suffix: str) -> Path:
    backup_path = path.with_name(f"{path.name}.{suffix}.bak")
    shutil.copy2(path, backup_path)
    return backup_path


def _require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def _build_new_split(
    easy: List[Dict[str, Any]],
    moderate: List[Dict[str, Any]],
    difficult: List[Dict[str, Any]],
    seed: int,
    moderate_eval_target: int,
    difficult_eval_target: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]], SplitResult]:
    rng = random.Random(seed)

    moderate_shuffled = moderate.copy()
    difficult_shuffled = difficult.copy()
    rng.shuffle(moderate_shuffled)
    rng.shuffle(difficult_shuffled)

    moderate_eval_n = min(moderate_eval_target, len(moderate_shuffled))
    difficult_eval_n = min(difficult_eval_target, len(difficult_shuffled))

    moderate_eval = moderate_shuffled[:moderate_eval_n]
    difficult_eval = difficult_shuffled[:difficult_eval_n]
    moderate_train = moderate_shuffled[moderate_eval_n:]
    difficult_train = difficult_shuffled[difficult_eval_n:]

    easy_eval: List[Dict[str, Any]] = []
    easy_train = easy.copy()

    evaluation_set = moderate_eval + difficult_eval
    training_set = easy_train + moderate_train + difficult_train

    counts = SplitResult(
        total_questions=len(easy) + len(moderate) + len(difficult),
        easy_total=len(easy),
        moderate_total=len(moderate),
        difficult_total=len(difficult),
        easy_eval=len(easy_eval),
        moderate_eval=len(moderate_eval),
        difficult_eval=len(difficult_eval),
        easy_train=len(easy_train),
        moderate_train=len(moderate_train),
        difficult_train=len(difficult_train),
        evaluation_count=len(evaluation_set),
        training_count=len(training_set),
    )

    per_difficulty = {
        "easy_eval": easy_eval,
        "moderate_eval": moderate_eval,
        "difficult_eval": difficult_eval,
        "easy_train": easy_train,
        "moderate_train": moderate_train,
        "difficult_train": difficult_train,
    }

    return training_set, evaluation_set, per_difficulty, counts


def _resolve_paths(workflow_result: Dict[str, Any], workflow_dir: Path) -> Dict[str, Path]:
    synthetic = workflow_result.get("synthetic_dataset", {})
    file_map = synthetic.get("synthetic_dataset_files", {})
    if not file_map:
        raise ValueError("workflow_result.json has no synthetic_dataset.synthetic_dataset_files")

    required_keys = [
        "easy",
        "moderate",
        "difficult",
        "evaluation_set",
        "training_set",
        "legacy_training_set",
        "legacy_evaluation_set",
        "easy_training",
        "moderate_training",
        "difficult_training",
        "easy_evaluation",
        "moderate_evaluation",
        "difficult_evaluation",
    ]
    missing = [k for k in required_keys if k not in file_map]
    if missing:
        raise ValueError(f"Missing synthetic dataset file keys in metadata: {missing}")

    resolved: Dict[str, Path] = {}
    for key, raw in file_map.items():
        p = Path(raw)
        if p.is_absolute():
            resolved[key] = p
            continue

        candidates = [
            Path.cwd() / p,
            workflow_dir.parent / p,
            workflow_dir / p,
        ]
        chosen = None
        for candidate in candidates:
            if candidate.exists():
                chosen = candidate
                break
        resolved[key] = chosen if chosen is not None else (Path.cwd() / p)

    for key in required_keys:
        _require_file(resolved[key])

    return resolved


def transform_workflow(
    workflow_id: str,
    workflow_root: Path,
    seed: int,
    moderate_eval_target: int,
    difficult_eval_target: int,
) -> SplitResult:
    workflow_dir = workflow_root / workflow_id
    workflow_result_path = workflow_dir / "workflow_result.json"
    _require_file(workflow_result_path)

    workflow_result = _read_json(workflow_result_path)
    paths = _resolve_paths(workflow_result, workflow_dir)

    easy = _read_json(paths["easy"])
    moderate = _read_json(paths["moderate"])
    difficult = _read_json(paths["difficult"])
    if not isinstance(easy, list) or not isinstance(moderate, list) or not isinstance(difficult, list):
        raise ValueError("Difficulty files must contain JSON lists")

    training_set, evaluation_set, per_diff, counts = _build_new_split(
        easy=easy,
        moderate=moderate,
        difficult=difficult,
        seed=seed,
        moderate_eval_target=moderate_eval_target,
        difficult_eval_target=difficult_eval_target,
    )

    if counts.training_count + counts.evaluation_count != counts.total_questions:
        raise RuntimeError("Split consistency check failed: train + eval != total")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    rewrite_targets: Dict[str, Any] = {
        "evaluation_set": evaluation_set,
        "training_set": training_set,
        "legacy_training_set": training_set,
        "legacy_evaluation_set": evaluation_set,
        "easy_training": per_diff["easy_train"],
        "moderate_training": per_diff["moderate_train"],
        "difficult_training": per_diff["difficult_train"],
        "easy_evaluation": per_diff["easy_eval"],
        "moderate_evaluation": per_diff["moderate_eval"],
        "difficult_evaluation": per_diff["difficult_eval"],
    }

    for key, data in rewrite_targets.items():
        target_path = paths[key]
        _backup(target_path, stamp)
        _write_json(target_path, data)

    synthetic_meta = workflow_result.setdefault("synthetic_dataset", {})
    synthetic_meta["evaluation_count"] = counts.evaluation_count
    synthetic_meta["training_count"] = counts.training_count
    synthetic_meta["target_questions"] = 60
    synthetic_meta["target_achieved"] = counts.total_questions >= 60
    synthetic_meta["generated_at"] = datetime.now().isoformat()

    _backup(workflow_result_path, stamp)
    _write_json(workflow_result_path, workflow_result)

    status_path = workflow_root / f"workflow_status_{workflow_id}.json"
    if status_path.exists():
        status_json = _read_json(status_path)
        if not isinstance(status_json, dict):
            status_json = {}
        status_json.setdefault("synthetic_dataset", {})
        status_json["synthetic_dataset"].update(
            {
                "evaluation_count": counts.evaluation_count,
                "training_count": counts.training_count,
                "target_questions": 60,
                "target_achieved": counts.total_questions >= 60,
                "generated_at": datetime.now().isoformat(),
            }
        )
        _backup(status_path, stamp)
        _write_json(status_path, status_json)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Transform existing synthetic dataset split in-place.")
    parser.add_argument("--workflow-id", required=True, help="Workflow ID to transform")
    parser.add_argument(
        "--workflow-root",
        default="workflow_results",
        help="Workflow results root directory (default: workflow_results)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--moderate-eval", type=int, default=30, help="Moderate eval count target")
    parser.add_argument("--difficult-eval", type=int, default=30, help="Difficult eval count target")
    args = parser.parse_args()

    counts = transform_workflow(
        workflow_id=args.workflow_id,
        workflow_root=Path(args.workflow_root),
        seed=args.seed,
        moderate_eval_target=args.moderate_eval,
        difficult_eval_target=args.difficult_eval,
    )

    print("Transformation complete:")
    print(f"  Total questions: {counts.total_questions}")
    print(
        "  Evaluation: "
        f"{counts.evaluation_count} "
        f"(easy={counts.easy_eval}, moderate={counts.moderate_eval}, difficult={counts.difficult_eval})"
    )
    print(
        "  Training:   "
        f"{counts.training_count} "
        f"(easy={counts.easy_train}, moderate={counts.moderate_train}, difficult={counts.difficult_train})"
    )


if __name__ == "__main__":
    main()
