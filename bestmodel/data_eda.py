"""Lightweight train-start EDA for remote runs.

The training job often runs where raw data cannot be inspected directly. This
module samples the same Parquet row-group split used by training, logs key
statistics, and writes CSV/JSON artifacts under ``log_dir/eda``. All remote
visible diagnostics are emitted through logging so job logs can be copied
directly for analysis.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq


PAIR_USER_FIDS = (62, 63, 64, 65, 66)
ITEM_CANDIDATE_FIDS = (11, 16)


RowGroupRef = Tuple[str, int, int]


def _list_parquet_files(data_dir: str) -> List[str]:
    import glob

    if os.path.isdir(data_dir):
        return sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if data_dir.endswith(".parquet") and os.path.exists(data_dir):
        return [data_dir]
    return []


def _list_row_groups(data_dir: str) -> List[RowGroupRef]:
    row_groups: List[RowGroupRef] = []
    for path in _list_parquet_files(data_dir):
        parquet = pq.ParquetFile(path)
        for idx in range(parquet.metadata.num_row_groups):
            row_groups.append((path, idx, parquet.metadata.row_group(idx).num_rows))
    return row_groups


def _split_row_groups(
    row_groups: Sequence[RowGroupRef],
    valid_ratio: float,
    train_ratio: float,
) -> Tuple[List[RowGroupRef], List[RowGroupRef]]:
    total_rgs = len(row_groups)
    if total_rgs == 0:
        return [], []

    n_valid_rgs = max(1, int(total_rgs * valid_ratio))
    n_train_rgs = total_rgs - n_valid_rgs
    if train_ratio < 1.0:
        n_train_rgs = max(1, int(n_train_rgs * train_ratio))

    return list(row_groups[:n_train_rgs]), list(row_groups[n_train_rgs:])


def _selected_columns(schema_names: Sequence[str]) -> List[str]:
    names = set(schema_names)
    wanted = {"timestamp", "label_type", "label", "user_id", "item_id"}
    wanted.update({"item_feature", "user_feature", "seq_feature"})
    for fid in ITEM_CANDIDATE_FIDS:
        wanted.add(f"item_int_feats_{fid}")
    for fid in PAIR_USER_FIDS:
        wanted.add(f"user_int_feats_{fid}")
        wanted.add(f"user_dense_feats_{fid}")
    wanted.update(name for name in names if name.endswith("_len"))
    return [name for name in schema_names if name in wanted]


def _read_rows(row_groups: Sequence[RowGroupRef], max_rows: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    remaining = max_rows
    for path, rg_idx, _ in row_groups:
        if remaining <= 0:
            break
        parquet = pq.ParquetFile(path)
        columns = _selected_columns(parquet.schema_arrow.names)
        table = parquet.read_row_group(rg_idx, columns=columns)
        if table.num_rows > remaining:
            table = table.slice(0, remaining)
        rows.extend(table.to_pylist())
        remaining -= table.num_rows
    return rows


def _label_type(row: Dict[str, Any]) -> int:
    if "label_type" in row and row["label_type"] is not None:
        return int(row["label_type"])
    label = row.get("label")
    if isinstance(label, list) and label:
        return int(label[0].get("action_type") or 0)
    return 0


def _as_positive_int(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, list):
        return int(any(_as_positive_int(v) > 0 for v in value))
    try:
        return int(float(value) > 0)
    except (TypeError, ValueError):
        return 0


def _raw_feature_has_fid(row: Dict[str, Any], group: str, fid: int) -> bool:
    features = row.get(group)
    if not isinstance(features, list):
        return False
    for feature in features:
        if int(feature.get("feature_id") or -1) == fid:
            return True
    return False


def _feature_present(row: Dict[str, Any], column_name: str, raw_group: str, fid: int) -> bool:
    if column_name in row:
        return _as_positive_int(row.get(column_name)) > 0
    return _raw_feature_has_fid(row, raw_group, fid)


def _feature_is_non_null(row: Dict[str, Any], column_name: str, raw_group: str, fid: int) -> bool:
    if column_name in row:
        value = row.get(column_name)
        if value is None:
            return False
        if isinstance(value, list):
            return len(value) > 0
        return True
    return _raw_feature_has_fid(row, raw_group, fid)


def _seq_lengths_from_row(row: Dict[str, Any]) -> Dict[str, int]:
    lengths: Dict[str, int] = {}
    for key, value in row.items():
        if key.endswith("_len") and value is not None:
            lengths[key[:-4]] = int(value)

    seq_feature = row.get("seq_feature")
    if isinstance(seq_feature, dict):
        for domain, features in seq_feature.items():
            if not isinstance(features, list):
                continue
            domain_len = 0
            for feature in features:
                arr = feature.get("int_array")
                if isinstance(arr, list):
                    domain_len = max(domain_len, len(arr))
            lengths[domain] = domain_len
    return lengths


def _safe_rate(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator > 0 else 0.0


def _summarize_split(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    labels = [_label_type(row) for row in rows]
    positives = sum(1 for label in labels if label == 2)
    timestamps = [int(row["timestamp"]) for row in rows if row.get("timestamp") is not None]
    hours = [int(((ts + 8 * 3600) // 3600) % 24) for ts in timestamps]
    hour_counts = Counter(hours)
    hour_pos = Counter()
    for row, label in zip(rows, labels):
        ts = row.get("timestamp")
        if ts is None:
            continue
        hour = int(((int(ts) + 8 * 3600) // 3600) % 24)
        if label == 2:
            hour_pos[hour] += 1

    seq_lengths: Dict[str, List[int]] = defaultdict(list)
    for row in rows:
        for domain, length in _seq_lengths_from_row(row).items():
            seq_lengths[domain].append(length)

    seq_summary = {}
    for domain, values in seq_lengths.items():
        arr = np.asarray(values, dtype=np.float32)
        seq_summary[domain] = {
            "mean": float(arr.mean()) if arr.size else 0.0,
            "p50": float(np.percentile(arr, 50)) if arr.size else 0.0,
            "p90": float(np.percentile(arr, 90)) if arr.size else 0.0,
            "p99": float(np.percentile(arr, 99)) if arr.size else 0.0,
            "max": float(arr.max()) if arr.size else 0.0,
        }

    return {
        "rows": n,
        "positive_rows": positives,
        "positive_rate": _safe_rate(positives, n),
        "timestamp_min": min(timestamps) if timestamps else None,
        "timestamp_max": max(timestamps) if timestamps else None,
        "unique_users": len({row.get("user_id") for row in rows if row.get("user_id") is not None}),
        "unique_items": len({row.get("item_id") for row in rows if row.get("item_id") is not None}),
        "hour_counts": {str(hour): int(hour_counts.get(hour, 0)) for hour in range(24)},
        "hour_positive_rate": {
            str(hour): _safe_rate(int(hour_pos.get(hour, 0)), int(hour_counts.get(hour, 0)))
            for hour in range(24)
        },
        "sequence_lengths": seq_summary,
    }


def _feature_defs() -> List[Tuple[str, str, int]]:
    defs = [("item_id", "", -1)]
    defs.extend((f"item_int_feats_{fid}", "item_feature", fid) for fid in ITEM_CANDIDATE_FIDS)
    for fid in PAIR_USER_FIDS:
        defs.append((f"user_int_feats_{fid}", "user_feature", fid))
        defs.append((f"user_dense_feats_{fid}", "user_feature", fid))
    return defs


def _feature_stats(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    n = len(rows)
    stats: Dict[str, Dict[str, Any]] = {}
    if n == 0:
        return stats

    for name, raw_group, fid in _feature_defs():
        if name == "item_id":
            non_null = sum(1 for row in rows if row.get("item_id") is not None)
            present = sum(1 for row in rows if _as_positive_int(row.get("item_id")) > 0)
        else:
            non_null = sum(1 for row in rows if _feature_is_non_null(row, name, raw_group, fid))
            present = sum(1 for row in rows if _feature_present(row, name, raw_group, fid))
        null_rows = n - non_null
        missing_rows = n - present
        stats[name] = {
            "rows": n,
            "non_null_rows": int(non_null),
            "null_rows": int(null_rows),
            "present_rows": int(present),
            "missing_rows": int(missing_rows),
            "coverage": _safe_rate(present, n),
            "null_rate": _safe_rate(null_rows, n),
            "missing_rate": _safe_rate(missing_rows, n),
        }

    return stats


def _feature_coverage_from_stats(stats: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    return {feature: float(values["coverage"]) for feature, values in stats.items()}


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def _write_hour_csv(path: str, summary: Dict[str, Any]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split", "hour", "rows", "positive_rate",
            ],
        )
        writer.writeheader()
        for split in ("train", "valid"):
            split_summary = summary["split"][split]
            for hour in range(24):
                h = str(hour)
                writer.writerow({
                    "split": split,
                    "hour": hour,
                    "rows": split_summary["hour_counts"][h],
                    "positive_rate": split_summary["hour_positive_rate"][h],
                })


def _write_feature_csv(path: str, summary: Dict[str, Any]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "split", "feature", "rows", "non_null_rows", "null_rows",
                "present_rows", "missing_rows", "coverage", "null_rate", "missing_rate",
            ],
        )
        writer.writeheader()
        for split in ("train", "valid"):
            for feature, values in summary["feature_stats"][split].items():
                row = {"split": split, "feature": feature}
                row.update(values)
                writer.writerow(row)


def _log_summary(summary: Dict[str, Any], output_dir: str) -> None:
    train = summary["split"]["train"]
    valid = summary["split"]["valid"]
    logging.info(
        "EDA split summary | "
        f"train_rows={train['rows']}, train_pos_rate={train['positive_rate']:.6f}, "
        f"valid_rows={valid['rows']}, valid_pos_rate={valid['positive_rate']:.6f}"
    )
    logging.info(
        "EDA timestamp range | "
        f"train=[{train['timestamp_min']}, {train['timestamp_max']}], "
        f"valid=[{valid['timestamp_min']}, {valid['timestamp_max']}]"
    )
    for split in ("train", "valid"):
        counts = summary["split"][split]["hour_counts"]
        rates = summary["split"][split]["hour_positive_rate"]
        hour_rows = " ".join(
            f"h{hour:02d}={int(counts[str(hour)])}" for hour in range(24)
        )
        hour_rates = " ".join(
            f"h{hour:02d}={float(rates[str(hour)]):.4f}" for hour in range(24)
        )
        logging.info(f"EDA {split} hour rows UTC+8: {hour_rows}")
        logging.info(f"EDA {split} hour positive_rate UTC+8: {hour_rates}")
        top_hours = sorted(
            ((int(hour), int(count)) for hour, count in counts.items()),
            key=lambda item: item[1],
            reverse=True,
        )[:5]
        logging.info(f"EDA {split} top hours UTC+8: {top_hours}")
    for split in ("train", "valid"):
        for feature, values in summary["feature_stats"][split].items():
            logging.info(
                f"EDA {split} feature {feature}: "
                f"rows={values['rows']}, non_null={values['non_null_rows']}, "
                f"null={values['null_rows']}, present={values['present_rows']}, "
                f"missing={values['missing_rows']}, coverage={values['coverage']:.6f}, "
                f"null_rate={values['null_rate']:.6f}, missing_rate={values['missing_rate']:.6f}"
            )
    logging.info(f"EDA artifacts written to {output_dir}")


def _finite_or_zero(value: Any) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def run_training_eda(
    data_dir: str,
    log_dir: str,
    valid_ratio: float,
    train_ratio: float = 1.0,
    writer: Optional[Any] = None,
    max_rows: int = 200000,
    enabled: bool = True,
) -> Dict[str, Any]:
    """Run lightweight EDA for train/valid splits.

    This function is best-effort: callers should catch exceptions around it so
    training is not blocked by diagnostics.
    """
    if not enabled:
        logging.info("EDA disabled by configuration.")
        return {}

    row_groups = _list_row_groups(data_dir)
    if not row_groups:
        logging.warning(f"EDA skipped: no parquet files found in {data_dir}")
        return {}

    train_rgs, valid_rgs = _split_row_groups(row_groups, valid_ratio, train_ratio)
    train_rows = _read_rows(train_rgs, max_rows=max_rows)
    valid_rows = _read_rows(valid_rgs, max_rows=max_rows)

    train_feature_stats = _feature_stats(train_rows)
    valid_feature_stats = _feature_stats(valid_rows)

    summary = {
        "data_dir": data_dir,
        "sample_max_rows_per_split": max_rows,
        "row_groups": {
            "total": len(row_groups),
            "train": len(train_rgs),
            "valid": len(valid_rgs),
        },
        "split": {
            "train": _summarize_split(train_rows),
            "valid": _summarize_split(valid_rows),
        },
        "feature_stats": {
            "train": train_feature_stats,
            "valid": valid_feature_stats,
        },
        "feature_coverage": {
            "train": _feature_coverage_from_stats(train_feature_stats),
            "valid": _feature_coverage_from_stats(valid_feature_stats),
        },
    }

    # Make TensorBoard scalar values robust even if future changes produce NaN.
    for split in ("train", "valid"):
        summary["split"][split]["positive_rate"] = _finite_or_zero(
            summary["split"][split]["positive_rate"]
        )

    output_dir = os.path.join(log_dir, "eda")
    os.makedirs(output_dir, exist_ok=True)
    _write_json(os.path.join(output_dir, "eda_summary.json"), summary)
    _write_hour_csv(os.path.join(output_dir, "hour_distribution.csv"), summary)
    _write_feature_csv(os.path.join(output_dir, "feature_coverage.csv"), summary)
    _log_summary(summary, output_dir)
    return summary
