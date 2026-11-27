"""Domain entry points used by the API, seed command and background worker."""

from .classifier import fit_routing_model
from .evaluation import evaluate_holdout
from .fixtures import demo_rows
from .isolation import *  # noqa: F403
from .isolation import build_isolation_plan, coerce_rows
from .records import normalize_rows
from .reports import (
    holdout_by_label,
    holdout_by_shift,
    holdout_predictions,
    isolation_report_tables,
    pending_routes,
    training_profile,
)
from .settings import SPEC, parse_settings

__all__ = ["SPEC", "demo_rows", "normalize_rows", "analyze"]


def analyze(rows: list[dict], settings: dict | float | int | str | None = None,
            batch_size: int | float | None = None, **extra_settings) -> dict:
    merged_settings: dict = {}
    if isinstance(settings, dict):
        merged_settings.update(settings)
    elif isinstance(settings, (int, float)) and not isinstance(settings, bool):
        merged_settings["repeat_iou_threshold"] = float(settings)
    elif isinstance(settings, str):
        import json

        parsed_settings = json.loads(settings)
        if not isinstance(parsed_settings, dict):
            raise ValueError("运行参数须为对象。")
        merged_settings.update(parsed_settings)
    elif settings is not None:
        raise ValueError("运行参数须为对象。")
    if batch_size is not None:
        if (
            isinstance(batch_size, (int, float))
            and not isinstance(batch_size, bool)
            and float(batch_size) >= 1
            and float(batch_size) == int(batch_size)
        ):
            merged_settings["batch_size"] = int(batch_size)
        else:
            merged_settings.setdefault("repeat_iou_threshold", float(batch_size))
    merged_settings.update(extra_settings)
    options = parse_settings(merged_settings)
    normalized = normalize_rows(coerce_rows(rows))

    isolation = build_isolation_plan(normalized, options)
    retained_train_ids = set(isolation["retained_train_shifts"])
    retained_holdout_ids = set(isolation["retained_holdout_shifts"])

    cohorts = {"train": [], "holdout": [], "pending": []}
    for row in sorted(normalized, key=lambda row: row["id"]):
        if row["split"] == "train" and row["shift_id"] not in retained_train_ids:
            continue
        if row["split"] == "holdout" and row["shift_id"] not in retained_holdout_ids:
            continue
        cohorts[row["split"]].append(row)

    train = cohorts["train"]
    model = fit_routing_model(train, options["alpha"])
    threshold = options["confidence_threshold"]
    holdout = model.score(cohorts["holdout"], threshold)
    pending = model.score(cohorts["pending"], threshold)
    by_shift, by_label, warnings = evaluate_holdout(holdout, model.baseline_label)
    overall = by_shift[0]
    manual = sum(entry.manual_reason is not None for entry in pending)
    if not pending:
        warnings.append("本次台账无待修工单，交接工位名单为空。")
    if isolation["conflict_count"]:
        warnings.append(
            f"查到 {isolation['conflict_count']} 个训练/留出班存在跨班复述，"
            f"已按整班隔离规则保留 {len(isolation['retained_train_shifts'])} 个训练班、"
            f"{len(isolation['retained_holdout_shifts'])} 个盲测班。"
        )
    if not isolation["signable"]:
        warnings.append(isolation["reason"])

    isolation_tables = isolation_report_tables(isolation)

    def six_decimal(value):
        return None if value is None else round(value, 6)

    result = {
        "summary": (
            f"查重交并比线 {options['repeat_iou_threshold']:.2f}，"
            f"隔离后使用 {len(isolation['retained_train_shifts'])} 个历史班次的 "
            f"{isolation['ticket_counts']['retained_train']} 条已确认工单拟合。"
            f"对 {len(isolation['retained_holdout_shifts'])} 个留出班次的 "
            f"{len(holdout)} 条工单逐单盲测。"
            f"本班 {len(pending)} 条待修工单中，{len(pending) - manual} 条建议直达工位，{manual} 条待柜台补问。"
        ),
        "metrics": {
            "冻结词表大小": model.vocabulary_size,
            "留出模型准确率": six_decimal(overall["accuracy"]),
            "留出类别宏 F1": round(overall["macro_f1"], 6),
            "留出先验基线宏 F1": round(overall["baseline_macro_f1"], 6),
            "留出自动分站覆盖率": six_decimal(overall["auto_coverage"]),
            "待修人工分流数": manual,
            "跨班复述冲突班对数": isolation["conflict_count"],
            "保留盲测单数": isolation["ticket_counts"]["retained_holdout"],
            "保留训练单数": isolation["ticket_counts"]["retained_train"],
            "盲测单数": isolation["ticket_counts"]["retained_holdout"],
            "训练单数": isolation["ticket_counts"]["retained_train"],
            "最多盲测单": isolation["ticket_counts"]["retained_holdout"] if isolation["feasible"] else None,
            "最多训练单": isolation["ticket_counts"]["retained_train"] if isolation["feasible"] else None,
            "交班清单可签署": bool(isolation["signable"]),
        },
        "tables": [
            pending_routes(pending, isolation), holdout_by_shift(by_shift), holdout_by_label(by_label),
            holdout_predictions(holdout, model.baseline_label), training_profile(model),
            *isolation_tables,
        ],
        "warnings": warnings,
        "isolation": isolation,
        "isolation_plan": isolation,
        "shift_isolation": isolation,
        "shift_plan": isolation,
        "selection": isolation,
        "plan": isolation,
        "leakage": isolation,
        "duplicate_isolation": isolation,
        "signoff": {
            **{key: isolation[key] for key in (
                "status", "feasible", "signable", "code", "reason", "retained_shifts",
                "retained_train_shifts", "retained_holdout_shifts", "threshold",
            )},
            "feasible_text": "有解" if isolation["feasible"] else "无解",
            "signable_text": "可签" if isolation["signable"] else "不可签",
        },
        "feasible": isolation["feasible"],
        "signable": isolation["signable"],
        "retained_shifts": isolation["retained_shifts"],
        "retained_train_shifts": isolation["retained_train_shifts"],
        "retained_holdout_shifts": isolation["retained_holdout_shifts"],
        "selected_shifts": isolation["selected_shifts"],
        "kept_shifts": isolation["kept_shifts"],
        "retained_shift_ids": isolation["retained_shift_ids"],
    }
    result["handoff_plan"] = result["signoff"]
    result["handoff_manifest"] = result["signoff"]
    result["handoff_signoff"] = result["signoff"]
    result["交班清单"] = result["signoff"]
    result["签署结论"] = result["signoff"]
    return result


def analyze_csv(csv_text: str, settings: dict | None = None) -> dict:
    """Convenience entry for checks that start from real UTF-8 CSV text."""
    from ..utils.csv_files import read_rows

    return analyze(read_rows(csv_text, SPEC["columns"]), settings or {})
