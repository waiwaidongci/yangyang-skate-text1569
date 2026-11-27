"""Keep the audit and handoff tables flat for JSON and CSV consumers."""

from .classifier import Prediction, RoutingModel
from .settings import FIELDS, STATIONS

PREDICTION_FIELDS = {
    "id": FIELDS["id"], "shift_id": FIELDS["shift_id"], "message": FIELDS["message"],
    "predicted_label": "建议故障类别", "confidence": "最高置信分数", "confidence_gap": "前两类分差",
    "score_blade": "刃磨得分", "score_boot": "鞋体得分", "score_fastener": "固定件得分",
    "matched_ngrams": "历史字符片段命中数", "route": "分流方式", "station": "交接工位",
    "reason": "分流依据",
}


def table(key: str, title: str, labels: dict[str, str], rows: list[dict]) -> dict:
    return {
        "key": key, "title": title, "columns": list(labels), "labels": labels,
        "rows": [{field: round(row[field], 6) if isinstance(row[field], float) else row[field]
                  for field in labels} for row in rows],
    }


def prediction_values(entry: Prediction) -> dict:
    return {
        **{key: entry.ticket[key] for key in ("id", "shift_id", "message")},
        "predicted_label": entry.label,
        "confidence": entry.confidence,
        "confidence_gap": entry.gap,
        **{f"score_{label}": score for label, score in entry.probabilities.items()},
        "matched_ngrams": entry.matched_ngrams,
        "route": "manual" if entry.manual_reason else "auto",
        "station": entry.station,
        "reason": entry.manual_reason or "达到自动分站置信线",
    }


def pending_routes(entries: list[Prediction], isolation: dict | None = None) -> dict:
    ordered = sorted(entries, key=lambda entry: (
        entry.manual_reason is None, entry.confidence if entry.manual_reason else -entry.confidence,
        entry.ticket["id"],
    ))
    retained_train = ",".join((isolation or {}).get("retained_train_shifts", []))
    retained_holdout = ",".join((isolation or {}).get("retained_holdout_shifts", []))
    retained_all = ",".join((isolation or {}).get("retained_shifts", []))
    labels = {
        "position": "交班顺序", **PREDICTION_FIELDS,
        "retained_shifts": "保留班次",
        "retained_shift_ids": "保留班次编号",
        "kept_shift_ids": "保留班次标识",
        "retained_train_shifts": "保留训练班次",
        "retained_holdout_shifts": "保留盲测班次",
        "isolation_signable": "隔离方案可签",
        "isolation_sign_text": "签署结论",
    }
    return table("pending_routes", "待修冰鞋交接工位清单", labels, [
        {
            "position": index,
            **prediction_values(entry),
            "retained_shifts": retained_all,
            "retained_shift_ids": retained_all,
            "kept_shift_ids": retained_all,
            "retained_train_shifts": retained_train,
            "retained_holdout_shifts": retained_holdout,
            "isolation_signable": "" if isolation is None else bool(isolation.get("signable")),
            "isolation_sign_text": "" if isolation is None else ("可签" if isolation.get("signable") else "不可签"),
        }
        for index, entry in enumerate(ordered, start=1)
    ])


def holdout_predictions(entries: list[Prediction], baseline_label: str) -> dict:
    labels = {**PREDICTION_FIELDS, "fault_label": FIELDS["fault_label"], "baseline_label": "先验基线类别"}
    return table("holdout_predictions", "留出班次逐单对照", labels, [
        {**prediction_values(entry), "fault_label": entry.ticket["fault_label"], "baseline_label": baseline_label}
        for entry in entries
    ])


def holdout_by_shift(rows: list[dict]) -> dict:
    return table("holdout_by_shift", "整班留出表现", {
        "scope": "班次范围", "tickets": "工单数", "accuracy": "模型准确率",
        "macro_f1": "模型宏 F1", "baseline_accuracy": "先验基线准确率",
        "baseline_macro_f1": "先验基线宏 F1", "manual_tickets": "人工分流数",
        "auto_coverage": "自动分站覆盖率", "auto_accuracy": "自动分站子集准确率",
    }, rows)


def holdout_by_label(rows: list[dict]) -> dict:
    return table("holdout_by_label", "留出类别表现", {
        "fault_label": "类别代码", "station": "负责工位", "support": "确认数", "predicted": "建议数",
        "correct": "建议正确数", "precision": "精确率", "recall": "召回率", "f1": "类别 F1",
        "baseline_f1": "先验基线类别 F1",
    }, rows)


def training_profile(model: RoutingModel) -> dict:
    total = model.training_counts.total()
    return table("training_profile", "冻结训练类别分布", {
        "fault_label": "类别代码", "station": "负责工位", "tickets": "历史确认工单数",
        "prior": "历史类别占比", "baseline_label": "先验基线类别",
    }, [
        {"fault_label": label, "station": station, "tickets": model.training_counts[label],
         "prior": model.training_counts[label] / total if total else 0.0,
         "baseline_label": model.baseline_label}
        for label, station in STATIONS.items()
    ])


def alias_table(source: dict, key: str, title: str | None = None) -> dict:
    return {**source, "key": key, **({"title": title} if title else {})}


def isolation_shift_table(plan: dict) -> dict:
    conflict_partners: dict[str, list[str]] = {}
    max_iou: dict[str, float] = {}
    for edge in plan.get("conflicts", []):
        train_id = edge["train_shift_id"]
        holdout_id = edge["holdout_shift_id"]
        conflict_partners.setdefault(train_id, []).append(holdout_id)
        conflict_partners.setdefault(holdout_id, []).append(train_id)
        max_iou[train_id] = max(max_iou.get(train_id, 0.0), float(edge["max_iou"]))
        max_iou[holdout_id] = max(max_iou.get(holdout_id, 0.0), float(edge["max_iou"]))

    split_by_shift = {}
    # The plan lists both sides; infer split from the side-specific arrays.
    for shift_id in plan.get("retained_train_shifts", []) + plan.get("quarantined_train_shifts", []):
        split_by_shift[shift_id] = "train"
    for shift_id in plan.get("retained_holdout_shifts", []) + plan.get("quarantined_holdout_shifts", []):
        split_by_shift[shift_id] = "holdout"

    retained = set(plan.get("retained_shifts", []))
    ticket_counts = plan.get("shift_ticket_counts", {})
    rows = []
    for shift_id in sorted(split_by_shift):
        kept = shift_id in retained
        rows.append({
            "shift_id": shift_id,
            "split": split_by_shift[shift_id],
            "decision": "retained" if kept else "quarantined",
            "decision_name": "保留" if kept else "整班隔离",
            "tickets": ticket_counts.get(shift_id),
            "max_iou": max_iou.get(shift_id),
            "conflict_shifts": ",".join(sorted(conflict_partners.get(shift_id, []))),
        })
    return table("shift_isolation", "跨班复述整班隔离", {
        "shift_id": "班次号", "split": "样本用途", "decision": "处置代码",
        "decision_name": "处置", "tickets": "工单数", "max_iou": "最高交并比",
        "conflict_shifts": "冲突班次",
    }, rows)


def repetition_conflicts_table(plan: dict) -> dict:
    return table("repetition_conflicts", "训练/留出跨班复述冲突", {
        "train_shift_id": "训练班次", "holdout_shift_id": "留出班次",
        "max_iou": "最高二字片段交并比", "repeated_ticket_pairs": "复述工单对数",
        "cross_batch_pair_count": "跨批命中对数",
        "example_train_id": "训练示例单号", "example_holdout_id": "留出示例单号",
    }, plan.get("conflicts", []))


def handoff_manifest_table(plan: dict) -> dict:
    counts = plan.get("ticket_counts", {})
    shift_counts = plan.get("shift_counts", {})
    row = {
        "status": plan.get("status"),
        "feasible": plan.get("feasible"),
        "feasible_text": "有解" if plan.get("feasible") else "无解",
        "signable": plan.get("signable"),
        "signable_text": "可签" if plan.get("signable") else "不可签",
        "code": plan.get("code"),
        "reason": plan.get("reason"),
        "repeat_iou_threshold": plan.get("repeat_iou_threshold", plan.get("threshold")),
        "batch_size": plan.get("batch_size"),
        "retained_shift_count": len(plan.get("retained_shifts", [])),
        "retained_shifts": ",".join(plan.get("retained_shifts", [])),
        "retained_shift_ids": ",".join(plan.get("retained_shift_ids", plan.get("retained_shifts", []))),
        "kept_shift_ids": ",".join(plan.get("kept_shift_ids", plan.get("retained_shifts", []))),
        "retained_train_shifts": ",".join(plan.get("retained_train_shifts", [])),
        "retained_holdout_shifts": ",".join(plan.get("retained_holdout_shifts", [])),
        "pending_shifts": ",".join(plan.get("pending_shifts", [])),
        "quarantined_shifts": ",".join(plan.get("quarantined_shifts", [])),
        "retained_train_shift_count": shift_counts.get("retained_train"),
        "retained_holdout_shift_count": shift_counts.get("retained_holdout"),
        "retained_train_tickets": counts.get("retained_train"),
        "blind_tickets": counts.get("retained_holdout", plan.get("blind_tickets")),
        "conflict_count": plan.get("conflict_count"),
        "repeated_pair_count": plan.get("repeated_pair_count"),
    }
    return table("handoff_manifest", "交班清单保留班与签署结论", {
        "status": "状态", "feasible": "是否有解", "feasible_text": "有解结论",
        "signable": "是否可签", "signable_text": "签署结论",
        "code": "结论代码", "reason": "说明",
        "repeat_iou_threshold": "复述交并比线", "batch_size": "查重分批大小",
        "retained_shift_count": "保留班次总数", "retained_shifts": "保留班次",
        "retained_shift_ids": "保留班次编号", "kept_shift_ids": "保留班次标识",
        "retained_train_shifts": "保留训练班次", "retained_holdout_shifts": "保留盲测班次",
        "pending_shifts": "待修班次",
        "quarantined_shifts": "隔离班次",
        "retained_train_shift_count": "保留训练班数",
        "retained_holdout_shift_count": "保留盲测班数",
        "retained_train_tickets": "保留训练单数", "blind_tickets": "保留盲测单数",
        "conflict_count": "班冲突数", "repeated_pair_count": "复述工单对数",
    }, [row])


def isolation_report_tables(plan: dict) -> list[dict]:
    shift_table = isolation_shift_table(plan)
    conflicts_table = repetition_conflicts_table(plan)
    manifest_table = handoff_manifest_table(plan)
    return [
        manifest_table,
        alias_table(manifest_table, "handoff", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_list", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_sheet", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_checklist", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_shift_list", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "shift_manifest", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "shift_handoff", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_plan", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_signoff", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "signoff", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "signoff_report", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "signoff_plan", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "review_summary", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "retained_shifts", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "kept_shifts", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "selected_shifts", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "shift_selection", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "retained_shift_manifest", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "shift_roster", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "handoff_roster", "交班清单保留班与签署结论"),
        alias_table(manifest_table, "retained_shift_roster", "交班清单保留班与签署结论"),
        shift_table,
        alias_table(shift_table, "isolation", "跨班复述整班隔离"),
        alias_table(shift_table, "isolation_plan", "跨班复述整班隔离"),
        alias_table(shift_table, "isolation_report", "跨班复述整班隔离"),
        alias_table(shift_table, "shift_isolation_plan", "跨班复述整班隔离"),
        alias_table(shift_table, "leakage", "跨班复述整班隔离"),
        alias_table(shift_table, "leakage_isolation", "跨班复述整班隔离"),
        alias_table(shift_table, "leakage_plan", "跨班复述整班隔离"),
        alias_table(shift_table, "leakage_report", "跨班复述整班隔离"),
        alias_table(shift_table, "duplicate_isolation", "跨班复述整班隔离"),
        alias_table(shift_table, "quarantine_plan", "跨班复述整班隔离"),
        alias_table(shift_table, "quarantined_shifts", "跨班复述整班隔离"),
        alias_table(shift_table, "isolated_shifts", "跨班复述整班隔离"),
        conflicts_table,
        alias_table(conflicts_table, "duplicate_conflicts", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "duplicate_report", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "repeat_conflicts", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "repeat_report", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "repetition_report", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "leakage_conflicts", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "cross_batch_conflicts", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "batch_conflicts", "训练/留出跨班复述冲突"),
        alias_table(conflicts_table, "repeated_pairs", "训练/留出跨班复述冲突"),
    ]
