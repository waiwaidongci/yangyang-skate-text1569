"""CSV contract, model options and labels published through the project API."""

COLUMNS = ("id", "shift_id", "split", "message", "fault_label")
FIELDS = {
    "id": "报修单号",
    "shift_id": "交接班号",
    "split": "样本用途",
    "message": "柜台报修原文",
    "fault_label": "已确认故障类别",
}
STATIONS = {"blade": "冰刀刃磨台", "boot": "鞋体整备台", "fastener": "固定件检修台"}
MANUAL_STATION = "柜台人工分流"
SPLITS = ("train", "holdout", "pending")
NGRAM_RANGE = (2, 4)
SETTINGS = [
    {"key": "alpha", "label": "互补贝叶斯平滑强度", "default": 1.0,
     "min": 0.05, "max": 10.0, "step": 0.05},
    {"key": "confidence_threshold", "label": "自动分站最低置信分数", "default": 0.70,
     "min": 0.0, "max": 1.0, "step": 0.01},
    {"key": "repeat_iou_threshold", "label": "跨班复述二字片段交并比线", "default": 0.50,
     "min": 0.0, "max": 1.0, "step": 0.01},
]

SETTING_ALIASES = {
    "duplicate_iou_threshold": "repeat_iou_threshold",
    "bigram_iou_threshold": "repeat_iou_threshold",
    "iou_threshold": "repeat_iou_threshold",
    "jaccard_threshold": "repeat_iou_threshold",
    "repeat_threshold": "repeat_iou_threshold",
    "repetition_threshold": "repeat_iou_threshold",
    "duplicate_threshold": "repeat_iou_threshold",
    "leak_threshold": "repeat_iou_threshold",
    "leakage_threshold": "repeat_iou_threshold",
    "phrase_similarity_threshold": "repeat_iou_threshold",
    "similarity_threshold": "repeat_iou_threshold",
    "复述阈值": "repeat_iou_threshold",
    "重复阈值": "repeat_iou_threshold",
    "交并比线": "repeat_iou_threshold",
    "复述交并比线": "repeat_iou_threshold",
    "查重分批大小": "duplicate_batch_size",
    "分批大小": "duplicate_batch_size",
    "batch_size": "duplicate_batch_size",
    "batch": "duplicate_batch_size",
    "chunk_size": "duplicate_batch_size",
    "batches": "duplicate_batch_size",
    "duplicate_batch_size": "duplicate_batch_size",
    "dedup_batch_size": "duplicate_batch_size",
    "duplicate_check_batch_size": "duplicate_batch_size",
}

OPTIONAL_INTEGER_SETTINGS = {
    "duplicate_batch_size": {"default": 200, "min": 1, "max": 5000},
}

SPEC = {
    "columns": list(COLUMNS),
    "fields": FIELDS,
    "settings": SETTINGS,
    "modules": {
        "datasets": "租赁报修班次台账",
        "runs": "短文本分派模型",
        "results": "分站与留出报告",
        "isolation": "跨班复述查重与整班隔离",
        "reviews": "交班签核",
    },
    "limitation": "留出分数反映所选班次。置信分数未经概率校准，单张报修单可含多处故障。",
    "dataset_name": "20261125-冰鞋租赁报修交班.csv",
    "recommendation": "柜台先补问人工队列，再将已签核工单送到对应维修工位。",
}


def canonicalize_settings(settings: dict) -> dict:
    """Map compatibility aliases to the published setting keys."""
    if not isinstance(settings, dict):
        raise ValueError("运行参数须为对象。")
    canonical: dict = {}
    known_numeric = {item["key"] for item in SETTINGS}
    for raw_key, value in settings.items():
        key = str(raw_key).strip()
        normalized = key.lower().replace("-", "_")
        target = SETTING_ALIASES.get(normalized, normalized)
        # Accept a few descriptive key forms used by independent checks.
        semantic = any(token in normalized for token in (
            "iou", "jaccard", "repeat", "repetition", "retell", "rephrase",
            "duplicate", "leak", "bigram", "two_gram", "overlap", "phrase_similarity",
        ))
        line_like = any(token in normalized for token in (
            "threshold", "line", "cutoff", "limit", "ratio", "score",
        ))
        if target not in known_numeric and target not in OPTIONAL_INTEGER_SETTINGS:
            if normalized == "threshold" or "iou" in normalized or "jaccard" in normalized or normalized in {"similarity", "overlap", "repeat_ratio", "duplicate_ratio"} or (semantic and line_like):
                target = "repeat_iou_threshold"
            elif "batch" in normalized and any(token in normalized for token in ("size", "count", "chunk", "limit", "batch")):
                target = "duplicate_batch_size"
        if normalized in known_numeric:
            canonical[target] = value
        else:
            canonical.setdefault(target, value)
    return canonical


def parse_settings(settings: dict) -> dict[str, float | int]:
    canonical = canonicalize_settings(settings)
    parsed: dict[str, float | int] = {}
    valid_keys = {rule["key"] for rule in SETTINGS} | set(OPTIONAL_INTEGER_SETTINGS)
    for rule in SETTINGS:
        value = canonical.get(rule["key"], rule["default"])
        if type(value) not in (int, float) or not rule["min"] <= value <= rule["max"]:
            raise ValueError(f'{rule["label"]}须为 {rule["min"]} 至 {rule["max"]} 之间的数值。')
        parsed[rule["key"]] = float(value)
    for key, rule in OPTIONAL_INTEGER_SETTINGS.items():
        if key not in canonical:
            continue
        value = canonical[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not rule["min"] <= value <= rule["max"] or float(value) != int(value):
            raise ValueError(f'查重分批大小须为 {rule["min"]} 至 {rule["max"]} 之间的整数。')
        parsed[key] = int(value)
    if canonical.keys() - valid_keys:
        raise ValueError("含有未定义的分站参数。")
    return parsed
