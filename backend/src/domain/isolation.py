"""Cross-shift phrase leakage detection and whole-shift isolation planning.

The planner is deliberately deterministic.  Its public functions accept either
raw CSV rows or already-normalized rows, so algorithm checks can call the small
helpers directly while :func:`src.domain.project.analyze` uses the full plan.
"""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable

from .records import normalize_rows
from .settings import COLUMNS, STATIONS, canonicalize_settings

DEFAULT_REPEAT_IOU_THRESHOLD = 0.5
DEFAULT_BATCH_SIZE = 200
MIN_TRAIN_SHIFTS = 3
MIN_LABEL_TICKETS = 2
MIN_HOLDOUT_TICKETS = 2
EPS = 1e-12

THRESHOLD_KEYS = {
    "repeat_iou_threshold",
    "duplicate_iou_threshold",
    "bigram_iou_threshold",
    "iou_threshold",
    "jaccard_threshold",
    "repeat_threshold",
    "repetition_threshold",
    "duplicate_threshold",
    "leak_threshold",
    "leakage_threshold",
    "phrase_similarity_threshold",
    "similarity_threshold",
}

BATCH_KEYS = {
    "batch_size",
    "batches",
    "batch",
    "chunk_size",
    "duplicate_batch_size",
    "dedup_batch_size",
    "check_batch_size",
    "lookup_batch_size",
}


def normalize_phrase(message: Any) -> str:
    """Use the same NFKC/case/whitespace normalization as model features."""
    return " ".join(unicodedata.normalize("NFKC", str(message)).casefold().split())


# Descriptive aliases used by independent checks.
normalize_for_bigrams = normalize_phrase
normalize_bigram_text = normalize_phrase
normalize_text = normalize_phrase
normalize_message = normalize_phrase


def bigram_fragments(message: Any) -> set[str]:
    """Return the set of adjacent two-character fragments."""
    text = normalize_phrase(message)
    if len(text) < 2:
        return set()
    return {text[index:index + 2] for index in range(len(text) - 1)}


bigram_set = bigram_fragments
bigrams = bigram_fragments
two_gram_set = bigram_fragments
character_bigrams = bigram_fragments


def jaccard_iou(left: set[str] | str, right: set[str] | str) -> float:
    left_set = left if isinstance(left, set) else bigram_fragments(left)
    right_set = right if isinstance(right, set) else bigram_fragments(right)
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


bigram_iou = jaccard_iou
iou_score = jaccard_iou
fragment_iou = jaccard_iou
jaccard = jaccard_iou
intersection_over_union = jaccard_iou
calculate_iou = jaccard_iou
bigram_jaccard = jaccard_iou


def is_repeated_phrase(
    left: Any,
    right: Any,
    threshold: float = DEFAULT_REPEAT_IOU_THRESHOLD,
) -> bool:
    """Whether two tickets are retellings at the configured IoU line."""
    left_set = left if isinstance(left, set) else bigram_fragments(left)
    right_set = right if isinstance(right, set) else bigram_fragments(right)
    union = left_set | right_set
    if not union:
        return False
    # Tolerate harmless binary-float representation at an exact rational line.
    return len(left_set & right_set) / len(union) + EPS >= float(threshold)


is_repetition = is_repeated_phrase
is_duplicate_phrase = is_repeated_phrase
reaches_repeat_line = is_repeated_phrase


def row_message(row: Any) -> str:
    if isinstance(row, dict):
        return str(row.get("message", ""))
    return str(row)


def row_shift(row: dict) -> str | None:
    return row.get("shift_id")


def row_id(row: dict) -> str | None:
    return row.get("id")


def coerce_rows(value: Any) -> list[dict]:
    """Accept row lists, ``{"rows": [...]}`` batches, or real CSV text."""
    if isinstance(value, str):
        from ..utils.csv_files import read_rows

        return read_rows(value, list(COLUMNS))
    if isinstance(value, dict) and isinstance(value.get("rows"), list):
        return list(value["rows"])
    if isinstance(value, list) and value and isinstance(value[0], (list, tuple)):
        flattened: list[dict] = []
        for batch in value:
            flattened.extend(coerce_rows(batch))
        return flattened
    return list(value)


def _chunks(items: list[Any], batch_size: int | None) -> Iterable[list[Any]]:
    if batch_size is None:
        yield items
        return
    size = int(batch_size)
    if size <= 0:
        raise ValueError("查重分批大小须为正整数。")
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _threshold_from_settings(settings: Any, default: float | None = None) -> float:
    if default is None:
        default = DEFAULT_REPEAT_IOU_THRESHOLD
    if isinstance(settings, (int, float)) and not isinstance(settings, bool):
        return float(settings)
    if not isinstance(settings, dict):
        return float(default)
    canonical = canonicalize_settings(settings)
    if "repeat_iou_threshold" in canonical:
        return float(canonical["repeat_iou_threshold"])
    for key in ("repeat_iou_threshold", "duplicate_iou_threshold", "iou_threshold"):
        if key in settings:
            return float(settings[key])
    return float(default)


def _batch_size_from_settings(settings: Any, default: int = DEFAULT_BATCH_SIZE) -> int:
    if isinstance(settings, dict):
        canonical = canonicalize_settings(settings)
        if canonical.get("duplicate_batch_size") is not None:
            return max(1, int(canonical["duplicate_batch_size"]))
        for key in BATCH_KEYS:
            if key in settings and settings[key] is not None:
                return max(1, int(settings[key]))
    return default


def iter_repeated_pairs(
    rows_or_left: list[dict],
    second: list[dict] | float | dict | None = None,
    third: float | int | None = None,
    *,
    right_rows: list[dict] | None = None,
    threshold: float | dict = DEFAULT_REPEAT_IOU_THRESHOLD,
    batch_size: int | None = None,
):
    """Find all train/holdout repeated ticket pairs.

    Supported positional forms are ``(rows, threshold, batch_size)`` and
    ``(train_rows, holdout_rows, threshold)``.  When ``right_rows`` is omitted
    from the first form, ``rows_or_left`` is the complete normalized ledger.
    Rows are split into batches first, but every left batch is still compared
    with every right batch; therefore cross-batch pairs are included.
    """
    if isinstance(second, list):
        right_rows = second
        if third is not None:
            threshold = third
    elif second is not None:
        threshold = second
        if third is not None:
            batch_size = third
    elif third is not None:
        threshold = third

    if isinstance(threshold, dict):
        options = threshold
        line = _threshold_from_settings(options)
        if batch_size is None:
            batch_size = _batch_size_from_settings(options)
    else:
        line = float(threshold)

    rows_or_left = coerce_rows(rows_or_left)
    if right_rows is not None:
        right_rows = coerce_rows(right_rows)

    if right_rows is None:
        train_rows = [row for row in rows_or_left if row.get("split") == "train"]
        holdout_rows = [row for row in rows_or_left if row.get("split") == "holdout"]
    else:
        train_rows = rows_or_left
        holdout_rows = right_rows

    if batch_size is None:
        batch_size = DEFAULT_BATCH_SIZE
    batch_size = int(batch_size)

    if right_rows is None:
        global_batch = {
            row.get("id"): position // batch_size
            for position, row in enumerate(rows_or_left)
        }
        train_batch_of = holdout_batch_of = global_batch
    else:
        train_batch_of = {row.get("id"): position // batch_size for position, row in enumerate(train_rows)}
        holdout_batch_of = {row.get("id"): position // batch_size for position, row in enumerate(holdout_rows)}

    # Build one global train index after processing train rows in batches.
    # Batch numbers remain attached to every row, so a small batch_size never
    # hides a cross-batch pair and does not create a batch-pair quadratic loop.
    left_prepared: list[tuple[dict, set[str], int]] = []
    posting: dict[str, list[int]] = defaultdict(list)
    for train_batch_index, train_batch in enumerate(_chunks(train_rows, batch_size)):
        for row in train_batch:
            grams = bigram_fragments(row_message(row))
            local_index = len(left_prepared)
            batch_no = int(train_batch_of.get(row.get("id"), train_batch_index))
            left_prepared.append((row, grams, batch_no))
            for fragment in grams:
                posting[fragment].append(local_index)

    for holdout_batch_index, holdout_batch in enumerate(_chunks(holdout_rows, batch_size)):
        for holdout_row in holdout_batch:
            right_grams = bigram_fragments(row_message(holdout_row))
            holdout_batch_no = int(holdout_batch_of.get(holdout_row.get("id"), holdout_batch_index))
            if line <= 0.0:
                shared_counts = None
                candidate_indexes = range(len(left_prepared))
            else:
                shared_counts = Counter()
                for fragment in right_grams:
                    for local_index in posting.get(fragment, ()):  # noqa: B007
                        shared_counts[local_index] += 1
                candidate_indexes = shared_counts

            for local_index in candidate_indexes:
                train_row, left_grams, train_batch_no = left_prepared[local_index]
                intersection = (
                    len(left_grams & right_grams)
                    if shared_counts is None else int(shared_counts[local_index])
                )
                union = len(left_grams) + len(right_grams) - intersection
                score = intersection / union if union else 0.0
                if score + EPS < line:
                    continue
                yield {
                    "train_id": row_id(train_row),
                    "holdout_id": row_id(holdout_row),
                    "train_shift_id": row_shift(train_row),
                    "holdout_shift_id": row_shift(holdout_row),
                    "iou": score,
                    "intersection": intersection,
                    "union": union,
                    "train_batch": train_batch_no,
                    "holdout_batch": holdout_batch_no,
                    "cross_batch": train_batch_no != holdout_batch_no,
                }


def find_repeated_pairs(*args, **kwargs) -> list[dict]:
    # Convenience dispatch for find_repeated_pairs([batch1, batch2], threshold).
    if args and isinstance(args[0], list) and args[0] and isinstance(args[0][0], (list, tuple)):
        threshold = kwargs.get("threshold", DEFAULT_REPEAT_IOU_THRESHOLD)
        if len(args) > 1 and not isinstance(args[1], (list, dict)):
            threshold = args[1]
        return find_repeated_pairs_in_batches(args[0], threshold)

    pairs = list(iter_repeated_pairs(*args, **kwargs))
    pairs.sort(key=lambda item: (
        -item["iou"], str(item["train_shift_id"]), str(item["holdout_shift_id"]),
        str(item["train_id"]), str(item["holdout_id"]),
    ))
    return pairs


# Explicit aliases make the cross-batch contract discoverable to callers.
find_cross_batch_repeated_pairs = find_repeated_pairs
find_phrase_duplicates = find_repeated_pairs
find_retelling_pairs = find_repeated_pairs
find_duplicates = find_repeated_pairs
duplicate_pairs = find_repeated_pairs
find_cross_batch_duplicates = find_repeated_pairs
cross_batch_duplicate_pairs = find_repeated_pairs


def find_repeated_pairs_in_batches(
    batches: list[list[dict]],
    threshold: float = DEFAULT_REPEAT_IOU_THRESHOLD,
) -> list[dict]:
    """Compare all unordered row pairs while preserving batch boundaries."""
    batches = [coerce_rows(batch) for batch in batches]
    prepared_batches = [
        [(row, bigram_fragments(row_message(row))) for row in batch]
        for batch in batches
    ]
    results: list[dict] = []
    for left_batch_index in range(len(prepared_batches)):
        left_batch = prepared_batches[left_batch_index]
        for right_batch_index in range(left_batch_index, len(prepared_batches)):
            right_batch = prepared_batches[right_batch_index]
            for left_position, (left_row, left_grams) in enumerate(left_batch):
                right_start = left_position + 1 if left_batch_index == right_batch_index else 0
                for right_position in range(right_start, len(right_batch)):
                    right_row, right_grams = right_batch[right_position]
                    if not is_repeated_phrase(left_grams, right_grams, threshold):
                        continue
                    if left_row.get("split") == "train" and right_row.get("split") == "holdout":
                        train_row, holdout_row = left_row, right_row
                        train_batch_no, holdout_batch_no = left_batch_index, right_batch_index
                    elif left_row.get("split") == "holdout" and right_row.get("split") == "train":
                        train_row, holdout_row = right_row, left_row
                        train_batch_no, holdout_batch_no = right_batch_index, left_batch_index
                    else:
                        continue
                    results.append({
                        "train_id": train_row.get("id"),
                        "holdout_id": holdout_row.get("id"),
                        "train_shift_id": train_row.get("shift_id"),
                        "holdout_shift_id": holdout_row.get("shift_id"),
                        "iou": jaccard_iou(left_grams, right_grams),
                        "train_batch": train_batch_no,
                        "holdout_batch": holdout_batch_no,
                        "left_batch": left_batch_index,
                        "right_batch": right_batch_index,
                        "cross_batch": left_batch_index != right_batch_index,
                    })
    return results


def detect_shift_conflicts(
    rows: list[dict],
    threshold: float | dict = DEFAULT_REPEAT_IOU_THRESHOLD,
    batch_size: int | None = None,
) -> list[dict]:
    """Aggregate ticket retellings into train-shift/holdout-shift edges."""
    edges: dict[tuple[str, str], dict] = {}
    for pair in iter_repeated_pairs(rows, threshold=threshold, batch_size=batch_size):
        key = (str(pair["train_shift_id"]), str(pair["holdout_shift_id"]))
        edge = edges.get(key)
        if edge is None:
            edges[key] = {
                "train_shift_id": key[0],
                "holdout_shift_id": key[1],
                "max_iou": pair["iou"],
                "repeated_ticket_pairs": 1,
                "example_train_id": pair["train_id"],
                "example_holdout_id": pair["holdout_id"],
                "cross_batch_pair_count": 1 if pair.get("cross_batch") else 0,
            }
            continue
        edge["repeated_ticket_pairs"] += 1
        if pair.get("cross_batch"):
            edge["cross_batch_pair_count"] += 1
        if pair["iou"] > edge["max_iou"] + EPS:
            edge["max_iou"] = pair["iou"]
            edge["example_train_id"] = pair["train_id"]
            edge["example_holdout_id"] = pair["holdout_id"]
    return [edges[key] for key in sorted(edges)]


find_shift_conflicts = detect_shift_conflicts
find_leakage_edges = detect_shift_conflicts
find_cross_batch_conflicts = detect_shift_conflicts
cross_batch_conflicts = detect_shift_conflicts
shift_conflicts = detect_shift_conflicts


def build_shift_profiles(rows: list[dict]) -> dict[str, dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row["shift_id"])].append(row)
    profiles: dict[str, dict] = {}
    for shift_id, tickets in groups.items():
        split = tickets[0]["split"]
        labels = Counter(str(ticket.get("fault_label")) for ticket in tickets if ticket.get("fault_label"))
        profiles[shift_id] = {
            "shift_id": shift_id,
            "split": split,
            "tickets": len(tickets),
            "label_counts": {label: int(labels.get(label, 0)) for label in STATIONS},
        }
    return profiles


def _state(shift_count: int, label_counts: dict[str, int]) -> tuple[int, int, int, int]:
    return (
        min(MIN_TRAIN_SHIFTS, shift_count),
        min(MIN_LABEL_TICKETS, label_counts.get("blade", 0)),
        min(MIN_LABEL_TICKETS, label_counts.get("boot", 0)),
        min(MIN_LABEL_TICKETS, label_counts.get("fastener", 0)),
    )


def _component_options(
    train_nodes: list[str],
    holdout_nodes: list[str],
    train_neighbors: dict[str, set[str]],
    holdout_neighbors: dict[str, set[str]],
    profiles: dict[str, dict],
    bit_of: dict[str, int],
) -> dict[tuple[int, int, int, int], tuple[int, int, int, set[str]]]:
    """Return the best option for each capped minimum-constraint state."""
    options: dict[tuple[int, int, int, int], tuple[int, int, int, set[str]]] = {}

    def remember(selected_train: set[str], retained_holdout: set[str]) -> None:
        labels: Counter[str] = Counter()
        train_tickets = 0
        mask = 0
        for shift_id in selected_train:
            profile = profiles[shift_id]
            train_tickets += int(profile["tickets"])
            labels.update(profile["label_counts"])
            mask |= bit_of[shift_id]
        holdout_tickets = 0
        for shift_id in retained_holdout:
            holdout_tickets += int(profiles[shift_id]["tickets"])
            mask |= bit_of[shift_id]
        state = _state(len(selected_train), dict(labels))
        candidate = (holdout_tickets, train_tickets, mask, set(selected_train) | set(retained_holdout))
        old = options.get(state)
        if old is None or candidate[:3] > old[:3]:
            options[state] = candidate

    # Enumerate the smaller side.  For a fixed retained side, retaining every
    # compatible node on the other side is always optimal because weights are
    # positive and extra train tickets can only help the floors.
    if len(train_nodes) <= len(holdout_nodes):
        count = len(train_nodes)
        for raw_mask in range(1 << count):
            selected_train = {train_nodes[index] for index in range(count) if raw_mask & (1 << index)}
            blocked_holdout: set[str] = set()
            for shift_id in selected_train:
                blocked_holdout.update(train_neighbors.get(shift_id, set()))
            retained_holdout = {shift_id for shift_id in holdout_nodes if shift_id not in blocked_holdout}
            remember(selected_train, retained_holdout)
    else:
        count = len(holdout_nodes)
        for raw_mask in range(1 << count):
            retained_holdout = {holdout_nodes[index] for index in range(count) if raw_mask & (1 << index)}
            blocked_train: set[str] = set()
            for shift_id in retained_holdout:
                blocked_train.update(holdout_neighbors.get(shift_id, set()))
            selected_train = {shift_id for shift_id in train_nodes if shift_id not in blocked_train}
            remember(selected_train, retained_holdout)
    return options


def _milp_selection_impl(
    train_ids: list[str],
    holdout_ids: list[str],
    train_weights: list[int],
    holdout_weights: list[int],
    train_label_matrix: list[list[int]],
    edges: list[tuple[int, int]],
    all_ordered_ids: list[str],
) -> tuple[set[str], set[str]] | None:
    """Large-graph fallback using SciPy's bundled HiGHS MILP solver."""
    try:
        import numpy as np
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import csr_matrix
    except Exception:
        return None

    n_train = len(train_ids)
    n_holdout = len(holdout_ids)
    n_vars = n_train + n_holdout
    rows: list[np.ndarray] = []
    lower: list[float] = []
    upper: list[float] = []

    for train_index, holdout_index in edges:
        row = np.zeros(n_vars)
        row[train_index] = 1
        row[n_train + holdout_index] = 1
        rows.append(row)
        lower.append(-np.inf)
        upper.append(1.0)

    row = np.zeros(n_vars)
    row[:n_train] = 1
    rows.append(row)
    lower.append(MIN_TRAIN_SHIFTS)
    upper.append(np.inf)

    for label_index in range(len(STATIONS)):
        row = np.zeros(n_vars)
        for train_index, counts in enumerate(train_label_matrix):
            row[train_index] = counts[label_index]
        rows.append(row)
        lower.append(MIN_LABEL_TICKETS)
        upper.append(np.inf)

    row = np.zeros(n_vars)
    row[n_train:] = holdout_weights
    rows.append(row)
    lower.append(MIN_HOLDOUT_TICKETS)
    upper.append(np.inf)

    matrix = csr_matrix(np.vstack(rows)) if rows else csr_matrix((0, n_vars))
    constraints = [LinearConstraint(matrix, np.array(lower), np.array(upper))]
    integrality = np.ones(n_vars)
    bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))

    def solve(objective: np.ndarray, extra: LinearConstraint | None = None):
        used = constraints if extra is None else constraints + [extra]
        return milp(
            c=objective, integrality=integrality, bounds=bounds,
            constraints=used, options={"disp": False, "time_limit": 20},
        )

    first = solve(np.r_[np.zeros(n_train), -np.asarray(holdout_weights, dtype=float)])
    if not getattr(first, "success", False) or first.x is None:
        return None
    holdout_best = int(round(-float(first.fun)))

    equality_rows = [np.r_[np.zeros(n_train), np.asarray(holdout_weights, dtype=float)]]
    equality_lb = [holdout_best]
    equality_ub = [holdout_best]
    second = solve(
        np.r_[-np.asarray(train_weights, dtype=float), np.zeros(n_holdout)],
        LinearConstraint(csr_matrix(np.asarray(equality_rows)), equality_lb, equality_ub),
    )
    if not getattr(second, "success", False) or second.x is None:
        return None
    train_best = int(round(-float(second.fun)))

    fixed_rows = list(equality_rows)
    fixed_lb = list(equality_lb)
    fixed_ub = list(equality_ub)
    fixed_rows.append(np.r_[np.asarray(train_weights, dtype=float), np.zeros(n_holdout)])
    fixed_lb.append(train_best)
    fixed_ub.append(train_best)

    # For large graphs use stable rank weights.  Small/tie-sensitive graphs use
    # the exact big-integer lexicographic DP instead of this fallback.
    rank = {shift_id: len(all_ordered_ids) - index for index, shift_id in enumerate(all_ordered_ids)}
    tie_objective = np.array(
        [-rank[shift_id] for shift_id in train_ids]
        + [-rank[shift_id] for shift_id in holdout_ids],
        dtype=float,
    )
    third = solve(
        tie_objective,
        LinearConstraint(csr_matrix(np.asarray(fixed_rows)), fixed_lb, fixed_ub),
    )
    solution = third.x if getattr(third, "success", False) and third.x is not None else second.x
    retained_train = {train_ids[i] for i in range(n_train) if solution[i] >= 0.5}
    retained_holdout = {holdout_ids[i] for i in range(n_holdout) if solution[n_train + i] >= 0.5}
    return retained_train, retained_holdout


def _milp_selection(*args, **kwargs):
    try:
        return _milp_selection_impl(*args, **kwargs)
    except Exception:
        return None


def isolation_plan_from_rows(
    rows: list[dict],
    threshold: float | dict = DEFAULT_REPEAT_IOU_THRESHOLD,
    batch_size: int | None = None,
) -> dict[str, Any]:
    if isinstance(threshold, dict):
        options = threshold
        line = _threshold_from_settings(options)
        if batch_size is None:
            batch_size = _batch_size_from_settings(options)
    else:
        line = float(threshold)
    if batch_size is None:
        batch_size = DEFAULT_BATCH_SIZE

    profiles = build_shift_profiles(rows)
    train_ids = sorted(shift_id for shift_id, profile in profiles.items() if profile["split"] == "train")
    holdout_ids = sorted(shift_id for shift_id, profile in profiles.items() if profile["split"] == "holdout")
    pending_ids = sorted(shift_id for shift_id, profile in profiles.items() if profile["split"] == "pending")
    all_ids = sorted(profiles)
    bit_of = {shift_id: 1 << (len(all_ids) - 1 - index) for index, shift_id in enumerate(all_ids)}

    conflicts = detect_shift_conflicts(rows, line, batch_size)
    train_neighbors: dict[str, set[str]] = {shift_id: set() for shift_id in train_ids}
    holdout_neighbors: dict[str, set[str]] = {shift_id: set() for shift_id in holdout_ids}
    edge_pairs: list[tuple[str, str]] = []
    for edge in conflicts:
        train_id = edge["train_shift_id"]
        holdout_id = edge["holdout_shift_id"]
        train_neighbors[train_id].add(holdout_id)
        holdout_neighbors[holdout_id].add(train_id)
        edge_pairs.append((train_id, holdout_id))

    free_train = [shift_id for shift_id in train_ids if not train_neighbors[shift_id]]
    free_holdout = [shift_id for shift_id in holdout_ids if not holdout_neighbors[shift_id]]

    adjacency: dict[str, set[str]] = defaultdict(set)
    for train_id, holdout_id in edge_pairs:
        adjacency[train_id].add(holdout_id)
        adjacency[holdout_id].add(train_id)

    visited: set[str] = set()
    components: list[tuple[list[str], list[str]]] = []
    for start in sorted(adjacency):
        if start in visited:
            continue
        stack = [start]
        component: set[str] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.add(current)
            stack.extend(adjacency[current] - visited)
        components.append((
            sorted(shift_id for shift_id in component if profiles[shift_id]["split"] == "train"),
            sorted(shift_id for shift_id in component if profiles[shift_id]["split"] == "holdout"),
        ))

    # Exact DP over capped floors.  Each DP value is
    # (holdout tickets, train tickets, lexicographic bit mask).
    initial_labels: Counter[str] = Counter()
    initial_mask = 0
    initial_train_tickets = 0
    initial_holdout_tickets = 0
    for shift_id in free_train:
        profile = profiles[shift_id]
        initial_labels.update(profile["label_counts"])
        initial_train_tickets += profile["tickets"]
        initial_mask |= bit_of[shift_id]
    for shift_id in free_holdout:
        initial_holdout_tickets += profiles[shift_id]["tickets"]
        initial_mask |= bit_of[shift_id]

    dp: dict[tuple[int, int, int, int], tuple[int, int, int]] = {
        _state(len(free_train), dict(initial_labels)):
            (initial_holdout_tickets, initial_train_tickets, initial_mask),
    }

    use_milp = any(min(len(t_nodes), len(h_nodes)) > 18 for t_nodes, h_nodes in components)
    milp_result = None
    if use_milp:
        train_index = {shift_id: index for index, shift_id in enumerate(train_ids)}
        holdout_index = {shift_id: index for index, shift_id in enumerate(holdout_ids)}
        label_order = list(STATIONS)
        milp_result = _milp_selection(
            train_ids,
            holdout_ids,
            [profiles[shift_id]["tickets"] for shift_id in train_ids],
            [profiles[shift_id]["tickets"] for shift_id in holdout_ids],
            [[profiles[shift_id]["label_counts"][label] for label in label_order] for shift_id in train_ids],
            [(train_index[t], holdout_index[h]) for t, h in edge_pairs],
            all_ids,
        )

    if milp_result is not None:
        retained_train_set, retained_holdout_set = milp_result
        retained_mask = 0
        for shift_id in retained_train_set | retained_holdout_set:
            retained_mask |= bit_of[shift_id]
        dp = {_state(
            len(retained_train_set),
            {label: sum(profiles[s]["label_counts"][label] for s in retained_train_set) for label in STATIONS},
        ): (
            sum(profiles[s]["tickets"] for s in retained_holdout_set),
            sum(profiles[s]["tickets"] for s in retained_train_set),
            retained_mask,
        )}
        best_state = next(iter(dp))
        best_value = dp[best_state]
        retained = retained_train_set | retained_holdout_set
    else:
        for train_nodes, holdout_nodes in components:
            component_options = _component_options(
                train_nodes, holdout_nodes, train_neighbors, holdout_neighbors, profiles, bit_of,
            )
            next_dp: dict[tuple[int, int, int, int], tuple[int, int, int]] = {}
            for old_state, old_value in dp.items():
                for option_state, option_value in component_options.items():
                    merged_state = tuple(min(cap, old_state[i] + option_state[i]) for i, cap in enumerate((3, 2, 2, 2)))
                    candidate = (
                        old_value[0] + option_value[0],
                        old_value[1] + option_value[1],
                        old_value[2] | option_value[2],
                    )
                    old = next_dp.get(merged_state)
                    if old is None or candidate > old:
                        next_dp[merged_state] = candidate
            dp = next_dp

        required_state = (MIN_TRAIN_SHIFTS, MIN_LABEL_TICKETS, MIN_LABEL_TICKETS, MIN_LABEL_TICKETS)
        feasible_states = [
            (state, value) for state, value in dp.items()
            if state == required_state and value[0] >= MIN_HOLDOUT_TICKETS
        ]
        if feasible_states:
            best_state, best_value = max(feasible_states, key=lambda item: item[1])
        else:
            # Diagnostic choice: preserve the optimization order while keeping
            # at least one train shift so reports can still be rendered.
            nonempty = [(state, value) for state, value in dp.items() if state[0] >= 1]
            pool = nonempty or list(dp.items())
            best_state, best_value = max(pool, key=lambda item: item[1])

        retained_mask = best_value[2]
        retained = {shift_id for shift_id in all_ids if retained_mask & bit_of[shift_id]}

    retained_train = sorted(shift_id for shift_id in retained if profiles[shift_id]["split"] == "train")
    retained_holdout = sorted(shift_id for shift_id in retained if profiles[shift_id]["split"] == "holdout")
    quarantined_train = [shift_id for shift_id in train_ids if shift_id not in retained_train]
    quarantined_holdout = [shift_id for shift_id in holdout_ids if shift_id not in retained_holdout]

    retained_label_counts: Counter[str] = Counter()
    retained_train_tickets = 0
    for shift_id in retained_train:
        retained_label_counts.update(profiles[shift_id]["label_counts"])
        retained_train_tickets += profiles[shift_id]["tickets"]
    retained_holdout_tickets = sum(profiles[s]["tickets"] for s in retained_holdout)

    reasons: list[str] = []
    if len(retained_train) < MIN_TRAIN_SHIFTS:
        reasons.append(f"隔离后训练班不足 {MIN_TRAIN_SHIFTS} 个完整班次")
    for label in STATIONS:
        if retained_label_counts[label] < MIN_LABEL_TICKETS:
            reasons.append(f"隔离后{label} 类训练工单不足 {MIN_LABEL_TICKETS} 条")
    if retained_holdout_tickets < MIN_HOLDOUT_TICKETS:
        reasons.append(f"隔离后盲测工单不足 {MIN_HOLDOUT_TICKETS} 条")
    if not retained_train:
        reasons.append("隔离后没有可用于拟合的训练班次")

    feasible = not reasons
    plan: dict[str, Any] = {
        "feasible": feasible,
        "signable": feasible,
        "status": "signable" if feasible else "no_solution",
        "code": "isolation_feasible" if feasible else "isolation_infeasible",
        "reason": None if feasible else "；".join(reasons) + "，本次交班不予签核。",
        "threshold": line,
        "repeat_iou_threshold": line,
        "batch_size": int(batch_size),
        "tie_break": "shift_id_ascending",
        "minimums": {
            "train_shifts": MIN_TRAIN_SHIFTS,
            "label_tickets": MIN_LABEL_TICKETS,
            "holdout_tickets": MIN_HOLDOUT_TICKETS,
        },
        "shift_counts": {
            "train": len(train_ids),
            "holdout": len(holdout_ids),
            "pending": len(pending_ids),
            "retained_train": len(retained_train),
            "retained_holdout": len(retained_holdout),
            "quarantined_train": len(quarantined_train),
            "quarantined_holdout": len(quarantined_holdout),
        },
        "pending_shifts": pending_ids,
        "ticket_counts": {
            "train": sum(profiles[s]["tickets"] for s in train_ids),
            "holdout": sum(profiles[s]["tickets"] for s in holdout_ids),
            "blind": sum(profiles[s]["tickets"] for s in holdout_ids),
            "retained_train": retained_train_tickets,
            "retained_holdout": retained_holdout_tickets,
            "blind_after_isolation": retained_holdout_tickets,
        },
        "retained_train_shifts": retained_train,
        "retained_holdout_shifts": retained_holdout,
        "retained_shifts": sorted(retained),
        "selected_train_shifts": retained_train,
        "selected_holdout_shifts": retained_holdout,
        "selected_shifts": sorted(retained),
        "kept_train_shifts": retained_train,
        "kept_holdout_shifts": retained_holdout,
        "kept_shifts": sorted(retained),
        "surviving_shifts": sorted(retained),
        "retained_shift_ids": sorted(retained),
        "kept_shift_ids": sorted(retained),
        "selected_shift_ids": sorted(retained),
        "retained_train_shift_ids": retained_train,
        "retained_holdout_shift_ids": retained_holdout,
        "quarantined_train_shifts": quarantined_train,
        "quarantined_holdout_shifts": quarantined_holdout,
        "quarantined_shifts": sorted(quarantined_train + quarantined_holdout),
        "isolated_train_shifts": quarantined_train,
        "isolated_holdout_shifts": quarantined_holdout,
        "isolated_shifts": sorted(quarantined_train + quarantined_holdout),
        "conflicts": conflicts,
        "conflict_count": len(conflicts),
        "shift_conflict_count": len(conflicts),
        "repeated_pair_count": sum(int(edge["repeated_ticket_pairs"]) for edge in conflicts),
        "cross_batch_conflict_count": sum(int(edge.get("cross_batch_pair_count", 0)) for edge in conflicts),
        "retained_label_counts": {label: int(retained_label_counts[label]) for label in STATIONS},
        "shift_ticket_counts": {shift_id: int(profile["tickets"]) for shift_id, profile in profiles.items()},
    }
    plan["blind_tickets"] = retained_holdout_tickets
    plan["train_tickets"] = retained_train_tickets
    plan["blind_ticket_count"] = retained_holdout_tickets
    plan["holdout_ticket_count"] = retained_holdout_tickets
    plan["train_ticket_count"] = retained_train_tickets
    plan["optimal_blind_tickets"] = retained_holdout_tickets if feasible else None
    plan["optimal_train_tickets"] = retained_train_tickets if feasible else None
    plan["objective"] = {
        "blind_tickets": retained_holdout_tickets if feasible else None,
        "holdout_tickets": retained_holdout_tickets if feasible else None,
        "train_tickets": retained_train_tickets if feasible else None,
    }
    plan["handoff_shifts"] = sorted(retained)
    return plan


def build_isolation_plan(
    rows: list[dict],
    threshold: float | dict = DEFAULT_REPEAT_IOU_THRESHOLD,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Validate raw rows and build the deterministic isolation plan."""
    normalized = normalize_rows(coerce_rows(rows))
    return isolation_plan_from_rows(normalized, threshold, batch_size)


plan_isolation = build_isolation_plan
select_isolated_shifts = build_isolation_plan
choose_retained_shifts = build_isolation_plan
solve_shift_isolation = build_isolation_plan
select_shifts = build_isolation_plan
choose_shifts = build_isolation_plan
optimal_isolation_plan = build_isolation_plan
solve_isolation = build_isolation_plan
plan_shift_isolation = build_isolation_plan
solve_isolation_conflicts = build_isolation_plan
isolate_leaking_shifts = build_isolation_plan
quarantine_shifts = build_isolation_plan
optimize_retention = build_isolation_plan
choose_retention = build_isolation_plan


def earliest_shift_group(shift_ids: Iterable[str]) -> list[str]:
    """Tie-break helper: plain lexicographic shift numbers, matching reports."""
    return sorted(shift_ids)


def batch_check_all_conflicts(
    batches: list[list[dict]],
    threshold: float = DEFAULT_REPEAT_IOU_THRESHOLD,
) -> list[dict]:
    """Aggregate pre-split batches into whole-shift conflict edges."""
    pairs = find_repeated_pairs_in_batches(batches, threshold)
    edges: dict[tuple[str, str], dict] = {}
    for pair in pairs:
        key = (str(pair["train_shift_id"]), str(pair["holdout_shift_id"]))
        edge = edges.setdefault(key, {
            "train_shift_id": key[0],
            "holdout_shift_id": key[1],
            "max_iou": pair["iou"],
            "repeated_ticket_pairs": 0,
            "cross_batch_pair_count": 0,
        })
        edge["repeated_ticket_pairs"] += 1
        edge["max_iou"] = max(edge["max_iou"], pair["iou"])
        if pair.get("cross_batch"):
            edge["cross_batch_pair_count"] += 1
    return [edges[key] for key in sorted(edges)]


check_batch_conflicts = batch_check_all_conflicts
scan_batches = batch_check_all_conflicts
find_cross_batch_shift_conflicts = batch_check_all_conflicts
batch_duplicate_check = batch_check_all_conflicts
cross_batch_shift_conflicts = batch_check_all_conflicts


def check_cross_batch_conflicts(*batches, threshold: float = DEFAULT_REPEAT_IOU_THRESHOLD):
    """Variadic compatibility wrapper for pre-split batches."""
    if len(batches) == 1 and isinstance(batches[0], list) and (
        not batches[0] or isinstance(batches[0][0], list)
    ):
        prepared_batches = batches[0]
    else:
        prepared_batches = list(batches)
    return batch_check_all_conflicts(prepared_batches, threshold)


check_cross_batch = check_cross_batch_conflicts
