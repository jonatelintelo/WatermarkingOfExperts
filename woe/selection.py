"""The rule for the operating point δ of a sweep on the tune split, free of torch.

Among the watermark adapters whose relative perplexity change does not exceed the reference sampler's at the same δ (the
eligible ones), the operating point is the knee of the tune-split curve of TPR against the perplexity change, found by
Kneedle (Satopää et al., 2011); ties go to the smaller δ. With fewer than three eligible δ there is no curve to bend, and
the highest TPR is chosen (ties: the lower perplexity change). The knee lies outside the grid when no eligible δ is above
the chord (the curve has not bent within the grid) or when it falls on the first or last eligible δ; `knee_outside_grid`
then names the side, and the grid should be extended on that side before the rule is applied again.
"""
from __future__ import annotations


def kneedle_distances(points: list[dict]) -> list[float]:
    """Kneedle on a concave increasing curve: the perplexity change (x) and the TPR (y) of the points scaled to [0, 1] by their
    ranges, and each point's height above the diagonal, y - x; the knee is the largest. Zero for a degenerate range."""
    xs = [p["rel_ppl_change"] for p in points]
    ys = [p["tpr"] for p in points]
    x_span, y_span = max(xs) - min(xs), max(ys) - min(ys)
    if x_span <= 0 or y_span <= 0:
        return [0.0] * len(points)
    return [(y - min(ys)) / y_span - (x - min(xs)) / x_span for x, y in zip(xs, ys)]


def select_operating_point(points: list[dict]) -> dict:
    """`points`: one dict per set with `name`, `delta`, `reference` (True for the reference sampler), `tpr` and
    `rel_ppl_change`. Returns the selected adapter and δ, the rule used, each eligible point's Kneedle distance, whether the
    knee lies outside the grid, and the eligibility verdict of every adapter."""
    reference = {p["delta"]: p for p in points if p["reference"]}
    verdicts, eligible = [], []
    for p in (q for q in points if not q["reference"]):
        ref = reference.get(p["delta"])
        if ref is None or p["rel_ppl_change"] is None or ref["rel_ppl_change"] is None:
            verdicts.append({"name": p["name"], "delta": p["delta"], "eligible": None,
                             "why": "no reference or no perplexity at this delta"})
            continue
        ok = p["rel_ppl_change"] <= ref["rel_ppl_change"]
        verdicts.append({"name": p["name"], "delta": p["delta"], "eligible": ok, "rel_ppl_change": p["rel_ppl_change"],
                         "reference_rel_ppl_change": ref["rel_ppl_change"], "tpr": p["tpr"]})
        if ok and p["tpr"] is not None:
            eligible.append(p)
    eligible.sort(key=lambda p: p["delta"])
    distances = kneedle_distances(eligible) if len(eligible) >= 3 else []
    if distances:
        chosen = eligible[max(range(len(eligible)), key=lambda i: (distances[i], -eligible[i]["delta"]))]
    else:
        chosen = max(eligible, key=lambda p: (p["tpr"], -p["rel_ppl_change"])) if eligible else None
    outside = None
    if distances:
        at = eligible.index(chosen)
        if max(distances) <= 0 or at == len(eligible) - 1:
            outside = "above"
        elif at == 0:
            outside = "below"
    return {"selected": chosen["name"] if chosen else None, "selected_delta": chosen["delta"] if chosen else None,
            "rule": "kneedle" if distances else "highest TPR (fewer than three eligible deltas)",
            "kneedle_distance": {p["name"]: d for p, d in zip(eligible, distances)}, "knee_outside_grid": outside,
            "verdicts": verdicts}
