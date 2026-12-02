"""One-dimension case study: why does the head reverse on the held-out cells it gets most confidently wrong?

Read-only and offline. Shows, per cell: reference vs teacher vs head label, the head's class probabilities,
the nearest training passages (what the head effectively learned from), and the rubric text of each label.
Held-out reads are logged like any other.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..embed.embedders import Embedder
from ..eval import heldout
from ..eval.metrics import side
from ..pack.validate import load_pack, load_yaml
from .heads import embed_cached, load_training_set


def _softmax(s: np.ndarray) -> np.ndarray:
    e = np.exp(s - s.max())
    return e / e.sum()


def diagnose(root: Path, out: Path, embedder: Embedder, dimension: str, n: int = 5) -> str:
    pack = load_pack(root)
    dim = next(d for d in pack.dimensions if d.id == dimension)
    ls = pack.label_sets[dim.label_set]
    model = json.loads((out / "train" / "heads.json").read_text())
    h = model["heads"][dimension]
    classes, coef, icpt = h["classes"], np.array(h["coef"]), np.array(h["intercept"])
    items = {i["id"]: i for i in heldout.read_texts(root, pack, out, purpose="diagnose")}
    ref = heldout.read_reference(root, pack, out, purpose="diagnose")
    locks = heldout.read_locks(root, pack)
    teacher = {}
    for ln in (out / "label" / "labels.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r.get("ok"):
            teacher[r["item"]] = r["labels"].get(dimension)
    proto = (load_yaml(root / pack.files.prototypes) or {}).get(dimension, {})

    tr_items, tr_labels = load_training_set(root, out, pack)
    tr_x = embed_cached(
        embedder,
        [i["text"] for i in tr_items],
        out / "train",
        f"{pack.encoder.id}@{pack.encoder.revision}",
    )
    tr_y = [tr_labels[i["id"]][dimension] for i in tr_items]
    ids = [i for i in items if (i, dimension) in ref and (i, dimension) not in locks]
    x = embedder.embed([items[i]["text"] for i in ids])
    prob = np.array([_softmax(r) for r in x @ coef.T + icpt])
    pred = [classes[int(np.argmax(p))] for p in prob]

    rows = []
    for k, i in enumerate(ids):
        r, p = ref[(i, dimension)], pred[k]
        if {side(ls, r), side(ls, p)} == {"A", "B"}:
            rows.append((float(prob[k].max()), k, i))
    rows.sort(reverse=True)
    sims = x @ tr_x.T
    lines = [
        f"DIMENSION {dimension}: {dim.definition}",
        f"head classes {classes}; training counts {h['counts']}",
        f"reversals in this dimension: {len(rows)} of {len(ids)} cells. Showing the {n} most confident.",
        "",
    ]
    for conf, k, i in rows[:n]:
        top = np.argsort(-sims[k])[:3]
        lines += [
            "=" * 100,
            f"ITEM {i}   reference={ref[(i, dimension)]}   teacher={teacher.get(i)}   head={pred[k]} (confidence {conf:.2f})",
            "head probabilities: "
            + ", ".join(f"{c}={p:.2f}" for c, p in zip(classes, prob[k], strict=True)),
            "TEXT: " + items[i]["text"][:600].replace("\n", " "),
            "-- nearest training passages (cosine, teacher label for this dimension):",
        ]
        for t in top:
            lines.append(
                f"   {sims[k][t]:.2f} [{tr_y[t]}] {tr_items[t]['source']}: {tr_items[t]['text'][:220]}"
            )
        lines.append(
            f"-- same-label evidence: nearest neighbour agrees with the head: {tr_y[top[0]] == pred[k]}"
            f"; with the reference: {tr_y[top[0]] == ref[(i, dimension)]}"
        )
        for lab in dict.fromkeys([ref[(i, dimension)], pred[k]]):
            lines.append(f"-- rubric for {lab}: {' '.join(proto.get(lab, []))[:260]}")
    lines += [
        "",
        "=" * 100,
        "WHOLE-DIMENSION SEPARATION (how topical vs label-driven the embedding is)",
    ]
    y = np.array(tr_y)
    tt = tr_x @ tr_x.T
    np.fill_diagonal(tt, np.nan)
    for c in classes:
        m = y == c
        if m.sum() > 1:
            within = np.nanmean(tt[np.ix_(m, m)])
            between = np.nanmean(tt[np.ix_(m, ~m)])
            lines.append(
                f"  {c:10s} n={int(m.sum()):4d} mean cosine within class {within:.3f}, to other classes {between:.3f}"
            )
    src = np.array([i["source"] for i in tr_items])
    same = np.mean(
        [np.nanmean(tt[a][src == src[a]]) for a in range(len(src)) if (src == src[a]).sum() > 1]
    )
    lines.append(
        f"  mean cosine to passages of the SAME source {same:.3f} (topic/author effect to compare against the above)"
    )
    return "\n".join(lines)
