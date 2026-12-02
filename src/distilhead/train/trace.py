"""Follow ONE passage through the whole pipeline for one dimension, to see where the label signal gets lost.

Stages printed: input -> teacher reading -> reference -> embedding (nearest training evidence per label)
-> head (probabilities, bias) -> per-sentence head output -> optional pair probe (does the embedding
separate two texts that differ only in their label?). Offline, $0. Held-out reads are logged.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..embed.embedders import Embedder
from ..eval import heldout
from ..pack.validate import load_pack, load_yaml
from .heads import embed_cached, load_training_set


def _softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


def _reading(rec: dict, pack, dimension: str) -> dict:
    o = pack.teacher.output
    return next((r for r in rec.get("reading", []) if r.get(o.id_key) == dimension), {})


def _extra(r: dict, pack) -> str:
    o = pack.teacher.output
    skip = {o.id_key, o.label_key, o.quote_key}
    return "; ".join(f"{k}={str(v)[:80]}" for k, v in r.items() if k not in skip and v)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]


def trace(
    root: Path,
    out: Path,
    embedder: Embedder,
    item: str,
    dimension: str,
    pairs: Path | None = None,
) -> str:
    pack = load_pack(root)
    o = pack.teacher.output
    model = json.loads((out / "train" / "heads.json").read_text())
    h = model["heads"][dimension]
    classes, coef, icpt = h["classes"], np.array(h["coef"]), np.array(h["intercept"])

    def head(x):
        return [(classes[int(np.argmax(s))], _softmax(s)) for s in x @ coef.T + icpt]

    texts = {i["id"]: i["text"] for i in heldout.read_texts(root, pack, out, purpose="trace")}
    ref = heldout.read_reference(root, pack, out, purpose="trace")
    text = texts[item]
    teacher = {}
    for ln in (out / "label" / "labels.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r["item"] == item and r.get("ok"):
            teacher = r
    tr = _reading(teacher, pack, dimension)

    L = [f"ITEM {item}   DIMENSION {dimension}", "", "[1] INPUT", text, ""]
    L += [
        "[2] TEACHER (what the student is trained to imitate)",
        f"   label={tr.get(o.label_key)}  ({_extra(tr, pack)})",
        f"   evidence quote: {str(tr.get(o.quote_key))[:300]}",
        f"[3] REFERENCE label: {ref.get((item, dimension))}",
        "",
    ]
    tr_items, tr_labels = load_training_set(root, out, pack)
    tr_x = embed_cached(
        embedder,
        [i["text"] for i in tr_items],
        out / "train",
        f"{pack.encoder.id}@{pack.encoder.revision}",
    )
    tr_y = np.array([tr_labels[i["id"]][dimension] for i in tr_items])
    recs = {}
    for ln in (out / "label" / "corpus_labels.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if r.get("ok"):
            recs[r["item"]] = r
    x = embedder.embed([text])
    sims = (x @ tr_x.T)[0]

    L += ["[4] EMBEDDING: closest training passage for EACH label (does material like this exist?)"]
    for c in classes:
        idx = np.where(tr_y == c)[0]
        t = idx[int(np.argmax(sims[idx]))]
        rd = _reading(recs[tr_items[t]["id"]], pack, dimension)
        L += [
            f"   {c:9s} best cosine {sims[t]:.2f}  ({tr_items[t]['source']})",
            f"      passage: {tr_items[t]['text'][:200]}",
            f"      teacher quote: {str(rd.get(o.quote_key))[:160]}  [{_extra(rd, pack)}]",
        ]
    L += [
        f"   spread of cosines to ALL training passages: min {sims.min():.2f} max {sims.max():.2f}",
        "",
    ]

    lab, p = head(x)[0]
    L += [
        "[5] HEAD",
        "   probabilities: " + ", ".join(f"{c}={v:.2f}" for c, v in zip(classes, p, strict=True)),
        "   bias (intercepts): "
        + ", ".join(f"{c}={v:+.2f}" for c, v in zip(classes, icpt, strict=True)),
        f"   training counts: {h['counts']}   chosen C={h['c']}",
        f"   head says: {lab}",
        "",
        "[6] PER SENTENCE (is the signal localised in one sentence?)",
    ]
    ss = _sentences(text)
    if ss:
        for s, (lb, pp) in zip(ss, head(embedder.embed(ss)), strict=True):
            L.append(f"   {lb:9s} {pp.max():.2f}  {s[:140]}")
    if pairs:
        L += [
            "",
            "[7] PAIR PROBE (texts that differ only in their label; cosine near 1.00 = encoder cannot tell)",
        ]
        for a, b in (load_yaml(pairs) or {}).get("pairs", []):
            xa, xb = embedder.embed([a, b])
            (la, pa), (lb, pb) = head(np.vstack([xa, xb]))
            L += [
                f"   cosine {float(xa @ xb):.3f}   head: {la} ({pa.max():.2f})  vs  {lb} ({pb.max():.2f})",
                f"      A: {a[:120]}",
                f"      B: {b[:120]}",
            ]
    return "\n".join(L)
