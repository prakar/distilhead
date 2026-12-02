"""Light, offline comparison of feature variants, judged ONLY by cross-validation on the training passages.

Variants (per dimension):
  A  raw frozen-encoder vector (what `train` uses today)
  C  rubric closeness: z-scored cosine of the passage, and of its best sentence, to each label's rubric text
  E  exemplar closeness: how close the passage's sentences are to the teacher's evidence quotes for each
     label (strong readings only, never from the passage's own book)
  A+E both
No held-out text or label is read here. A pair probe shows whether each variant can tell two texts apart.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from ..embed.embedders import Embedder
from ..pack.validate import load_pack, load_yaml
from .heads import embed_cached, fit_head, load_training_set


def _sentences(text: str) -> list[str]:
    s = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if len(x.split()) >= 3]
    return s or [text]


def centre(x: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    z = x - mean
    z = z - (z @ comps.T) @ comps
    n = np.linalg.norm(z, axis=1, keepdims=True)
    return z / np.where(n == 0, 1.0, n)


def fit_centring(x: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt[:k]


def rubric_features(whole: np.ndarray, sent: list[np.ndarray], protos: np.ndarray) -> np.ndarray:
    """Per label: cosine of whole passage, best sentence, mean sentence. Rows = passages."""
    rows = []
    for w, s in zip(whole, sent, strict=True):
        sims = s @ protos.T
        rows.append(np.concatenate([w @ protos.T, sims.max(axis=0), sims.mean(axis=0)]))
    return np.array(rows)


def exemplar_features(
    sx: list[np.ndarray],
    src: list[str],
    banks: dict[str, tuple[np.ndarray, list[str]]],
    top: int = 5,
) -> np.ndarray:
    """Per label: mean of the `top` best exemplar matches (best sentence each), exemplars from the
    passage's own source excluded; then the best match over all labels (low = nothing addressed)."""
    rows = []
    for s, own in zip(sx, src, strict=True):
        f, best = [], []
        for e, es in banks.values():
            keep = [k for k, o in enumerate(es) if o != own]
            sims = (s @ e[keep].T).max(axis=0) if keep else np.zeros(1)
            t = np.sort(sims)[::-1][:top]
            f += [float(t.mean()), float(t[0])]
            best.append(float(t[0]))
        rows.append(f + [max(best, default=0.0)])
    return np.array(rows)


def _z(a: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (a - mu) / np.where(sd == 0, 1.0, sd)


def exemplar_banks(pack, out: Path, items: list[dict], labels: dict, embedder: Embedder, tag: str):
    """{dimension: {label: (embeddings, source of each exemplar)}} from the teacher's own evidence quotes."""
    o, h = pack.teacher.output, pack.head
    src = {i["id"]: i["source"] for i in items}
    want = {d.id: pack.label_sets[d.label_set].abstain for d in pack.dimensions}
    quotes: dict[str, dict[str, list[tuple[str, str]]]] = {d: {} for d in want}
    for ln in (out / "label" / "corpus_labels.jsonl").read_text().splitlines():
        rec = json.loads(ln)
        if not rec.get("ok") or rec["item"] not in src:
            continue
        for r in rec.get("reading", []):
            d, q = r.get(o.id_key), str(r.get(o.quote_key) or "").strip()
            lab = labels[rec["item"]].get(d)
            strong = (o.strength_key is None) or int(r.get(o.strength_key) or 0) >= (
                h.min_strength or 0
            )
            if d in want and q and lab and lab != want[d] and strong and len(q.split()) >= 4:
                quotes[d].setdefault(lab, []).append((q[:400], src[rec["item"]]))
    banks = {}
    for d, by in quotes.items():
        banks[d] = {}
        for lab, qs in by.items():
            e = embed_cached(embedder, [q for q, _ in qs], out / "train", f"{tag}|quotes|{d}|{lab}")
            banks[d][lab] = (e, [s for _, s in qs])
    return banks


def run(
    root: Path,
    out: Path,
    embedder: Embedder,
    pairs: Path | None = None,
    pair_dimension: str | None = None,
) -> str:
    pack = load_pack(root)
    tag = f"{pack.encoder.id}@{pack.encoder.revision}"
    items, labels = load_training_set(root, out, pack)
    texts = [i["text"] for i in items]
    x = embed_cached(embedder, texts, out / "train", tag)
    sents = [_sentences(t) for t in texts]
    flat = [s for ss in sents for s in ss]
    fx = embed_cached(embedder, flat, out / "train", tag + "|sentences")
    cuts = np.cumsum([0] + [len(s) for s in sents])
    sx = [fx[cuts[i] : cuts[i + 1]] for i in range(len(sents))]
    proto = load_yaml(root / pack.files.prototypes)
    banks = exemplar_banks(pack, out, items, labels, embedder, tag)
    cfg = pack.head
    groups = [i["source"] for i in items]
    L, table, per_dim, state = [], {}, {}, {}
    for d in pack.dimensions:
        cl = pack.label_sets[d.label_set].labels
        P = np.stack([embedder.embed(proto[d.id][c]).mean(axis=0) for c in cl])
        P = P / np.linalg.norm(P, axis=1, keepdims=True)
        fc = rubric_features(x, sx, P)
        mu, sd = fc.mean(axis=0), fc.std(axis=0)
        zc = _z(fc, mu, sd)
        fe = exemplar_features(sx, groups, banks[d.id])
        em, es = fe.mean(axis=0), fe.std(axis=0)
        ze = _z(fe, em, es)
        y = [labels[i["id"]][d.id] for i in items]
        views = {"A raw": x, "C rubric": zc, "E exemplars": ze, "A+E": np.hstack([x, ze])}
        res = {}
        for name, feats in views.items():
            h = fit_head(feats, y, cfg.c_grid, cfg.seed, cfg.class_weight, groups=groups)
            cv = h.get("cv_balanced_accuracy") or {}
            res[name] = max(cv.values()) if cv else float("nan")
            if d.id == pair_dimension:
                state[name] = h
        per_dim[d.id] = res
        for k, v in res.items():
            table.setdefault(k, []).append(v)
        if d.id == pair_dimension:
            pstate = (P, mu, sd, em, es, banks[d.id])
    L.append(
        "5-fold CV balanced accuracy on TRAINING passages, whole books held out together"
        " (chance = 0.25 for 4 labels; exemplars never come from the passage's own book)"
    )
    L.append(f"{'dimension':22s}" + "".join(f"{k:>13s}" for k in table))
    for d in pack.dimensions:
        L.append(f"{d.id:22s}" + "".join(f"{per_dim[d.id][k]:13.3f}" for k in table))
    L.append(f"{'MEAN':22s}" + "".join(f"{np.nanmean(v):13.3f}" for v in table.values()))
    if pairs and pair_dimension:
        P, mu, sd, em, es, bank = pstate

        def feats(txts):
            e = embedder.embed(txts)
            ss = [embedder.embed(_sentences(t)) for t in txts]
            zc = _z(rubric_features(e, ss, P), mu, sd)
            ze = _z(exemplar_features(ss, [""] * len(ss), bank), em, es)
            return {"A raw": e, "C rubric": zc, "E exemplars": ze, "A+E": np.hstack([e, ze])}

        L += ["", f"PAIR PROBE on {pair_dimension}: label each view gives to text A | text B"]
        for a, b in (load_yaml(pairs) or {}).get("pairs", []):
            f = feats([a, b])
            row = []
            for k, h in state.items():
                sc = f[k] @ np.array(h["coef"]).T + np.array(h["intercept"])
                row.append(
                    f"{k}: {h['classes'][int(np.argmax(sc[0]))]}|{h['classes'][int(np.argmax(sc[1]))]}"
                )
            L += ["   " + "   ".join(row), f"      A: {a[:100]}", f"      B: {b[:100]}"]
    (out / "train" / "experiment.json").write_text(
        json.dumps({k: [float(t) for t in v] for k, v in table.items()}) + "\n"
    )
    return "\n".join(L)
