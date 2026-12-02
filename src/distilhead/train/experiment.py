"""Light, offline comparison of feature variants, judged ONLY by cross-validation on the training passages.

Variants (per dimension):
  A  raw frozen-encoder vector (what `train` uses today)
  B  centred: subtract the training mean, drop the top components (the shared 'everything is similar' part)
  C  rubric closeness: z-scored cosine of the passage, and of its best sentence, to each label's rubric text
  D  B and C together (every column z-scored)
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


def _z(a: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return (a - mu) / np.where(sd == 0, 1.0, sd)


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
    mean, comps = fit_centring(x)
    xb = centre(x, mean, comps)
    cfg = pack.head
    groups = [i["source"] for i in items]
    L, table, per_dim = [], {}, {}
    for d in pack.dimensions:
        cl = pack.label_sets[d.label_set].labels
        P = np.stack([embedder.embed(proto[d.id][c]).mean(axis=0) for c in cl])
        P = P / np.linalg.norm(P, axis=1, keepdims=True)
        fc = rubric_features(x, sx, P)
        mu, sd = fc.mean(axis=0), fc.std(axis=0)
        zc = _z(fc, mu, sd)
        bm, bs = xb.mean(axis=0), xb.std(axis=0)
        zb = _z(xb, bm, bs)
        y = [labels[i["id"]][d.id] for i in items]
        res = {}
        for name, feats in (
            ("A raw", x),
            ("B centred", xb),
            ("C rubric", zc),
            ("D B+C", np.hstack([zb, zc])),
        ):
            h = fit_head(feats, y, cfg.c_grid, cfg.seed, cfg.class_weight, groups=groups)
            cv = h.get("cv_balanced_accuracy") or {}
            res[name] = max(cv.values()) if cv else float("nan")
        per_dim[d.id] = (res, dict.fromkeys(cl, 0) | {c: y.count(c) for c in set(y)})
        for k, v in res.items():
            table.setdefault(k, []).append(v)
        d_state = (mean, comps, P, mu, sd, bm, bs, y)
        if d.id == pair_dimension:
            pair_state = d_state
    L.append(
        "5-fold CV balanced accuracy on TRAINING passages, whole books held out together (chance = 0.25 for 4 labels; higher is better)"
    )
    L.append(f"{'dimension':22s}" + "".join(f"{k:>12s}" for k in table))
    for d in pack.dimensions:
        L.append(f"{d.id:22s}" + "".join(f"{per_dim[d.id][0][k]:12.3f}" for k in table))
    L.append(f"{'MEAN':22s}" + "".join(f"{np.nanmean(v):12.3f}" for v in table.values()))
    if pairs and pair_dimension:
        mean, comps, P, mu, sd, bm, bs, y = pair_state
        d = next(d for d in pack.dimensions if d.id == pair_dimension)
        cl = pack.label_sets[d.label_set].labels

        def feats(txts):
            e = embedder.embed(txts)
            ss = [embedder.embed(_sentences(t)) for t in txts]
            eb = centre(e, mean, comps)
            zc = _z(rubric_features(e, ss, P), mu, sd)
            return {
                "A raw": e,
                "B centred": eb,
                "C rubric": zc,
                "D B+C": np.hstack([_z(eb, bm, bs), zc]),
            }

        cache = {}
        zc_tr = _z(rubric_features(x, sx, P), mu, sd)
        zb_tr = _z(xb, bm, bs)
        tr = {"A raw": x, "B centred": xb, "C rubric": zc_tr, "D B+C": np.hstack([zb_tr, zc_tr])}
        for k, f in tr.items():
            cache[k] = fit_head(f, y, cfg.c_grid, cfg.seed, cfg.class_weight)
        L += [
            "",
            f"PAIR PROBE on {pair_dimension}: label each variant gives to text A | text B (a good variant tells them apart)",
        ]
        for a, b in (load_yaml(pairs) or {}).get("pairs", []):
            fe = feats([a, b])
            row = []
            for k, h in cache.items():
                sc = fe[k] @ np.array(h["coef"]).T + np.array(h["intercept"])
                row.append(
                    f"{k[0]}: {h['classes'][int(np.argmax(sc[0]))]}|{h['classes'][int(np.argmax(sc[1]))]}"
                )
            L.append("   " + "   ".join(row))
            L.append(f"      A: {a[:100]}")
            L.append(f"      B: {b[:100]}")
    (out / "train" / "experiment.json").write_text(
        json.dumps({k: [float(t) for t in v] for k, v in table.items()}) + "\n"
    )
    return "\n".join(L)
