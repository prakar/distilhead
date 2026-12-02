"""Train one linear head per dimension on frozen-encoder embeddings of teacher-labelled passages.

Guards first (fail early): bar lock intact, the teacher-ceiling gate passed, and the corpus labels come
from the same teacher model and prompt as the gate. No held-out text or label is read here. C is chosen by
cross-validation on the training passages only. The model is a plain JSON file (auditable, portable).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .. import barlock
from ..embed.embedders import Embedder
from ..eval import heldout
from ..manifest import build_manifest, sha256_bytes, sha256_file, write_manifest
from ..pack.validate import load_pack, load_yaml


class GateRefused(Exception):
    pass


def check_gate(out: Path, override_reason: str | None) -> dict:
    """The teacher-ceiling gate must have passed, for the same teacher and prompt as the corpus labels."""
    problems = []
    gate = out / "gate" / "manifest.json"
    if not gate.exists():
        problems.append("no gate result: run `distilhead gate` first")
    elif not json.loads(gate.read_text())["params"].get("bar_pass"):
        problems.append("the teacher-ceiling gate FAILED the bar")
    try:
        a = json.loads((out / "label" / "manifest.json").read_text())["params"]
        b = json.loads((out / "label_corpus" / "manifest.json").read_text())["params"]
        if (a["model"], a["prompt_sha"]) != (b["model"], b["prompt_sha"]):
            problems.append(
                "the gate teacher/prompt differs from the corpus labelling teacher/prompt"
            )
    except FileNotFoundError:
        problems.append("missing label manifests (held-out and corpus)")
    if problems and not (override_reason or "").strip():
        raise GateRefused(
            "; ".join(problems) + ". Override only with --gate-override-reason '<why>' (logged)."
        )
    return {"problems": problems, "override_reason": (override_reason or "").strip() or None}


def load_training_set(root: Path, out: Path, pack) -> tuple[list[dict], dict[str, dict[str, str]]]:
    man = json.loads((out / "label_corpus" / "manifest.json").read_text())["params"]
    items = {i["id"]: i for i in (load_yaml(root / pack.files.corpus) or {}).get("items", [])}
    labels = {}
    for ln in (out / "label" / "corpus_labels.jsonl").read_text().splitlines():
        r = json.loads(ln)
        if (
            r.get("ok")
            and (r["model"], r["prompt_sha"]) == (man["model"], man["prompt_sha"])
            and r["item"] in items
        ):
            labels[r["item"]] = r["labels"]
    if not labels:
        raise ValueError("no usable corpus labels")
    return [items[i] for i in labels], labels


def embed_cached(embedder: Embedder, texts: list[str], cache: Path, tag: str) -> np.ndarray:
    key = hashlib.sha256((tag + "\0" + "\0".join(texts)).encode()).hexdigest()[:16]
    f = cache / f"emb_{key}.npy"
    if f.exists():
        return np.load(f)
    x = embedder.embed(texts)
    cache.mkdir(parents=True, exist_ok=True)
    np.save(f, x)
    return x


def fit_head(
    x: np.ndarray,
    y: list[str],
    c_grid: list[float],
    seed: int,
    class_weight: str,
    groups: list[str] | None = None,
) -> dict:
    """`groups` (the source of each passage) keeps every source wholly in one fold, so cross-validation
    measures generalising to an unseen book, not recognising a book it already saw."""
    classes = sorted(set(y))
    counts = {c: y.count(c) for c in classes}
    if len(classes) < 2:
        return {
            "classes": classes,
            "coef": [[0.0] * x.shape[1]],
            "intercept": [0.0],
            "c": None,
            "cv": None,
            "counts": counts,
        }
    k = min(5, min(counts.values()))
    if groups and len(set(groups)) < k:
        groups = None  # too few sources to hold whole books out
    best_c, scores = c_grid[len(c_grid) // 2], {}
    if k >= 2:
        for c in c_grid:
            fold = []
            splitter = (
                StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(x, y, groups)
                if groups
                else StratifiedKFold(k, shuffle=True, random_state=seed).split(x, y)
            )
            for tr, te in splitter:
                m = LogisticRegression(
                    C=c, class_weight=class_weight, max_iter=2000, random_state=seed
                )
                m.fit(x[tr], np.array(y)[tr])
                fold.append(balanced_accuracy_score(np.array(y)[te], m.predict(x[te])))
            scores[c] = float(np.mean(fold))
        best_c = max(scores, key=lambda c: (scores[c], -c))
    m = LogisticRegression(
        C=best_c, class_weight=class_weight, max_iter=2000, random_state=seed
    ).fit(x, y)
    coef = m.coef_ if len(m.classes_) > 2 else np.vstack([-m.coef_[0], m.coef_[0]])
    icpt = m.intercept_ if len(m.classes_) > 2 else np.array([-m.intercept_[0], m.intercept_[0]])
    return {
        "classes": [str(c) for c in m.classes_],
        "coef": coef.tolist(),
        "intercept": icpt.tolist(),
        "c": best_c,
        "cv_balanced_accuracy": scores or None,
        "counts": counts,
    }


def train(root: Path, out: Path, embedder: Embedder, gate_override: str | None = None) -> dict:
    barlock.verify(root)
    gate = check_gate(out, gate_override)
    pack = load_pack(root)
    items, labels = load_training_set(root, out, pack)
    x = embed_cached(
        embedder,
        [i["text"] for i in items],
        out / "train",
        f"{pack.encoder.id}@{pack.encoder.revision}",
    )
    heads = {}
    for d in pack.dimensions:
        y = [labels[i["id"]][d.id] for i in items]
        heads[d.id] = fit_head(
            x,
            y,
            pack.head.c_grid,
            pack.head.seed,
            pack.head.class_weight,
            groups=[i["source"] for i in items],
        )
    model = {
        "encoder": {
            "id": pack.encoder.id,
            "revision": pack.encoder.revision,
            "pooling": pack.encoder.pooling,
        },
        "passages": len(items),
        "heads": heads,
    }
    p = out / "train" / "heads.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, sort_keys=True) + "\n")
    write_manifest(
        out,
        build_manifest(
            "train",
            "complete",
            {"id": pack.pack.id, "version": pack.pack.version, "hash": barlock.verify(root)},
            inputs=[
                {
                    "path": str(out / "label" / "corpus_labels.jsonl"),
                    "sha256": sha256_file(out / "label" / "corpus_labels.jsonl"),
                }
            ],
            outputs=[{"path": str(p), "sha256": sha256_bytes(p.read_bytes()), "rows": len(items)}],
            params={"gate": gate, "encoder": model["encoder"]},
        ),
    )
    return {
        "passages": len(items),
        "gate": gate,
        "heads": {
            k: {"c": v["c"], "counts": v["counts"], "cv": v.get("cv_balanced_accuracy")}
            for k, v in heads.items()
        },
    }


def predict(root: Path, out: Path, embedder: Embedder) -> Path:
    pack = load_pack(root)
    model = json.loads((out / "train" / "heads.json").read_text())
    enc = model["encoder"]
    if (enc["id"], enc["revision"]) != (pack.encoder.id, pack.encoder.revision):
        raise ValueError("heads were trained with a different encoder than the pack now declares")
    items = heldout.read_texts(root, pack, out, purpose="predict")
    x = embedder.embed([i["text"] for i in items])
    rows = []
    for d in pack.dimensions:
        h = model["heads"][d.id]
        scores = x @ np.array(h["coef"]).T + np.array(h["intercept"])
        for it, s in zip(items, scores, strict=True):
            rows.append(
                {"item": it["id"], "dimension": d.id, "label": h["classes"][int(np.argmax(s))]}
            )
    p = out / "predict" / "predictions.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    write_manifest(
        out,
        build_manifest(
            "predict",
            "complete",
            {"id": pack.pack.id, "version": pack.pack.version, "hash": ""},
            outputs=[{"path": str(p), "sha256": sha256_file(p), "rows": len(rows)}],
            params={"encoder": enc},
        ),
    )
    return p
