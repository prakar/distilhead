import json

import pytest

from distilhead import barlock
from distilhead.embed.embedders import HashEmbedder
from distilhead.train import heads

POS = "great lovely happy wonderful"
NEG = "broken awful angry terrible"


def setup(toy, out, bar_pass=True, prompt_b="p1"):
    barlock.lock(toy)
    items = [
        {"id": f"t{i}", "source": "toy-authored", "text": f"{(POS if i % 2 else NEG)} item{i}"}
        for i in range(12)
    ]
    (toy / "corpus.yaml").write_text(
        json.dumps({"sources": [{"id": "toy-authored", "licence": "MIT"}], "items": items})
    )
    (out / "label").mkdir(parents=True)
    rows = [
        {"item": i["id"], "ok": True, "model": "m", "prompt_sha": "p1",
         "labels": {"sentiment": "positive" if int(i["id"][1:]) % 2 else "negative",
                    "urgency": "low" if int(i["id"][1:]) % 2 else "high"}}
        for i in items
    ]  # fmt: skip
    (out / "label" / "corpus_labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "label" / "manifest.json").write_text(
        json.dumps({"params": {"model": "m", "prompt_sha": "p1"}})
    )
    (out / "label_corpus").mkdir()
    (out / "label_corpus" / "manifest.json").write_text(
        json.dumps({"params": {"model": "m", "prompt_sha": prompt_b}})
    )
    (out / "gate").mkdir()
    (out / "gate" / "manifest.json").write_text(json.dumps({"params": {"bar_pass": bar_pass}}))


def test_train_and_predict(toy, tmp_path):
    out = tmp_path / "out"
    setup(toy, out)
    s = heads.train(toy, out, HashEmbedder())
    assert s["passages"] == 12 and (out / "train" / "heads.json").exists()
    p = heads.predict(toy, out, HashEmbedder())
    assert p.exists() and p.read_text().strip()
    assert json.loads(p.read_text().splitlines()[0])["label"]


def test_refuses_failed_gate(toy, tmp_path):
    out = tmp_path / "out"
    setup(toy, out, bar_pass=False)
    with pytest.raises(heads.GateRefused):
        heads.train(toy, out, HashEmbedder())
    assert heads.train(toy, out, HashEmbedder(), gate_override="test")["gate"]["override_reason"]


def test_refuses_prompt_mismatch(toy, tmp_path):
    out = tmp_path / "out"
    setup(toy, out, prompt_b="p2")
    with pytest.raises(heads.GateRefused):
        heads.train(toy, out, HashEmbedder())


def test_diagnose_runs_offline(toy, tmp_path):
    from distilhead.train import diagnose

    out = tmp_path / "out"
    setup(toy, out)
    heads.train(toy, out, HashEmbedder())
    (out / "label" / "labels.jsonl").write_text("")
    txt = diagnose.diagnose(toy, out, HashEmbedder(), "sentiment", n=2)
    assert "DIMENSION sentiment" in txt and "WHOLE-DIMENSION SEPARATION" in txt


def test_trace_runs_offline(toy, tmp_path):
    import yaml

    from distilhead.train import trace

    out = tmp_path / "out"
    setup(toy, out)
    heads.train(toy, out, HashEmbedder())
    h = yaml.safe_load((toy / "heldout.yaml").read_text())["items"][0]["id"]
    rec = {"item": h, "ok": True, "reading": [], "labels": {}}
    (out / "label" / "labels.jsonl").write_text(json.dumps(rec) + "\n")
    (out / "label" / "corpus_labels.jsonl").write_text(
        "".join(json.dumps({**json.loads(ln), "reading": []}) + "\n"
                for ln in (out / "label" / "corpus_labels.jsonl").read_text().splitlines())
    )  # fmt: skip
    pf = tmp_path / "p.yaml"
    pf.write_text(yaml.safe_dump({"pairs": [["great lovely day", "awful broken day"]]}))
    txt = trace.trace(toy, out, HashEmbedder(), h, "sentiment", pairs=pf)
    assert "[1] INPUT" in txt and "[7] PAIR PROBE" in txt


def test_experiment_runs_offline(toy, tmp_path):
    import yaml

    from distilhead.train import experiment

    out = tmp_path / "out"
    setup(toy, out)
    pf = tmp_path / "p.yaml"
    pf.write_text(yaml.safe_dump({"pairs": [["great lovely day", "awful broken day"]]}))
    txt = experiment.run(toy, out, HashEmbedder(), pf, "sentiment")
    assert "A raw" in txt and "E exemplars" in txt and "PAIR PROBE" in txt


def test_weak_and_demoted_cells_are_left_out_of_training(toy, tmp_path):
    from distilhead.pack.validate import load_pack

    out = tmp_path / "out"
    setup(toy, out)
    pack = load_pack(toy)
    pack.head.min_strength, pack.head.drop_demoted = 3, True
    pack.teacher.output.strength_key = "strength"
    rd = lambda lab, st: [{"id": "sentiment", "label": lab, "strength": st}]
    rows = [
        {"item": "t1", "ok": True, "reading": rd("positive", 2)},
        {"item": "t2", "ok": True, "reading": rd("positive", 3)},
        {"item": "t3", "ok": True, "reading": rd("neutral", 1)},
    ]
    (out / "label" / "corpus_labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    items = [{"id": f"t{i}"} for i in (1, 2, 3)]
    drop = heads.dropped_cells(pack, out, items)
    assert drop == {("t1", "sentiment"): "weak"}
