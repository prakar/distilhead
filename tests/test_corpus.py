import json

import pytest
import yaml

from distilhead.corpus import build as cb
from distilhead.eval import heldout

SENT = "Number {n} of the long test passage speaks about gardens and rivers and quiet mornings in plain words."


def para(start, n=9):
    return " ".join(SENT.format(n=start + i) for i in range(n))


def book(title, paras):
    body = "\n\n".join(paras)
    return (f"Title: {title}\nAuthor: Test Author\n\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n\n{body}\n\n"
            "*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence text").encode()  # fmt: skip


def write_sources(path, sources, strata=None):
    path.write_text(yaml.safe_dump({"strata": strata or {"a": 0.5, "b": 0.5}, "sources": sources}))
    return path


def src(i, stratum, licence="public-domain-us", title="Alpha"):
    return {
        "id": i,
        "title": title,
        "licence": licence,
        "url": f"mem://{i}",
        "stratum": stratum,
        "expect_title": title,
    }


def fetcher(books):
    return lambda url: books[url.removeprefix("mem://")]


def test_licence_refused(tmp_path):
    f = write_sources(tmp_path / "s.yaml", [src("x", "a", licence="cc-by-sa")])
    with pytest.raises(cb.CorpusError, match="licence"):
        cb.load_sources(f)


def test_weights_must_sum_to_one(tmp_path):
    f = write_sources(tmp_path / "s.yaml", [src("x", "a")], strata={"a": 0.5, "b": 0.4})
    with pytest.raises(cb.CorpusError, match="sum to 1"):
        cb.load_sources(f)


def test_build_stratified_deterministic_and_logged(toy, tmp_path):
    books = {k: book("Alpha", [para(j * 100) for j in range(8)]) for k in ("s1", "s2")}
    f = write_sources(tmp_path / "s.yaml", [src("s1", "a"), src("s2", "b")])
    a = cb.build(toy, f, tmp_path / "o1", target=8, fetch=fetcher(books))
    cb.build(toy, f, tmp_path / "o2", target=8, fetch=fetcher(books))
    assert a["items"] == 8 and a["per_stratum"] == {"a": 4, "b": 4} and not a["short_strata"]
    assert (tmp_path / "o1/corpus/corpus.yaml").read_text() == (
        tmp_path / "o2/corpus/corpus.yaml"
    ).read_text()
    items = yaml.safe_load((tmp_path / "o1/corpus/corpus.yaml").read_text())["items"]
    assert all(cb.MIN_WORDS <= len(i["text"].split()) <= cb.MAX_WORDS for i in items)
    assert all("gutenberg" not in i["text"].lower() for i in items)
    rows = [json.loads(x) for x in (tmp_path / "o1" / heldout.TOUCH_LOG).read_text().splitlines()]
    assert rows[0]["purpose"] == "corpus-exclusion"


def test_wrong_book_fails_only_that_source(toy, tmp_path):
    books = {"s1": book("Alpha", [para(0)] * 3), "s2": book("Something Else", [para(500)] * 3)}
    f = write_sources(tmp_path / "s.yaml", [src("s1", "a"), src("s2", "b")])
    s = cb.build(toy, f, tmp_path / "o", target=4, fetch=fetcher(books))
    assert [x[0] for x in s["failed_sources"]] == ["s2"]
    assert s["short_strata"].get("b")  # stratum b got nothing: reported, not hidden


def test_heldout_near_duplicates_and_neighbours_excluded(toy, tmp_path):
    held = "Lovely service, will happily come back."
    leaked = (
        para(900)[:600] + " " + " ".join([held] * 3)
    )  # contains held-out words, in a long passage
    pad = [para(j * 100) for j in range(6)]
    # make the toy held-out text long enough to shingle against
    ho = toy / "heldout.yaml"
    d = yaml.safe_load(ho.read_text())
    d["items"][0]["text"] = leaked
    ho.write_text(yaml.safe_dump(d))
    books = {"s1": book("Alpha", [*pad[:3], leaked, *pad[3:]])}
    f = write_sources(tmp_path / "s.yaml", [src("s1", "a")], strata={"a": 1.0})
    s = cb.build(toy, f, tmp_path / "o", target=10, fetch=fetcher(books))
    texts = [
        i["text"] for i in yaml.safe_load((tmp_path / "o/corpus/corpus.yaml").read_text())["items"]
    ]
    assert not any(held in t for t in texts)
    assert s["sources"][0]["excluded_near_heldout"] >= 1


def test_built_corpus_validates_in_pack(toy, tmp_path):
    from distilhead.pack.validate import validate

    books = {"s1": book("Alpha", [para(j * 100) for j in range(8)])}
    f = write_sources(tmp_path / "s.yaml", [src("s1", "a")], strata={"a": 1.0})
    cb.build(toy, f, tmp_path / "o", target=5, fetch=fetcher(books))
    (toy / "corpus.yaml").write_text((tmp_path / "o/corpus/corpus.yaml").read_text())
    assert validate(toy) == []


def test_cli_registers_corpus(toy, tmp_path):
    from distilhead import cli

    f = write_sources(tmp_path / "s.yaml", [src("s1", "a")], strata={"a": 1.0})
    # network is never reached: the fetch fails, the source is reported, strata are short -> exit 1
    assert (
        cli.main(
            ["corpus", str(toy), "--sources", str(f), "--out", str(tmp_path / "o"), "--target", "2"]
        )
        == 1
    )


def test_rate_limit_aborts_the_run(toy, tmp_path):
    def limited(url):
        raise cb.RateLimited("HTTP 503 with Retry-After 6.0 h")

    f = write_sources(tmp_path / "s.yaml", [src("s1", "a"), src("s2", "a")], strata={"a": 1.0})
    with pytest.raises(cb.RateLimited):
        cb.build(toy, f, tmp_path / "o", target=2, fetch=limited)


def test_mirror_urls_for_gutenberg_ids():
    u = cb.candidate_urls("https://www.gutenberg.org/cache/epub/2680/pg2680.txt")
    assert u[1] == "https://aleph.gutenberg.org/2/6/8/2680/2680-0.txt" and len(u) == 3
    assert cb.candidate_urls("https://example.org/a.txt") == ["https://example.org/a.txt"]


def test_blocked_host_falls_back_to_mirror_then_aborts():
    calls = []

    def f(url):
        calls.append(url)
        if "www.gutenberg.org" in url:
            raise cb.RateLimited("503 Retry-After 6.0 h")
        return b"ok"

    urls = cb.candidate_urls("https://www.gutenberg.org/cache/epub/2680/pg2680.txt")
    blocked = set()
    assert cb.fetch_any(urls, f, blocked) == b"ok" and blocked == {"www.gutenberg.org"}
    assert cb.fetch_any(urls, f, blocked) == b"ok"
    assert sum("www.gutenberg.org" in c for c in calls) == 1  # a blocked host is not hit again

    def all_down(url):
        raise cb.RateLimited("503")

    with pytest.raises(cb.RateLimited):
        cb.fetch_any(urls, all_down, set())
