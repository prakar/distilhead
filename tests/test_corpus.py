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
    assert u[0].startswith("https://www.gutenberg.org")
    assert "https://aleph.gutenberg.org/2/6/8/2680/2680-0.txt" in u
    assert "https://mirrors.xmission.com/gutenberg/2/6/8/2680/2680.txt" in u
    assert cb.candidate_urls("https://example.org/a.txt") == ["https://example.org/a.txt"]


URLS = cb.candidate_urls("https://www.gutenberg.org/cache/epub/2680/pg2680.txt")


def test_blocked_host_is_dropped_and_a_404_only_skips_a_file_name():
    import io
    import urllib.error

    calls = []

    def f(url):
        calls.append(url)
        if "www.gutenberg.org" in url:
            raise cb.RateLimited("503 Retry-After 6.0 h")
        if url.endswith("-0.txt"):
            raise urllib.error.HTTPError(url, 404, "nf", {}, io.BytesIO())
        return b"ok"

    dead = {}
    data, used = cb.fetch_any(URLS, f, dead)
    assert data == b"ok" and used.endswith("2680.txt") and "www.gutenberg.org" in dead
    cb.fetch_any(URLS, f, dead)
    assert sum("www.gutenberg.org" in c for c in calls) == 1  # a blocked host is not hit again


def test_host_dropped_after_two_timeouts_and_all_dead_aborts():
    calls = []

    def slow(url):
        calls.append(url)
        raise TimeoutError("read timed out")

    dead = {}
    with pytest.raises(cb.RateLimited):
        cb.fetch_any(URLS, slow, dead)
    per_host = {}
    for c in calls:
        h = c.split("/")[2]
        per_host[h] = per_host.get(h, 0) + 1
    assert max(per_host.values()) == cb.MAX_TIMEOUTS


def test_base_corpus_is_kept_and_not_reused(toy, tmp_path):
    def w(n):
        return "".join(chr(97 + (n // 26**d) % 26) for d in range(4))

    def uniq(k, j):
        base = (k == "s2") * 5000 + j * 100
        return " ".join(w(base + i) + "ish" for i in range(100)) + "."

    books = {k: book("Alpha", [uniq(k, j) for j in range(20)]) for k in ("s1", "s2")}
    f = write_sources(tmp_path / "s.yaml", [src("s1", "a"), src("s2", "b")])
    a = cb.build(toy, f, tmp_path / "o1", target=8, fetch=fetcher(books))
    base = tmp_path / "o1/corpus/corpus.yaml"
    b = cb.build(toy, f, tmp_path / "o2", target=8, fetch=fetcher(books), seed=1, base=base)
    old = yaml.safe_load(base.read_text())["items"]
    new = yaml.safe_load((tmp_path / "o2/corpus/corpus.yaml").read_text())["items"]
    assert a["items"] == 8 and b["new_items"] == 8 and b["items"] == 16
    assert {i["id"] for i in old} <= {i["id"] for i in new}
    assert len({i["text"] for i in new}) == 16
