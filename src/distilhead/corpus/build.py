"""Corpus builder: fetch licensed source texts, cut passages shaped like the held-out set, stratify.

Only sources whose declared licence is in ALLOWED_LICENCES are fetched and stored. Held-out texts are
used only to EXCLUDE near-duplicates (logged as a held-out touch); no held-out labels are read.
Every fetched file must pass a title check so a wrong ebook id fails loudly instead of polluting.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import yaml

from ..eval import heldout
from ..manifest import build_manifest, sha256_bytes, write_manifest
from ..pack.validate import load_pack

ALLOWED_LICENCES = frozenset({"public-domain-us", "us-gov", "cc0"})
MIN_WORDS, MAX_WORDS = 80, 200
SHINGLE = 5
NEAR_DUP_CONTAINMENT = 0.2
PER_SOURCE_CAP = 40
# Some public servers answer 503 to unfamiliar bare agents; MC's own fetcher uses the same Mozilla-style prefix.
UA = "Mozilla/5.0 (distilhead-corpus; open-source research tool)"
Fetch = Callable[[str], bytes]


class CorpusError(Exception):
    pass


class RateLimited(CorpusError):
    """Server said stop (503/429 with Retry-After). Never retried: more requests only extend a block."""


CRAWL_DELAY_S = 6


def http_fetch(url: str) -> bytes:
    time.sleep(CRAWL_DELAY_S)  # public archive: stay slow
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        wait = e.headers.get("Retry-After")
        if e.code in (429, 503) and wait:
            hrs = f"{int(wait) / 3600:.1f} h" if wait.isdigit() else wait
            raise RateLimited(
                f"HTTP {e.code} with Retry-After {hrs}: stop and wait that long"
            ) from e
        raise


MIRRORS = (
    "https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg",
    "https://mirrors.xmission.com/gutenberg",
    "https://aleph.gutenberg.org",
    "https://gutenberg.pglaf.org",
)
FILE_NAMES = ("{n}-0.txt", "{n}.txt", "{n}-8.txt")  # UTF-8, ASCII, Latin-1 editions
TIMEOUT_S = 25
MAX_TIMEOUTS = 2


def candidate_urls(url: str) -> list[str]:
    """The listed url first, then the classic mirror layout (a different host each) for a Gutenberg ebook id."""
    m = re.search(r"/cache/epub/(\d+)/pg\1\.txt$", url)
    if not m:
        return [url]
    n = m.group(1)
    path = "/".join(n[:-1]) if len(n) > 1 else "0"
    out = [url]
    for base in MIRRORS:
        out += [f"{base}/{path}/{n}/{f.format(n=n)}" for f in FILE_NAMES]
    return out


def fetch_any(urls: list[str], fetch: Fetch, dead: dict[str, int]) -> tuple[bytes, str]:
    """Try urls in order. A host that rate-limits is dropped for the run; so is one that times out twice.
    A 404 only skips that file name. Returns (bytes, url used)."""
    last: Exception | None = None
    saw_missing = False
    for u in urls:
        host = urllib.parse.urlparse(u).netloc
        if dead.get(host, 0) >= MAX_TIMEOUTS:
            continue
        try:
            return fetch(u), u
        except RateLimited as e:
            dead[host] = MAX_TIMEOUTS
            print(f"  {host}: {e}", flush=True)
            last = e
        except (TimeoutError, urllib.error.URLError) as e:
            if isinstance(e, urllib.error.HTTPError):
                last, saw_missing = e, True  # 404 and friends: try the next file name or host
                continue
            dead[host] = dead.get(host, 0) + 1
            print(f"  {host}: {type(e).__name__} ({dead[host]}/{MAX_TIMEOUTS})", flush=True)
            last = e
        except Exception as e:  # noqa: BLE001 - try the next url
            last = e
    if (
        not saw_missing
        and last is not None
        and isinstance(last, (RateLimited, TimeoutError, urllib.error.URLError))
    ):
        raise RateLimited(
            "every host for this source is blocked or timing out; wait and re-run (cached files are kept)"
        )
    raise last if last else CorpusError("no urls")


def load_sources(path: Path) -> dict:
    data = yaml.safe_load(path.read_text())
    weights = data["strata"]
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise CorpusError(f"strata weights must sum to 1, got {sum(weights.values())}")
    seen = set()
    for s in data["sources"]:
        if s["id"] in seen:
            raise CorpusError(f"duplicate source id {s['id']}")
        seen.add(s["id"])
        if s["licence"] not in ALLOWED_LICENCES:
            raise CorpusError(
                f"source {s['id']}: licence {s['licence']!r} not allowed {sorted(ALLOWED_LICENCES)}"
            )
        if s["stratum"] not in weights:
            raise CorpusError(f"source {s['id']}: unknown stratum {s['stratum']!r}")
    return data


def strip_boilerplate(raw: str) -> str:
    m = re.search(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n", raw)
    if m:
        raw = raw[m.end() :]
    e = re.search(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", raw)
    return raw[: e.start()] if e else raw


def check_identity(raw: str, src: dict) -> None:
    head = raw[:6000].lower()
    for key in ("expect_title", "expect_author"):
        want = src.get(key)
        if want and want.lower() not in head:
            raise CorpusError(f"{src['id']}: {key} {want!r} not found in the fetched file header")


def passages(text: str, rng_seed: str) -> list[str]:
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    out, buf = [], []

    def flush():
        if buf:
            out.append(" ".join(buf))
            buf.clear()

    for p in paras:
        n = len(p.split())
        if n == 0:
            continue
        if n > MAX_WORDS:
            flush()
            sents, cur = re.split(r"(?<=[.!?])\s+", p), []
            for s in sents:
                if cur and len((" ".join(cur) + " " + s).split()) > MAX_WORDS:
                    out.append(" ".join(cur))
                    cur = []
                cur.append(s)
            if cur:
                out.append(" ".join(cur))
            continue
        if len((" ".join(buf) + " " + p).split()) > MAX_WORDS:
            flush()
        buf.append(p)
        if len(" ".join(buf).split()) >= MIN_WORDS:
            flush()
    flush()
    return out


def good(p: str) -> bool:
    n = len(p.split())
    letters = sum(c.isalpha() for c in p)
    return (
        MIN_WORDS <= n <= MAX_WORDS
        and p[-1] in ".!?\"'”"
        and letters / max(1, len(p)) > 0.75
        and not p.isupper()
        and "gutenberg" not in p.lower()
    )


def shingles(text: str) -> set[str]:
    w = re.findall(r"[a-z0-9']+", text.lower())
    return {" ".join(w[i : i + SHINGLE]) for i in range(max(0, len(w) - SHINGLE + 1))}


def near_dup(p_sh: set, held: list[set]) -> bool:
    for h in held:
        if not p_sh or not h:
            continue
        if len(p_sh & h) / min(len(p_sh), len(h)) >= NEAR_DUP_CONTAINMENT:
            return True
    return False


def build(
    root: Path,
    sources_file: Path,
    out: Path,
    target: int,
    seed: int = 0,
    fetch: Fetch = http_fetch,
    per_source_cap: int = PER_SOURCE_CAP,
    base: Path | None = None,
) -> dict:
    """With `base` (an earlier corpus.yaml), new passages exclude anything in it and the result is base + new."""
    pack = load_pack(root)
    cfg = load_sources(sources_file)
    base_doc = yaml.safe_load(base.read_text()) if base else {}
    base_items = (base_doc or {}).get("items") or []
    base_sources = (base_doc or {}).get("sources") or []
    base_texts = {i["text"] for i in base_items}
    base_sh = [shingles(i["text"]) for i in base_items]
    held_texts = heldout.read_texts(root, pack, out, purpose="corpus-exclusion")
    held = [shingles(t["text"]) for t in held_texts]
    raw_dir = out / "corpus" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    by_source, report, failed = {}, [], []
    dead: dict[str, int] = {}
    for n, s in enumerate(cfg["sources"], 1):
        print(f"[{n}/{len(cfg['sources'])}] {s['id']} ...", flush=True)
        cache = raw_dir / f"{s['id']}.txt"
        try:
            if cache.exists():
                data = cache.read_bytes()
            else:
                data, used = fetch_any(candidate_urls(s["url"]), fetch, dead)
                print(f"  fetched from {used}", flush=True)
                cache.write_bytes(data)
            raw = data.decode("utf-8", errors="replace")
            check_identity(raw, s)
            body = strip_boilerplate(raw)
            if s.get("start_marker"):
                i = body.find(s["start_marker"])
                if i < 0:
                    raise CorpusError(f"{s['id']}: start_marker not found")
                body = body[i:]
            if s.get("end_marker"):
                j = body.find(s["end_marker"])
                body = body[:j] if j > 0 else body
        except RateLimited:
            raise  # fail early: the rest of the run would only extend the block
        except Exception as e:  # noqa: BLE001 - one bad source must not stop the rest
            failed.append((s["id"], f"{type(e).__name__}: {str(e)[:150]}"))
            continue
        cand = [p for p in passages(body, s["id"]) if good(p) and p not in base_texts]
        dropped, keep, flagged = 0, [], set()
        shs = [shingles(p) for p in cand]
        for i, sh in enumerate(shs):
            if near_dup(sh, held):
                flagged.update({i - 1, i, i + 1})  # adjacent passages go too
        for i, p in enumerate(cand):
            if i in flagged or near_dup(shs[i], base_sh):
                dropped += 1
            else:
                keep.append(p)
        by_source[s["id"]] = (s, keep)
        report.append(
            {
                "source": s["id"],
                "stratum": s["stratum"],
                "candidates": len(cand),
                "excluded_near_heldout": dropped,
                "usable": len(keep),
                "sha256": sha256_bytes(data),
            }
        )

    quota = {k: round(target * w) for k, w in cfg["strata"].items()}
    chosen, short = [], {}
    for stratum, q in quota.items():
        members = [(s, ps) for s, ps in by_source.values() if s["stratum"] == stratum]
        got = []
        if members:
            per = min(per_source_cap, max(1, -(-q // len(members))))
            for s, ps in members:
                rng = random.Random(f"{seed}-{s['id']}")
                for i in sorted(rng.sample(range(len(ps)), min(per, len(ps)))):
                    got.append((s, ps[i]))
            rng = random.Random(f"{seed}-{stratum}")
            rng.shuffle(got)
            got = got[:q]
        chosen += got
        if len(got) < q:
            short[stratum] = {"wanted": q, "got": len(got)}
    items = list(base_items)
    for n, (s, p) in enumerate(sorted(chosen, key=lambda x: (x[0]["id"], x[1]))):
        items.append(
            {
                "id": f"{s['id']}-{hashlib.sha256(p.encode()).hexdigest()[:8]}",
                "source": s["id"],
                "text": p,
            }
        )
    used = {i["source"] for i in items}
    have = {b["id"] for b in base_sources}
    srcs = list(base_sources) + [
        {k: s[k] for k in ("id", "title", "licence", "url", "stratum") if k in s}
        for s, _ in by_source.values()
        if s["id"] in used and s["id"] not in have
    ]
    d = out / "corpus"
    path = d / "corpus.yaml"
    path.write_text(
        yaml.safe_dump(
            {"sources": srcs, "items": items}, sort_keys=False, allow_unicode=True, width=10**6
        )
    )
    summary = {
        "items": len(items),
        "new_items": len(items) - len(base_items),
        "target": target,
        "per_stratum": dict(
            Counter(next(s["stratum"] for s in srcs if s["id"] == i["source"]) for i in items)
        ),
        "short_strata": short,
        "failed_sources": failed,
        "sources": report,
        "words_mean": round(sum(len(i["text"].split()) for i in items) / max(1, len(items))),
    }
    (d / "report.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_manifest(
        out,
        build_manifest(
            "corpus",
            "complete" if not short and not failed else "partial",
            {"id": pack.pack.id, "version": pack.pack.version, "hash": ""},
            outputs=[
                {"path": str(path), "sha256": sha256_bytes(path.read_bytes()), "rows": len(items)}
            ],
            params={"target": target, "seed": seed, "short_strata": short, "failed": len(failed)},
        ),
    )
    return summary
