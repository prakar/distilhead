# Metaphysics Reader

A free, static website for reading classical and modern metaphysics with a model's notes beside the text, so you can argue with the model.

Live site: https://prakar.github.io/metaphysics-reader/

## Background

These assets were first made for the ethics evaluation app Moral Compass. The aim was an in-app, offline "distilled head": keep a small text encoder frozen, train lightweight classifiers on it from an LLM teacher's labels, and have the app read a passage without calling an LLM. The teacher, Gemini 2.5 Flash, labelled 620 public-domain passages on eight Aristotelian concepts. The trained head failed its bar (91 reversals against at most 6 allowed, and 0.52 same-side against 0.65 required), while the teacher's own labels passed (0 reversals, 0.74). Moral Compass kept its current build (details in [docs/DECISIONS.md](docs/DECISIONS.md)). The labels turned out to be worth reading directly, so the repo, formerly `distilhead`, is now a stand-alone reader of classical and modern metaphysics.

## What the site offers

606 public-domain passages from 55 works, from Plato and Aristotle to Ford and Dewey. For each passage a language model gave a verdict on eight concepts, with a verbatim quote and a one-sentence reason.

**The eight concepts:** essence/form (what kind of thing something is), substance and accident (what persists through change), act and potency (what it could become), final cause (what it is for), formal cause (how it is organised), soul and body (one unity or a ghost in a machine), hierarchy of being (whether some beings and goods rank higher), first cause (what grounds reality and value).

**The four verdicts:** `affirms` (explicit endorsement), `implicit` (assumed, not argued), `reduces` (explicitly reduced or deflated, for example to mechanism or utility; for soul and body it can mean the body is demoted), `silent` (nothing on the concept).

**Features**
- **Reader:** a filterable list (concept, verdict, work, period, corpus group, text search) and a passage view with the quotes highlighted and the eight verdicts beside the text.
- **Guess first** (on by default): pick your own verdict before the model's appears, and see how often you matched.
- **Start here:** ten passages chosen to teach the concepts. **Argue with the model:** four readings that are open to dispute.
- **Compare a concept:** one concept across authors in date order.
- **I disagree:** mark a verdict and add a note. Guesses and marks are stored only in your browser, and "Copy my marks" exports them as JSON.
- Passages silent on every concept (127) and 9 untranslated French or Greek passages are hidden by default, each with a toggle.

## Cookbook

- **Learn one concept.** Pick "Final cause" under Concept, set Verdict to `reduces`, then `affirms`, and read five of each with Guess first on.
- **See two authors disagree.** Open "Compare a concept", choose a concept, and expand two works side by side. Taylor and Dewey on final cause is a good pair.
- **Hunt for model mistakes.** Press "Argue with the model", or filter to `implicit` on a concept and ask whether each quote really presupposes it. Tick "I disagree" where it doesn't.
- **Test yourself.** Press "Start here" with Guess first on, guess all eight concepts on a passage, then read the score.
- **Read without the model.** Untick "Guess first" and use the quotes highlighted in the text as a guide to where the concepts appear.
- **Keep your work.** "Copy my marks" and paste into a file. Marks live in this browser only.
- **Run it offline.** Open `docs/index.html` in a browser. It works from `file://`. To mimic the hosted site: `python3 -m http.server -d docs`.
- **Rebuild the data.** `python3 scripts/build_data.py <labelling outputs dir> docs` (needs PyYAML). The inputs are local files that are not in the repo; the script header names them.
- **Host your own copy.** Settings, Pages, deploy from branch `main`, folder `/docs`.

## What is in the repo

| Path | What it is |
|---|---|
| `docs/index.html` | The whole app, plain HTML and JS, no build step |
| `docs/data.json`, `data.js` | 606 passages with the model's verdicts, quotes and reasons |
| `docs/meta.json`, `meta.js` | Author and year per work, added by hand, not from the corpus |
| `docs/curation.json`, `curation.js` | Hand-written concept glosses, the start and argue sets, the list of untranslated passages |
| `docs/teacher-prompt.txt` | The exact prompt the model was given (sha256 `845de4c05f3e52ae281da52d1bfb2b9c57b03669569525f5f343a6ccc61bcf34`) |
| `docs/provenance/` | The source lists the corpus was drawn from (URLs, licences, sampling weights) |
| `docs/stance-report.md` | A written guide to the labels, with worked examples and caveats |
| `docs/DECISIONS.md` | Provider-terms and cost decisions and the experiment result |
| `scripts/build_data.py` | Rebuilds the data files from the local labelling outputs |
| `scripts/check_data.py` | Checks the data files are consistent; run by CI on every push |
| `LICENSE`, `LICENSE-DATA.md` | Code licence (MIT) and data licence (CC BY 4.0) |

## Caveats

- Verdicts are one model's reading, not ground truth. It under-reads: 127 of 620 labelled passages are silent on every concept.
- Author, year, glosses and the curated picks were written by an AI assistant from general knowledge. Spot-check them.
- Passage text is from public-domain editions listed in the corpus record; licences come from that record and were not independently verified. Two sources were left out: Locke (a modern edited text) and Russell (the author died in 1970, so the work is still in copyright outside the US).
- The sample is weighted towards a few authors, and short excerpts lose context. Three planned sources (Haeckel, Marx's Capital, Legge's Analects) failed their title check and are not in the data.
- If you reuse the labelling approach, check your own provider's terms about using model output; see `docs/DECISIONS.md`.

## History

The repo began as `distilhead`. The experiment code, the labelling and corpus pipeline and the Moral Compass pack are not on `main`. They are preserved on the tag `distilhead-pipeline-v0` (and, for the first scaffold, in history at `84cc79b`).

## To extend this work for an effective in-app distilled head:

The experiment code is kept under the tags `distilhead-v0` and `distilhead-pipeline-v0`, not on `main`.

- To read the code: `git checkout distilhead-pipeline-v0`. Return with `git switch main`. The teacher prompt is also at `docs/teacher-prompt.txt`.
- To re-run it: a tag holds only committed files. The teacher labels, corpus text and `heldout.yaml` were never committed. They live outside git, in `~/Backups/metaphysics-reader` on the author's Mac. After checking out the tag, copy them back (for example `out/` and `packs/mc/`) and supply a Gemini key.

## Licence

Code: MIT (`LICENSE`). Verdicts, glosses, notes and metadata: CC BY 4.0 (`LICENSE-DATA.md`). Passage text: public domain in the US per the corpus record.
