# Metaphysics Reader

A small website for learning Aristotelian-style metaphysics by arguing with a model. It shows 611 public-domain passages, each read by a language model on eight concepts: essence/form, substance/accident, act/potency, final cause, formal cause, soul and body, hierarchy of being, and first cause. For every concept the model gives a verdict, a verbatim quote and a one-sentence reason. You read the passage, make your own call, and compare.

Live site: https://prakar.github.io/metaphysics-reader/

## How to use it

- **Start here** opens ten passages picked to teach the concepts. **Argue with the model** opens four readings that are open to dispute.
- **Guess first** hides the model's verdict until you choose your own. Turn it off to just read.
- **Compare a concept** lines up one concept across authors in date order.
- Mark "I disagree" with a note. Guesses and marks live only in your browser (localStorage). "Copy my marks" exports them as JSON.

Verdicts: `affirms` (explicit endorsement), `implicit` (assumed, not argued), `reduces` (explicitly reduced or deflated, for example to mechanism or utility), `silent` (nothing on the concept).

## Run it locally

Open `docs/index.html` in a browser. It works from `file://` (it falls back to the `.js` copies of the data). To mimic the hosted site: `python3 -m http.server -d docs`.

## What is in `docs/`

| File | What it is |
|---|---|
| `index.html` | The whole app, plain HTML and JS, no build step |
| `data.json` (`data.js`) | 611 passages with the model's verdicts, quotes and reasons |
| `meta.json` (`meta.js`) | Author and year per work, added by hand, not from the corpus |
| `curation.json` (`curation.js`) | Hand-written concept glosses, the start set, argue-with-the-model notes, and the list of untranslated passages |
| `DECISIONS.md` | Provider-terms and cost decisions from the labelling run |

`scripts/build_data.py` rebuilds `data.json` from the local labelling outputs (not in the repo). Usage is in its header.

## Caveats

- Verdicts are one model's reading (Gemini 2.5 Flash), not ground truth. It under-reads: 127 of 620 labelled passages were silent on every concept, and these are hidden by default.
- Author, year, glosses and the curated picks were written by an AI assistant from general knowledge. Spot-check them.
- Nine passages are untranslated French or Greek. They are hidden by default (found with a simple word-frequency check, not a language detector).
- Passage text is from public-domain editions listed in the corpus record; licences come from that record and were not independently verified. One source with a modern edited text (Locke, Hackett edition) was left out.
- The sample is 57 works, weighted towards a few authors, and short excerpts lose context.

## Hosting

GitHub Pages: Settings, Pages, deploy from branch `main`, folder `/docs`.

## History

This repo began as `distilhead`, an experiment to keep a small text encoder frozen and train a light classifier head on it from an LLM teacher's labels. The head failed its pre-set bar (it followed topic, not stance), while the teacher's labels passed it, so the labels are now read directly on the site. The experiment code was removed from `main`; find it in git history at commit `84cc79b`. Provider-terms notes and decisions are kept in [docs/DECISIONS.md](docs/DECISIONS.md).

## Licence

Code: MIT. Passage text: public domain per the corpus record.
