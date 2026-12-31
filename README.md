# Metaphysics Reader

A small website for learning classical metaphysics by arguing with a language model's reading of 611 public-domain passages.

Live site: https://prakar.github.io/metaphysics-reader/

The full description (how to use it, what is in `docs/`, caveats, hosting) is in [docs/README.md](docs/README.md). The site itself is plain HTML and JS in `docs/`; open `docs/index.html` in a browser to run it locally.

## History

This repo began as `distilhead`, an experiment to keep a small text encoder frozen and train a light classifier head on it from an LLM teacher's labels. The head failed its pre-set bar, while the teacher's labels passed it, so the labels are now read directly on the site. The experiment code is still here (`src/distilhead`, `packs/toy`, `tests`, `tools`, `DECISIONS.md`). Its core must stay free of domain words, which a CI test enforces, so site content lives in `docs/`.

Experiment setup: `mise install`, `uv sync`, `uv run pytest`.

## Provider terms

Using an LLM's output to train a model may be restricted by your provider's terms. Check yours. See `DECISIONS.md`.

## Licence

Code: MIT. Passage text: public domain per the corpus record.
