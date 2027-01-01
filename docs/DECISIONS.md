# Decisions

From the labelling run that produced the data behind the Metaphysics Reader. D2 and D3 describe tooling that has since been removed from `main` (it stays in git history at commit `84cc79b` and on the archived pipeline branch, see the README).

Not legal advice. Check YOUR provider's current terms before use.

## D1. Provider terms (records as of 2026-11-26; owner to verify links and re-check at build time)
- **Gemini API: allowed (default).** Terms (effective 2026-03-23) forbid using the Services "to develop models that compete with the Services"; no clause found against training on Output. Never enable grounding with Search/Maps. Link: https://ai.google.dev/gemini-api/terms (added from memory, not checked by Claude; owner to verify).
- **xAI: denied in code.** Enterprise ToS s3.2 forbids using Output "to train any foundation models, large language models, or other AI systems" unless an order form allows it. Link: https://x.ai/legal/terms-of-service-enterprise (added from memory, not checked by Claude; owner to verify).
- **OpenAI: denied in code.** Bills over budget and has a competing-model clause. Link: https://openai.com/policies/service-terms/ (added from memory, not checked by Claude; owner to verify).
- Any other provider needs `<pack>/terms/<provider>.yaml` with `clause_url`, `date`, `summary`, and a line here.

## D2. Cost cap
Default and maximum pack cap is $5. Raising it needs the logged `Ledger.raise_cap(new, who, reason)` path; the tool never runs without a finite cap.

## D3. Scope
Python only in v1. Code licence MIT.

## D4. First pack: the embedding head did not pass the bar (2026-12-02)
- Frozen bge-small-en-v1.5 plus one linear head per dimension, trained on Gemini labels of 620 public-domain passages, scored 91 reversals and 0.52 same-side on the 483 counted held-out cells (bar: at most 6 and at least 0.65). Teacher alone passes (0 reversals, 0.74), so the limit is the encoder-plus-head, not the labels.
- Tried and rejected: more data (350 to 620 passages, no change), dropping weak and reported labels (41 reversals, but only by going silent), centring, rubric closeness, exemplar closeness (all below the raw embedding in book-held-out cross-validation).
- Not tried: a larger encoder (about 400 MB, against the light-app goal), encoder fine-tuning, a learned label direction from contrast pairs, a two-stage head.
- Decision: the app that pack was built for keeps its current build. The labelled passages became the Metaphysics Reader.
