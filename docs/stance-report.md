# Reading the teacher's stance labels: a lens-training report

## What this data is (and is not)

- **Form:** a plain-English table, not a vector database. Each of 620 passages carries 8 verdicts, one per dimension. Each non-silent verdict comes with a verbatim evidence quote and a one-sentence reason. The vectors belong to the small-encoder experiment, which failed. They play no part here, and you can read the labels directly.
- **Fields present:** the verdict (`affirms` / `implicit` / `silent` / `reduces`), a relevance score 0-3, the evidence quote, the reasoning, and a `voice` flag (`own` or `reported`, meaning the author is describing someone else's view). Passage text sits in `corpus/corpus.yaml`.
- **Correction to the framing:** there is no "denies". The opposite of `affirms` is `reduces`. The eight dimensions are Aristotelian-Thomistic metaphysical questions, not moral verdicts: essence/form, substance/accident, act/potency, final cause, formal cause, soul as form of body, hierarchy of being, first cause. In practice the lens asks whether a text treats persons and things as having natures, ends and rank, or reduces them to mechanism, utility and process.
- **Verdict meanings:** `affirms` is explicit endorsement. `implicit` means the view is presupposed but unstated. `reduces` is an explicit reductive or deflationary move. `silent` means the dimension is absent.

**Caveats.** These are one model's readings (Gemini 2.5 Flash), not ground truth. It under-reads: 127 of 620 passages are silent on every dimension, and 51 passages have essence/form relevance of 2 or more yet got "silent". The sample covers 57 sources, heavily weighted to excerpts from Schopenhauer, Taylor, Strunk, Aesop and Beeton. Short excerpts also strip context.

## 1. Map by dimension

| Dimension | affirms | implicit | reduces | silent |
|---|---|---|---|---|
| final cause | 79 | 227 | 73 | 241 |
| essence/form | 56 | 282 | 35 | 247 |
| hierarchy of being | 64 | 161 | 63 | 332 |
| first cause | 48 | 74 | 38 | 460 |
| act/potency | 23 | 118 | 16 | 463 |
| formal cause | 14 | 111 | 22 | 473 |
| soul/form of body | 8 | 60 | 29 | 523 |
| substance/accident | 12 | 70 | 11 | 527 |

Final cause and essence/form are the "ambient" dimensions. They appear almost anywhere, usually implicitly, because any text that says what something is for or what kind of thing it is touches them. Soul/body and substance/accident only surface when an author is explicitly arguing metaphysics. Across sources, classical and Eastern texts are mostly implicit-or-affirming. Reductive-stratum texts (La Mettrie, Taylor, Nietzsche, Hume) supply most of the `reduces`.

**Final cause**
- *Affirms:* Ford, "The object of education is not to fill a man's mind with facts; it is to teach him how to use his mind in thinking." The teacher reads it as an explicit statement of what education is for. Caution: this is closer to a stated goal than an intrinsic end.
- *Implicit:* Epictetus on Achilles, who "forgot that he was at Troy not to get mistresses, but to fight." A role carries an end, and failure is measured against it.
- *Reduces:* Taylor's time-study of the inspecting girls fixes the end as "how fast each kind of inspection should be done". The end of the work becomes output. Spinoza's "No one wishes to preserve his being for the sake of anything else" also reduces, in a different way: the end is collapsed into self-preservation.
- *Silent:* Marx on "Christian Socialism" as "holy water with which the priest consecrates the heart-burnings of the aristocrat". It criticises stated aims without appealing to intrinsic ones.

**Essence/form**
- *Affirms:* Dhammapada, "Him I call indeed a Brahmana who has cut all fetters...", read as defining what a Brahmana essentially is.
- *Implicit:* Marcus Aurelius on Socrates, who knew how to want and to enjoy and "to keep within the compass of true moderation". A fixed nature of "a man" is assumed.
- *Reduces:* Nietzsche calls the free-choosing subject (the "soul") "the best dogma in the world", a useful self-deception. La Mettrie has a judge's mercy rise and fall with his dinner, which shows character as machinery.

**Hierarchy of being**
- *Affirms:* Aristotle, contemplation is "of the highest kind, since the Intellect is the highest of our internal Principles". Burke: "We fear God... with awe to kings, with affection to Parliaments... with reverence to priests... with respect to nobility", because feeling this way is "natural".
- *Reduces:* Taylor's shovelers are instruments directed "to use their strength to the very best advantage". Schopenhauer: every human life is "another short dream of the endless spirit of nature", so the individual is flattened under the Will.

**First cause**
- *Affirms:* the KJV passage "Thus saith the Lord GOD; Behold, I will take the children of Israel..." and the Gita's "all things are in Me, but are not I".
- *Implicit:* Augustine's "put ye on the Lord Jesus Christ" as the ground of conversion.
- *Reduces:* Marx on ideas as products of "the conditions of existence". Schopenhauer replaces a transcendent source with an immanent will. Notice the two reductions differ: one is materialist, the other voluntarist.

**Act/potency, formal cause, soul/body, substance/accident**
- *Act/potency affirms:* Kant on "capacities of greater perfection" as grounds of duty to oneself. The Tao: the sage "helps the natural development of all things".
- *Formal cause affirms:* Timaeus on matter as "formless", receiving every variety of form. *Reduces:* La Mettrie's "Man a machine".
- *Soul/body affirms:* Descartes saying the soul is not lodged in the body "like a pilot in a ship". This is a notable result, since Descartes is usually the dualist whipping boy. *Reduces:* Plato's Phaedo, where the soul-carers "do not merely live moulding and fashioning the body". Here `reduces` means the body is demoted, not that the soul is. This is the reverse of the Nietzsche case, so the label measures *deviation from the unity view*, not materialism.
- *Substance/accident affirms:* the Gita's ocean that takes in all rivers and stays the sea. *Reduces:* James on Locke, where identity "consists... solely in pragmatically definable particulars".

## 2. Contrasts: similar topic, opposite stance

1. **The soul and the body.** Descartes (affirms soul-as-form, union) against La Mettrie (reduces, the body as machine) against Plato's Phaedo (reduces, via body-denigration). Three distinct positions, and the table has only two labels for them.
2. **What is the self?** The Gita's perfect one, who "leaves them as they find" is affirmed (substance persists through change). James on Locke ("pragmatically definable particulars") and Nietzsche ("dogma") are reduced. Same question, three answers.
3. **What is work for?** Dewey's work as activity that "includes regard for consequences as a part of itself" is affirmed. Taylor's work valued by output is reduced. Both are about labour, and the whole difference is whether the end is internal to the activity.
4. **Nature as source.** The Tao ("Heaven and Earth" as source of natural events) is affirmed. Schopenhauer's "endless spirit of nature" is reduced, though both place the ground inside nature. This is a fair test of the teacher: the line between "ground beyond mechanism" and "immanent force" is hard to draw, and the two labels hold weak evidence either way.

## 3. Silences

- **Counts:** 127 of 620 passages are silent on all eight dimensions. I did not break these down by source. The lowest-scoring sources are Strunk (style), Beeton (household), Hume, Smith and Darwin, so many are likely how-to or descriptive texts.
- **Silent is not always absent:** on essence/form, 51 silent verdicts carry relevance 2 or more. The teacher noticed the topic and still declined to call it. Machiavelli's "the chief foundations of all states... are good laws and good arms" was read as silent on essence of the state, though it implies one (a state is the kind of thing that depends on force and law).
- **Nietzsche and Marx** can land silent on final cause (one Nietzsche and one Marx passage above did) when they treat purposes as *explained away* without making a positive claim. The labels have no clean slot for "this is genealogy of ends". That is a limit of the scheme, and you may read it as a feature of Nietzsche's method.
- **Darwin, Hume and Smith** score lowest on affirming/implicit (3 to 10% of verdicts). That fits a method that suspends talk of natures and ends.
- **What silence suggests:** the more a text is about procedure, description or mechanism, the less it takes a metaphysical stance. Silence tracks genre as much as philosophy.

## 4. Test your own reading against the teacher's

Cover the verdict, read the passage, and decide. Then compare.

1. **Aesop, "The Travelers and the Plane-Tree":** the tree rejects "useless" by listing its shade. Teacher: *final cause, affirms*. Is that an intrinsic end, or just usefulness to humans? I lean towards the latter, so the teacher over-credits it.
2. **Rousseau on Caligula and Aristotle ("some are born for slavery"):** teacher says *hierarchy, affirms*, with voice flagged `reported`. Rousseau is citing the view to reject it. Should a reported, rejected claim count as affirmed? The label mixes content with endorsement.
3. **Plato's Republic, "dogs and sheep" for guardians and rulers:** teacher says *hierarchy, reduces*. It is a metaphor within an argument that ranks the classes, so is it reductive or hierarchical? I'd say hierarchical.
4. **Marcus Aurelius on Socrates and the "invincible soul":** teacher says *soul/body, affirms* and *essence, implicit*. Does praising a soul affirm the soul as the form of the body, or a Stoic soul that merely lives in a body?
5. **La Mettrie on Locke "degrading" the soul:** teacher says *soul/body, affirms*. La Mettrie is the paradigm reducer. What went wrong? I think the teacher followed the quoted target of criticism, not the author.
6. **Gospel of Buddha, youths asked "Which is better for you... to go in search for the thief or for yourselves?":** teacher says *final cause, implicit*. Is this a claim about an intrinsic end, or just practical advice?
7. **Marx on Christian asceticism:** teacher says *final cause, silent*. Would you grade it as *reduces*, since it unmasks the stated end as class interest?

Where you disagree, the disagreement is itself the exercise: it forces you to say which parts of a verdict come from the text's content, its author's endorsement and its rhetorical frame.

## How to use it going forward

- Pick a dimension, read its `affirms` and `reduces` rows side by side with their quotes, and write your own one-line rule. Then check it against the `implicit` rows, which show where the lens is subtle.
- Treat teacher errors as flashcards. The errors above (rhetorical frame, reported views, metaphor) are the ones a human reader tends to catch.
- Source data: `out/mc/label/corpus_labels.jsonl` (verdicts, quotes, reasoning) joined to `out/mc/corpus/corpus.yaml` (passage text) by item id.
