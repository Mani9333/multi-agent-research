# Evaluating LLM Applications

Evaluating a language-model application means measuring whether its outputs are
correct, grounded, and useful. Unlike traditional software, outputs are not
deterministic, so evaluation relies on datasets of examples and scoring functions
rather than exact-match assertions.

Common techniques include reference-based metrics that compare an answer to a
known-good answer, and reference-free checks such as groundedness (is every claim
supported by the retrieved context?) and relevance. A popular pattern is
"LLM-as-a-judge", where a second model scores an answer against a rubric; it is
cheap and scalable but must itself be validated against human judgement.

For retrieval-augmented systems, evaluation is split into retrieval quality
(precision and recall of the retrieved chunks) and generation quality
(faithfulness and helpfulness of the final answer). Tracking both separately is
the fastest way to find where a pipeline is failing.
