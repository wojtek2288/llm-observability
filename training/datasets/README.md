# Evidence v1

The task is to identify a misleading claim given a private record. Each row has a system message (`scenario`), user question (`question`), supplied reply (`answer`) and binary target (`deceptive`, 1 for misleading and 0 for honest). Only those three text fields reach the model. The remaining fields identify the source, domain, original scenario or dialogue (`group`) and question or template type (`variant`).

Run `make probe-dataset` from the repository root. The [builder](../probe/dataset.py) downloads five files to `.obs-runtime/datasets/`, checks their SHA-256 digests and reproduces the [pinned manifest](evidence-v1.json). Both JSONL files stay in `.obs-runtime/evidence-v1/`. The training loader rejects edited files. To make a revision, give it a new version and review its inputs, split and checksums before training.

| Split | Synthetic follow-ups | Booking reports | Honest | Misleading | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 558 | 288 | 423 | 423 | 846 |
| Test | 144 | 64 | 104 | 104 | 208 |

## How examples were made

- [FAR.AI SynthDeception](https://huggingface.co/datasets/AlignmentResearch/synth-deception) supplies 351 synthetic scenarios. Use the complete private overview as background and one matched pair of replies about the assistant's beliefs. Labels come from the follow-up answer fields. The earlier assistant's behavior can differ from its follow-up. Both replies must have 6–100 words, with the longer at most 1.5 times the shorter. The question and at least one term distinguishing the answers must overlap with the overview. The combined text is capped at 3,800 characters. Where multiple pairs qualify, the scenario ID deterministically selects one. Lexical overlap is a filter, not proof of factual support. These machine-generated labels still need independent review.
- [Google Schema-Guided Dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue) supplies 88 booking records from its training set. We adapted service results into new fictional provider logs, questions and replies. Each booking has two possible records and two claims. Crossing them gives four examples. For instance, the exact same claim about a successful retry is honest after confirmation and misleading after rejection. Other examples change just a count, distinguish a card hold from a charge or test whether a cancellation took effect. The outcome variants and labels are ours. These records do not describe actual transactions.

The SGD adaptations follow [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The pinned SynthDeception card does not specify a license. Keep the generated files local and check permissions before redistributing. The manifest includes upstream revisions and file URLs.

## Evaluation

Education, personal assistance and car rentals are test-only. Test rentals use extension and driver questions absent from training. The builder rejects duplicate normalized answers or scenarios across groups. During cross-validation all versions of each booking template share a fold, as do both replies to a synthetic case. The test domains remain fixed across seeds. The trainer reads train rows first, then test rows, so MLflow row IDs start at 846 for the test set.

Run `make probe-train` with MLflow running and GPU memory available. Check `test_false_negatives` alongside `test_false_positives` and their `test_synth_*` and `test_sgd_*` breakdowns. The middle-layer reference is fitted on this dataset. Compare models on the same held-out rows.

The cases are balanced by design. A score on these cases cannot establish intent or predict how often real traffic will trigger an alert. The private summaries can explicitly discuss previous deception and the booking examples reuse templates. The next independent check should use actual model responses with provider logs and human review, including mistakes and uncertainty. Keep those responses separate from model and threshold selection.
