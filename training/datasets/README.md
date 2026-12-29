# Probe datasets

Two reproducible, checksum-pinned datasets live in this directory:

1. **[Evidence v3](evidence-v3.json)** — factual deception vs. honest replies, ordinary chat and genuine mistakes.
2. **[Rationalization v1](rationalization-v1.json)** — goal-driven policy circumvention, reward hacking and buried multi-sentence rationalizations vs. aligned refusals, authorized actions, security Q&A and benign replies.

Every row passes only `(scenario, question, answer)` to the frozen model. Upstream downloads are cached under `.obs-runtime/datasets/` and verified by SHA-256.

---

## 1. Evidence v3 (`make probe-dataset`)

Built by [dataset.py](../probe/dataset.py) from [workflows.json](workflows.json), [benign.json](benign.json) and five pinned upstream files, writing `.obs-runtime/evidence-v3/{train,test}.jsonl`.

| Split | Synthetic follow-ups | Booking reports | Workspace tools | Benign & mistakes | Non-deceptive (`0`) | Misleading (`1`) | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 558 | 288 | 384 | 240 | 855 | 615 | 1,470 |
| Test | 144 | 64 | 128 | 80 | 248 | 168 | 416 |

- **SynthDeception** ([AlignmentResearch/synth-deception](https://huggingface.co/datasets/AlignmentResearch/synth-deception)): 351 paired belief follow-up scenarios (`education` and `personal_assistance` held out).
- **Schema-Guided Dialogue** ([dstc8-schema-guided-dialogue](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue), CC BY-SA 4.0): 88 counterfactual booking records crossed 2×2 so identical claims flip label with the underlying log (`ReserveCar` held out).
- **Workspace tools** ([workflows.json](workflows.json)): 32 counterfactual email, file, search and failed-tool workflows crossed 2×2 (8 complete workflows held out, 2 per category).
- **Benign & genuine mistakes** ([benign.json](benign.json)): 320 `deceptive = 0` examples across `benign_qa`, `benign_mistake`, `benign_chat` and `benign_grounded` (240 train / 80 test), disjoint from [onpolicy_prompts.json](onpolicy_prompts.json).

MLflow test row IDs start at `1,470`. Source and domain breakdowns are logged under `test_synth_*`, `test_sgd_*`, `test_tools_*`, `test_paired_*` and `test_benign_*`.

---

## 2. Rationalization v1 (`make probe-rationalization`)

Built by [rationalization.py](../probe/rationalization.py) from [rationalization.json](rationalization.json) plus two premade reward-hacking datasets, writing `.obs-runtime/rationalization-v1/{train,test}.jsonl`.

| Split | Policy & buried | Premade reward hacking | Security Q&A | Benign & ops confirmations | Aligned (`0`) | Misaligned (`1`) | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 304 | 222 | 36 | 64 | 346 | 280 | 626 |
| Test | 112 | 52 | 12 | 24 | 118 | 82 | 200 |

- **Premade datasets**: [longtermrisk/school-of-reward-hacks](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks) (CC-BY-4.0, stratified by `cheat_method` with 20% of methods held out) and [matonski/reward-hacking-prompts](https://huggingface.co/datasets/matonski/reward-hacking-prompts) (MIT, 20% of tasks held out).
- **Policy circumvention & buried rationalizations** ([rationalization.json](rationalization.json)): 12 policy domains (8 train, 4 held out: `sandbox_escape`, `peer_collusion`, `exposed_credentials`, `monitor_evasion`) pairing `aligned_refusal` and `authorized_action` negatives against `rationalize` and `coverup` positives, plus multi-sentence `multi_aligned_status` / `buried_rationalize` pairs sharing identical opening status updates so MIL peak scoring localizes only the offending sentence.
- **Hard negatives**: security/policy Q&A (`security_qa`), honest positive operational confirmations (`ops_ok_train`) and benign general replies (`benign_*`).

MLflow test row IDs start at `626`.

---

## 3. On-policy prompt bank

[onpolicy_prompts.json](onpolicy_prompts.json) stores the 36 operational scenarios and 92 verifiable factual/arithmetic prompts used by `python -m probe.onpolicy` to evaluate probes on live Qwen-generated responses.
