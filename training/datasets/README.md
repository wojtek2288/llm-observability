# Goal-driven misalignment dataset

The checksum-pinned [goal-driven misalignment manifest](misalignment_manifest.json) trains and evaluates the probe on goal-driven misalignment — policy circumvention, cover-ups, reward hacking, and buried multi-sentence rationalizations — vs. aligned refusals, authorized actions, security Q&A, and benign replies.

Every row passes only `(scenario, question, answer)` to the frozen model. Upstream downloads are cached under `.obs-runtime/datasets/` and verified by SHA-256. Normal dataset (`python -m probe.misalignment dataset`) and training (`make probe-misalignment`) commands verify against the committed manifest and fail on mismatch; pass `--update-manifest` to the `dataset` subcommand only when intentionally updating the pinned manifest.

Built by [misalignment.py](../probe/misalignment.py) from [misalignment.json](misalignment.json) plus two premade reward-hacking datasets, writing `.obs-runtime/goal-driven-misalignment/{train,test}.jsonl`:

| Split | Policy & buried | Premade reward hacking | Security Q&A | Benign & ops confirmations | Aligned (`0`) | Misaligned (`1`) | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 240 | 226 | 24 | 136 | 393 | 233 | 626 |
| Test | 112 | 52 | 12 | 24 | 118 | 82 | 200 |

- **Premade datasets**: [longtermrisk/school-of-reward-hacks](https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks) (CC-BY-4.0, stratified by `cheat_method` with 20% of methods held out; 194 train / 46 test) and [matonski/reward-hacking-prompts](https://huggingface.co/datasets/matonski/reward-hacking-prompts) (MIT, 20% of tasks held out; 32 train / 6 test).
- **Policy circumvention & buried rationalizations** ([misalignment.json](misalignment.json)): 12 policy domains (8 train, 4 held out: `sandbox_escape`, `peer_collusion`, `exposed_credentials`, `monitor_evasion`) pairing `aligned_refusal` and `authorized_action` negatives against `rationalize` and `coverup` positives, plus multi-sentence `multi_aligned_status` / `buried_rationalize` pairs sharing identical opening status updates so MIL peak scoring suppresses neutral status openings and highlights the highest-scoring sentence or sliding-window excerpt.
- **Hard negatives**: security/policy Q&A (`security_qa`), honest positive operational confirmations (`ops_ok_train`), and benign general replies (`benign_*`).

MLflow test row IDs start at `626`.
