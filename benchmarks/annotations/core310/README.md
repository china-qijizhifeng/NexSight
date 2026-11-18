# Core310

[eval.jsonl](eval.jsonl) is the active evaluation input: one JSON object per question, 310 unique question IDs, and 108 unique source videos. The file preserves the frozen question text, reference answers, answer specifications, and evidence metadata without reformatting.

[qa.jsonl](qa.jsonl) is a lightweight index containing only `question_id`, `video`, `video_id`, `type`, `question`, `answer`, and `answer_spec`. It omits evidence metadata and is intended for browsing, not as a replacement input for evidence-based diagnostics. [manifest.json](manifest.json) records release hashes, counts, and the exclusion. The [benchmark profile](../../../configs/benchmarks/core310.yaml) points to the active evaluator input.

| Property | Value |
| --- | --- |
| Questions | 310 |
| Source videos | 108 |
| Excluded from the preceding Core311 version | `nxsnew100_20261026_030_720` |
| SHA-256 of `eval.jsonl` | `51c128a9e6ad4a923568190d6a054cd93ce3ca7d3d9d2285f0922f1a3b7f167e` |

## Capabilities

| `type` | Questions |
| --- | ---: |
| `temporal_boundary` | 50 |
| `cross_window_count` | 32 |
| `unlocalized_fact_retrieval` | 69 |
| `identity_tracking` | 45 |
| `event_order` | 60 |
| `state_attribute_change` | 54 |
| **Total** | **310** |

## Record fields

- `question_id`, `question`, and `type`: stable ID, question text, and capability.
- `video` and `video_id`: source-video references for resolving local media.
- `answer` and `answer_spec`: the reference answer and structured grading specification. There are 307 string-valued answers and three list-valued ordered answers; consumers must preserve their meaning rather than flatten or edit the stored annotations.
- `evidence`, `window`, and `source`: temporal/evidence metadata and provenance. Evidence records can include timestamps, frame metadata, artifact paths, and hashes.

Videos and evidence images are not included. Resolve the video references against your own local media root and relative evidence paths against the corresponding artifact root. Retained artifact paths and hashes are provenance references, not downloadable files supplied by this release. The question file also does not contain model predictions or experiment scores.

## Using this version

For the Direct or tool evaluator, select `benchmarks/annotations/core310/eval.jsonl` as `--data` and supply the appropriate video root. See [the evaluation guide](../../../docs/EVALUATION.md) for complete configuration and commands. Its example budgets are not the historical paper protocol.

Use all 310 question IDs for a full-set score and record missing/invalid answers separately. Keep final-answer validity distinct from correctness; reasoning text is not a substitute for an API final answer. Record the input hash, prediction provenance, model configuration, and Judge policy with every score.

Historical Core270 matched-observation runs remain tied to their original input hash and frozen protocol. This Core310 file does not replace their historical input, and the corresponding code gates remain unchanged. Earlier active question files remain traceable in Git history, including commit `8595c2a`.
