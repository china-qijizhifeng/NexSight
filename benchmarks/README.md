# Benchmark data

The active NexSight question set is [Core310](annotations/core310/README.md), with 310 questions across 108 source videos. Its evaluator input is [annotations/core310/eval.jsonl](annotations/core310/eval.jsonl); [qa.jsonl](annotations/core310/qa.jsonl) is a lightweight question/reference index, and [manifest.json](annotations/core310/manifest.json) records release hashes and statistics. The [Core310 profile](../configs/benchmarks/core310.yaml) identifies this active input.

This release includes question text, reference answers, answer specifications, and evidence metadata. Videos, evidence images, model weights, predictions, and experiment results are not included. Evidence paths identify source artifacts; they do not imply that those artifacts are available in this checkout.

## Active version

Core310 excludes question `nxsnew100_20261026_030_720` from the previous Core311 set. Use the complete Core310 question-ID set as the denominator for full-set scores, including missing or invalid predictions under the declared scoring policy. Do not carry over a 311-question denominator or select the cohort from available predictions.

The older active question files have been replaced by Core310. Their previous versions remain traceable through Git history, including commit `8595c2a`. The 108-video count describes source videos, not the number of questions.

The matched-observation evaluator and analyzer retain their historical Core270 input-hash gates. They require the corresponding historical data and frozen run artifacts; the new Core310 input does not satisfy those gates. This data update does not redefine that controlled experiment.

## External benchmarks

Video-MME and LVBench are separate datasets. Their videos and newly generated manifests are not bundled here. See [the evaluation guide](../docs/EVALUATION.md#external-benchmarks) for official sources, the supplied manifest builders, and explicit subset selection.

For inference and scoring, follow [EVALUATION.md](../docs/EVALUATION.md), record the exact input hash and configuration, and audit actual final answers before grading. Built-in deterministic or generic Judge outputs are not automatically the paper's final semantic scores.
