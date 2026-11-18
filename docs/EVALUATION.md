# Evaluation guide

Commands below are explicit smoke-test examples, not historical paper configurations. Freeze the manifest, source revision, YAML and prompts, endpoint/model identity, decoding settings, tool permissions, budgets, and scoring policy for each experiment. Keep inference and final scoring as separate recorded stages.

## Data and model preparation

Install the compatible NexAU dependency and NexSight as described in the [README](../README.md). Prepare a vision-capable endpoint and inject credentials through environment variables. All paths below are examples within your checkout.

The active NexSight input is [Core310](../benchmarks/annotations/core310/README.md), at `benchmarks/annotations/core310/eval.jsonl`: 310 questions across 108 videos. Use all 310 IDs and the published input hash for a full-set run. Videos and evidence images are supplied separately. This input replaces the older active question files; their versions remain in Git history.

Evaluators consume JSONL with one object per question. A minimal multiple-choice record is:

```json
{"question_id":"example-001","video":"example.mp4","type":"multiple_choice","question":"Which option is correct? A. First B. Second C. Third D. Fourth","answer":"B","answer_spec":{"kind":"choice","value":"B","labels":["A","B","C","D"]}}
```

Use unique question IDs and preserve the question, reference answer, and `answer_spec` for each version. `video` can identify a local video under the supplied video root. The Direct resolver also supports extensionless IDs and common video containers. Check local availability before starting a batch. Core310 preserves three list-valued ordered references alongside their `answer_spec`. The tool evaluator converts `answer` to text for legacy text handling without rewriting the annotations. Structured grading continues to use `answer_spec`; list serialization is not a new semantic rubric.

### External benchmarks

Obtain metadata and videos from their official sources under their applicable terms:

- [Video-MME](https://github.com/MME-Benchmarks/Video-MME)
- [LVBench](https://github.com/zai-org/LVBench), including its [metadata distribution](https://huggingface.co/datasets/THUDM/LVBench)

For these external benchmarks, the release includes builders, not their newly generated manifests or videos:

```bash
python scripts/build_lvbench_manifest.py \
  --source data/lvbench/video_info.meta.jsonl \
  --output data/lvbench.jsonl

python scripts/build_videomme_long_manifest.py \
  --source data/videomme_adapted_full.jsonl \
  --output data/videomme_long.jsonl
```

The LVBench builder consumes the official full `video_info.meta.jsonl`, checks its expected full-set invariants, and optionally accepts `--video-ids-file`, `--expected-videos`, and `--expected-questions` for an explicit subset. It does not select a historical paper subset automatically. Record unavailable videos and the selection rule with the selected IDs.

The Video-MME builder expects an **already adapted** full JSONL manifest with `question_id`, `video`, `question`, `answer`, and `metadata.duration`. It selects `duration == "long"` and checks 900 questions across 300 videos. It is not a downloader or a raw official-format converter; the input adapter and its provenance remain your responsibility.

## Direct64

The Direct executable defaults to 32 frames and storyboard delivery. Specify both the frame count and delivery mode when running a 64-frame condition:

```bash
nexsight-direct-eval \
  --data benchmarks/annotations/core310/eval.jsonl --videos-root data/videos \
  --out-dir results/direct64-smoke \
  --num-frames 64 --input-mode frames \
  --reasoning-effort high --max-completion-tokens 8192 \
  --timeout 600 --retries 0 --threads 1 --limit 1
```

`LLM_MODEL`, `LLM_BASE_URL`, and `LLM_API_KEY` provide connection settings. `--input-mode storyboard` instead composes sheets; this changes the visual input. Other relevant controls include `--nested-base-frames`, `--frame-max-width`, `--frame-max-height`, `--frame-jpeg-quality`, `--image-detail`, and `--temperature`. Record them rather than inferring a protocol from “Direct64.”

Outputs include `preds.jsonl`, `raw.jsonl`, `requests.jsonl`, `http_attempts.jsonl`, `run_config.json`, `run_invocations.jsonl`, and visual-input artifacts. Inspect a completed smoke test and its raw final response before increasing `--threads` and removing `--limit`.

## Tool-based inference

Copy an appropriate agent YAML within `configs/agents/` so its relative prompt and subagent paths remain valid. Configure its main and subagent models, tools, MCP endpoints, and tracing integrations. The default agent includes filesystem, shell, web, and subagent capabilities as well as video tools; it is not a video-only sandbox. Tool permissions are part of the experimental condition.

```bash
nexsight-agent --config configs/agents/my_agent.yaml \
  --video data/videos/example.mp4 --question "Describe the event."
```

For a controlled single-question batch:

```bash
mkdir -p results/tool-smoke
nexsight-eval \
  --data benchmarks/annotations/core310/eval.jsonl --videos_root data/videos \
  --config configs/agents/my_agent.yaml \
  --out "$PWD/results/tool-smoke/preds.jsonl" \
  --raw_out "$PWD/results/tool-smoke/raw.jsonl" \
  --trace_out "$PWD/results/tool-smoke/traces.jsonl" \
  --summary_out "$PWD/results/tool-smoke/summary.json" \
  --partial_trace_dir "$PWD/results/tool-smoke/partial_traces" \
  --harness_control --harness_budget_profile off \
  --harness_max_model_calls 10 --harness_max_tool_calls 24 \
  --harness_max_watch_clip_calls 12 --harness_max_subagent_calls 1 \
  --harness_max_run_seconds 1200 --harness_final_answer_reserve_sec 90 \
  --harness_max_timeline_sample_frames 60 --harness_tool_retries 0 \
  --llm_timeout_sec 600 --temperature 0 \
  --threads 1 --limit 1 --no_judge
```

These explicit values define this example only. Harness controls require `--harness_control`; `--harness_budget_profile off` disables profile-derived budgets, not the explicit controls. YAML iteration/context/output limits and subagent settings remain relevant. An API request timeout is not a guaranteed generation allowance: the remaining harness budget can shorten a request. Record actual timeouts and termination reasons from traces.

`--no_judge` disables the optional LLM Judge; it does not remove deterministic scoring. Rows with an `answer_spec` use the bundled deterministic grader. Without `answer_spec`, the legacy path can use its optional LLM Judge, whose default is `gpt-4o-mini`. Neither path is the final paper SDK semantic Judge.

Relative tool-evaluator output paths are resolved under `NEXSIGHT_RUNTIME_ROOT`; the example uses absolute paths derived from the checkout to avoid ambiguity. The evaluator also removes proxy environment variables at startup; deployments that require a proxy must account for this behavior explicitly.

### Vision experts

The MCP server entry point is `services/vision_mcp/vision_mcp_server.py` (`--host`, `--port`). Its [requirements](../services/vision_mcp/requirements.txt) include environment-specific vision dependencies; some experts additionally need external checkpoints or source trees. Prepare and verify that service separately, then configure `VISION_MCP_URL` or the corresponding YAML field. Installing the `vision` extra alone does not establish that every expert is operational.

## Oracle evidence diagnostic

This evaluator combines global frames with frames selected from a record's `evidence`. Evidence can supply `sampled_frames` timestamps (`actual_sec` or `requested_sec`) or a `start_sec` / `end_sec` interval. Records without usable evidence times cannot run this diagnostic.

```bash
nexsight-oracle-eval \
  --data benchmarks/annotations/core310/eval.jsonl --videos-root data/videos \
  --out-dir results/oracle-smoke \
  --evidence-mode oracle --delivery images \
  --global-frames 64 --evidence-frames 32 \
  --sample-size 1 --sample-seed oracle-example-v1 \
  --reasoning-effort high --max-completion-tokens 8192 \
  --timeout 600 --retries 0 --threads 1
```

`--sample-size 0` evaluates every eligible record; `--exclude-ocr` changes the eligible cohort. `--evidence-mode random` creates a deterministic shifted-time evidence control with matched frame count. `--delivery tool` replays evidence in a tool-conversation format; it does not run autonomous evidence search. The generic evaluator extracts frames from videos and is not automatically equivalent to a historical diagnostic using original annotation JPEGs. Record the selected question IDs, evidence source, sampling, and delivery settings.

## Matched-observation protocol

The controlled adapter and analyzer are available through:

```bash
python -m nexsight.harness.eval_matched_observation --help
python -m nexsight.harness.analyze_matched_observation --help
```

This implementation is deliberately pinned to a historical Core270 input hash and 270 unique questions. It is not a generic Core310 or external-benchmark runner. Its JSON protocol configuration, metric specification, checkpoint identity, cohort, and approval artifacts must be supplied and pass the code's frozen-hash gates. This release does not bundle those complete historical run artifacts. Do not remove the gates and describe a changed experiment as a reproduction.

The fixed observation schedule is 32 overview frames plus six 16-frame windows: 128 observation slots and seven logical model calls. The adapter exposes `watch_window`, with fixed/random/agent-selected scheduling, rather than the full OCR/expert/subagent toolset. Physical transport attempts and actual observations must still be audited. Live modes require explicit approved manifests; `audit` and `mock-smoke` modes are not model evaluation results.

`analyze_matched_observation` requires `--data`, `--predictions`, `--metric-spec`, and `--out`. It validates the pinned input and completed non-mock run manifest, then emits scores, capability breakdowns, bootstrap outputs, and provenance under its declared deterministic scoring policy. This is separate from any later paper-specific semantic regrading.

## Final-answer validity and recovery

Audit validity before grading correctness. In the current Direct parser, an empty API `message.content` can fall back to `reasoning_content`; Oracle uses the same helper. Consequently, a nonempty `pred_answer`, a `status: ok` row, or `raw.jsonl`'s selected `content` is **not proof of a final answer**.

For strict final-answer evaluation, join each selected Direct/Oracle prediction to its original `http_attempts.jsonl` response using its question and request audit IDs. Inspect `response_body.choices[0].message.content` and `finish_reason`; reasoning-only text is not final content. Specify the policy for truncated but nonempty content in advance, preserve the raw response, and never select a retry based on whether it matches the reference answer. For tool runs, inspect the final assistant text and raw trajectory, including inference errors and tool evidence.

`python -m nexsight.validation.validate_direct_audit --result-dir results/direct64-smoke` checks structural audit links; `--verify-images` adds visual-input checks. This validator does not replace the final-content audit described above.

Resume policies are not interchangeable: Direct/Oracle `--resume` skips rows marked `ok`, including rows that may fail a stricter final-content policy; the tool evaluator skips IDs already present in its output. `--only-errors-from` on Direct selects stored error statuses, not all reasoning-only cases. Construct an audited missing/invalid-ID subset and a separate recovery output when needed. Preserve valid previous answers and record any changed decoding, tool, or timeout configuration. Process exit code zero does not guarantee complete coverage.

## Scoring

For multiple-choice benchmarks, score an audited prediction file against the full selected manifest:

```bash
nexsight-videomme-score --data data/videomme_long.jsonl \
  --predictions results/direct64/audited_preds.jsonl \
  --summary-out results/direct64/videomme_score.json

nexsight-lvbench-score --data data/lvbench.jsonl \
  --predictions results/direct64/audited_preds.jsonl \
  --summary-out results/direct64/lvbench_score.json \
  --leaderboard-out results/direct64/lvbench_leaderboard.json
```

These are deterministic choice-label scorers. They use the manifest denominator, count missing answers as incorrect, and select the latest prediction per ID. They cannot independently determine whether an answer was extracted from final content or reasoning; supply the audited file and preserve its provenance.

The generic saved-answer Judge is available at:

```bash
python -m nexsight.harness.judge_saved_predictions --help
```

It requires `--input`, `--output`, `--summary`, `--base-url`, `--api-key`, and `--model`, with optional `--threads` and `--timeout`. Its current CLI requires the key argument; for shared machines, invoke its Python entry point from a wrapper that reads a secret in-process rather than exposing the key in a shell command. It judges only the supplied rows, so its summary denominator is not automatically the full benchmark. Check `judge_errors`; a failed Judge request is not a verified semantic judgment.

This helper's prompt, response schema, and decoding settings differ from the final paper's `gpt-6-luna/high` SDK semantic Judge. Choosing that model name here does not reproduce that pipeline. Reproducing a paper table also requires the corresponding frozen rubric, question versions, exclusions, failure policy, compatible cached judgments, and complete denominator. Do not present built-in inference `correct` fields or this generic helper as that final result.

For every published comparison, retain input/prediction/configuration hashes, complete ID coverage, strict-final validity, failure categories, Judge completion and errors, and recovery provenance. Report configuration changes rather than silently merging different protocols into a same-protocol claim.
