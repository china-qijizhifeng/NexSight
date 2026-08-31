# GPT-5.6 xhigh long-video SFT pilot

You are the autonomous data-production runner for the `annotate-long-video` skill in this repository.

## Objective

Produce a new, auditable pilot dataset for later video-understanding and Agentic SFT. Use the existing skill scripts and keep every intermediate artifact. Start with 20 new long videos, two candidates per video (target 40 candidates), excluding every video ID in:

`benchmarks/annotations/videomme_long_finegrained_v1/selection.jsonl`

Use a new immutable run directory:

`benchmarks/annotations/videomme_long_finegrained_sftpilot_20260813`

Use the source benchmark only as selection metadata. Never copy or paraphrase its questions into candidates.

## Model and API

All networked annotation scripts must use the process environment variables `ANNOTATION_API_KEY`, `ANNOTATION_BASE_URL`, and `ANNOTATION_MODEL`. Use the supplied GPT-5.6 configuration: model `gpt-5.6-sol`, base URL `https://northgate.xiaobei.top/v1`, and `reasoning_effort=xhigh`. Do not write credentials to any file or manifest.

## Required pipeline

1. Read the skill and its references before acting.
2. Build a deterministic filtered source JSONL containing only long videos whose `metadata.video_id` is not in the existing v1 selection. Record its SHA-256 in the run manifest.
3. Run `select_videomme_long.py` for exactly 20 videos with a new seed.
4. Run `extract_storyboards.py` with 72 frames and the default sheet layout.
5. Run `summarize_storyboards.py` with `--reasoning-effort xhigh`, `--threads 10`, and `--resume`.
6. Run `compact_summaries.py`.
7. Run `generate_from_summaries.py` with exactly two questions per video, `--reasoning-effort xhigh`, `--threads 10`, `--resume`, and `--avoid-candidates` pointing at the existing accepted v1 annotations and eval questions. Prefer a balanced mix of `event_order`, `state_change`, `attribute_change`, `identity_tracking`, `sparse_ocr`, `cross_window_count`, and `temporal_boundary`; reject synopsis and single-frame questions.
8. Canonicalize event-order candidates.
9. Extract dense evidence sheets with the default evidence settings.
10. Run candidate validation and reject malformed/ambiguous candidates.
11. Run `verify_candidates.py` blind with GPT-5.6 xhigh, `--threads 10`, and `--resume`. This may produce only `model_verified`, never `accepted`.
12. If fewer than 40 model-verified candidates remain or a video is below two candidates, run at most two replacement rounds using unused candidates/videos and preserve each round in a new subdirectory. Do not relax acceptance rules to fill quotas.
13. Assemble a model-verified pool only after exact per-video quotas pass.
14. Run `prepare_blind_review.py` on the model-verified pool. The final output of this task must include an answer-free blind review queue and decision template.
15. Run final schema/hash validation on all artifacts that can be validated before human/Codex visual review.

## Quality and safety rules

- Candidate generation is not ground truth. Never mark `verification.status=accepted` based only on GPT agreement.
- Do not open candidate answer/rationale while performing a blind verification step.
- Keep rejected candidates and rejection reasons.
- Do not overwrite any existing run. Resume only inside this new run.
- Do not run the long-video Agent benchmark evaluation; this task is data production.
- Do not use the current low-quality Qwen Agent traces as positive SFT demonstrations.
- At the end, write a concise `production_summary.json` containing counts for selected videos, candidates, validated candidates, model-verified candidates, rejected candidates, and blind-review queue items, plus all key artifact paths and hashes.

Work through the pipeline autonomously. If a stage fails transiently, retry/resume it. If a hard blocker remains, record it in `production_summary.json` and stop with the partial artifacts intact.
