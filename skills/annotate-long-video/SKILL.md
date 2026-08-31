---
name: annotate-long-video
description: Create traceable, reproducible, evidence-grounded fine-grained QA annotations for long videos. Use when selecting long-video annotation samples, generating temporal storyboards, drafting counting/tracking/temporal/OCR/state-change questions, verifying answers against timestamped evidence, or building an auditable JSONL benchmark from Video-MME or a similarly structured source.
---

# Annotate Long Video

Build benchmark questions whose answers can be reconstructed from timestamped
visual evidence. Treat model generations as candidates, never as ground truth.
For a team-facing Chinese overview of the full strategy, read
[references/annotation-strategy.zh-CN.md](references/annotation-strategy.zh-CN.md).

## Required workflow

1. Read [references/annotation-standard.md](references/annotation-standard.md)
   and [references/query-naturalization-standard.zh-CN.md](references/query-naturalization-standard.zh-CN.md).
2. Freeze the source selection with `scripts/select_videomme_long.py`.
3. Generate timestamped overview sheets with `scripts/extract_storyboards.py`.
4. Cache one visual observation per sheet with
   `scripts/summarize_storyboards.py`; retain raw responses and failures.
5. Deterministically reduce observation size with `scripts/compact_summaries.py`.
6. Draft candidates from the cached observations with
   `scripts/generate_from_summaries.py`.
7. Canonicalize `event_order` labels with
   `scripts/canonicalize_event_order.py`, then extract dense evidence sheets with
   `scripts/extract_candidate_evidence.py`.
8. Blindly reconstruct answers with `scripts/verify_candidates.py`. This may set
   `model_verified`, never `accepted`.
9. Create an answer-free queue with `scripts/prepare_blind_review.py`. Inspect
   only that queue and its evidence before recording a decision with
   `scripts/record_blind_review.py`; apply it with `scripts/apply_blind_reviews.py`.
10. Combine accepted runs in priority order with
    `scripts/assemble_accepted_annotations.py`; require an exact per-video quota.
11. Run `scripts/validate_annotations.py --stage accepted`.
12. Build the portable bundle with `scripts/build_dataset.py`.

Never mark an item accepted only because two calls to the same model agree.
Agreement is supporting evidence, not independent verification.
Never open a candidate answer before its Codex or human blind visual decision.
If a blind reconstruction differs from the hidden answer, reject and replace
the item; do not revise the reconstruction after learning of the mismatch.

## Reproducible run

Run from the repository root. Use a new immutable run directory. Set API
credentials in process environment only; never write them to the run directory.

```bash
SKILL=skills/annotate-long-video
RUN=benchmarks/annotations/videomme_long_finegrained_v1
SOURCE=benchmarks/manifests/videomme_video_agent.jsonl

python "$SKILL/scripts/select_videomme_long.py" \
  --input "$SOURCE" --output-dir "$RUN" --count 30 --seed nexvideoagent-v1

python "$SKILL/scripts/extract_storyboards.py" \
  --selection "$RUN/selection.jsonl" \
  --output-dir "$RUN/storyboards" --frames 72

python "$SKILL/scripts/summarize_storyboards.py" \
  --selection "$RUN/selection.jsonl" \
  --storyboard-root "$RUN/storyboards" \
  --output-dir "$RUN/model_runs/sheet_summaries" \
  --run-id sheet-observations-v1 --reasoning-effort xhigh --resume

python "$SKILL/scripts/compact_summaries.py" \
  --input "$RUN/model_runs/sheet_summaries/summaries.jsonl" \
  --output "$RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
  --manifest "$RUN/model_runs/sheet_summaries/compaction_run.json"

python "$SKILL/scripts/generate_from_summaries.py" \
  --selection "$RUN/selection.jsonl" \
  --summaries "$RUN/model_runs/sheet_summaries/summaries_compact.jsonl" \
  --output-dir "$RUN/model_runs/candidates" --run-id candidates-v1 \
  --questions-per-video 2 --reasoning-effort xhigh --resume

python "$SKILL/scripts/canonicalize_event_order.py" \
  --input "$RUN/model_runs/candidates/candidates.jsonl" \
  --output "$RUN/model_runs/candidates/candidates_canonical.jsonl" \
  --manifest "$RUN/model_runs/candidates/canonicalization_run.json"

python "$SKILL/scripts/extract_candidate_evidence.py" \
  --selection "$RUN/selection.jsonl" \
  --candidates "$RUN/model_runs/candidates/candidates_canonical.jsonl" \
  --output-dir "$RUN/evidence"
```

The command above preserves the v1 uniform-midpoint sampling behavior. For v2,
decouple construction frames from Direct evaluation with reproducible
stratified jitter:

```bash
python "$SKILL/scripts/extract_storyboards.py" \
  --selection "$RUN/selection.jsonl" \
  --output-dir "$RUN/storyboards" --frames 72 \
  --sampling-method stratified_jittered \
  --sampling-seed videomme-v2-construction
```

Never reuse the construction seed namespace for Direct evaluation. Record the
sampling method, algorithm version, seed, margin, and requested timestamps in
the storyboard manifests.

For a domain-by-capability balanced run, audit accepted annotations against the
frozen quota file before building the bundle:

```bash
python "$SKILL/scripts/audit_quota_matrix.py" \
  --selection "$RUN/selection.jsonl" \
  --annotations "$RUN/accepted_final/accepted_annotations.jsonl" \
  --quota "$RUN/quota_matrix.json" \
  --report "$RUN/accepted_final/quota_audit.json"
```

The audit must fail when any cell is short or overfilled, a video exceeds its
item limit, a video repeats a capability, or configured evidence-independence
and answer-format constraints are violated.

All networked scripts read `ANNOTATION_API_KEY`, `ANNOTATION_BASE_URL`, and
`ANNOTATION_MODEL`. Their manifests record model and reasoning effort, not the
key or authorization header.

## Annotation decisions

- Prefer questions requiring unlocalized search, cross-window aggregation,
  identity continuity, event boundaries, state comparison, or sparse text.
- Require at least two evidence intervals for cross-window tasks.
- For timestamp boundaries, require positive evidence and an adjacent negative
  boundary interval.
- For counting, list one evidence interval per counted event and state the
  de-duplication rule.
- Reject questions answerable from the title, subtitle alone, one generic
  overview frame, outside knowledge, or subjective interpretation.
- Keep original Video-MME questions only as selection metadata. Do not copy or
  paraphrase them into the new benchmark.

## Acceptance rule

Accept only when:

- the source and artifact hashes match;
- the answer can be blindly reconstructed from the evidence;
- task-specific evidence roles pass the validator;
- adjacent or intervening negative checks reveal no contradiction;
- the long-video requirement remains valid after dense inspection; and
- a human or explicit Codex visual review records `blind_review=true` and
  `verdict=supported`.

Reject ambiguity instead of widening tolerance after seeing a draft answer.

## Reproducibility contract

Keep selection manifests, storyboard indices, raw model outputs, compacted
observations, candidate traces, evidence images, rejection reasons, reviews,
validation reports, and build manifests together. Do not edit a completed run in
place; make a new run ID and preserve the old hashes.

When a source video's redistribution status is unclear, publish source IDs and
annotations only, subject to upstream Video-MME terms.
