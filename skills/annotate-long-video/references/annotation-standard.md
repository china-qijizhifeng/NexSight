# Fine-Grained Long-Video Annotation Standard

## Contents

1. Scope
2. Task taxonomy
3. Record schema
4. Evidence rules
5. Acceptance gates
6. Review protocol

## 1. Scope

An item is a long-video item only when answering it requires searching an
unknown temporal location or combining evidence across separated windows. Video
duration alone is insufficient.

Target at least two accepted questions per selected video. Questions must be
visual-first. Audio or subtitles may help locate evidence, but an item that
cannot be verified visually must declare the modality and stay outside the
visual-only benchmark slice.

## 2. Task taxonomy

Use one primary `task_type`:

- `cross_window_count`: Count distinct events or identities across windows.
- `temporal_boundary`: Locate first/last occurrence or a transition boundary.
- `identity_tracking`: Match an entity before and after occlusion or a long gap.
- `event_order`: Order three or more separated events.
- `state_change`: Compare an object's or scene's state at separated times.
- `attribute_change`: Identify a fine-grained visual attribute that changes.
- `sparse_ocr`: Read text or digits that appear briefly and matter to the answer.
- `spatial_relation`: Compare spatial relations that require temporal search.

Do not use synopsis, genre, topic, or single-shot object-recognition questions.

## 3. Record schema

Store one JSON object per line. Required fields:

```json
{
  "schema_version": "1.0",
  "annotation_id": "vmmfg_<video_id>_<nn>",
  "video_id": "Video-MME metadata.video_id",
  "video_sha256": "64 lowercase hex characters",
  "task_type": "cross_window_count",
  "question": "Self-contained question",
  "answer": {
    "kind": "integer",
    "value": 3,
    "unit": "events",
    "tolerance": 0
  },
  "evidence": [
    {
      "start_sec": 10.0,
      "end_sec": 14.0,
      "role": "counted_event",
      "description": "Observable fact only",
      "artifact_path": "relative/path/to/evidence.jpg",
      "artifact_sha256": "64 lowercase hex characters"
    }
  ],
  "long_video_requirement": {
    "kind": "cross_window_aggregation",
    "justification": "Why a short isolated clip is insufficient"
  },
  "provenance": {
    "selection_run_sha256": "64 lowercase hex characters",
    "candidate_run_id": "stable run identifier",
    "candidate_model": "provider/model name",
    "prompt_sha256": "64 lowercase hex characters",
    "raw_candidate_path": "relative/path/to/raw output",
    "raw_candidate_sha256": "64 lowercase hex characters"
  },
  "verification": {
    "status": "draft",
    "reviewers": [],
    "notes": ""
  }
}
```

Allowed answer kinds are `integer`, `timestamp`, `duration`, `short_text`,
`ordered_list`, and `boolean`. Set tolerance before evaluation. Use seconds for
all temporal values.

Allowed evidence roles are `supporting`, `counted_event`, `identity_anchor`,
`boundary_before`, `boundary_after`, `state_before`, and `state_after`.

Allowed long-video requirement kinds are `unlocalized_search`,
`cross_window_aggregation`, `long_gap_identity`, `multi_event_order`, and
`distant_state_comparison`.

## 4. Evidence rules

- Every evidence description must be observable without revealing hidden model
  reasoning.
- Keep intervals as narrow as visibility permits. Default maximum is 30 seconds.
- `cross_window_count`: one `counted_event` interval per answer unit. Explain the
  identity or crossing rule in the question or verification notes.
- `temporal_boundary`: include evidence immediately before and after the claimed
  boundary. Timestamp tolerance must not exceed the inspected sampling gap.
- `identity_tracking`: include at least two `identity_anchor` intervals and name
  the stable visual attributes used for matching.
- `event_order`: include evidence for every ordered event.
- `state_change` and `attribute_change`: include `state_before` and
  `state_after` evidence.
- `sparse_ocr`: include the readable frame and, when possible, an adjacent frame
  showing that the text is transient.

## 5. Acceptance gates

Accept only when all are true:

1. The source video hash matches the frozen selection.
2. The question is not copied or paraphrased from its original Video-MME items.
3. The answer can be reconstructed solely from the listed evidence.
4. Evidence timestamps are within video bounds and artifacts match their hashes.
5. The task satisfies a declared long-video requirement.
6. The answer is objective and its unit/tolerance is explicit.
7. A verifier reviewed evidence without seeing the candidate rationale.
8. Verification status is `accepted` and contains no unresolved note.

Reject with a stable reason code: `not_long_required`, `single_frame_trivial`,
`ambiguous_answer`, `insufficient_evidence`, `outside_knowledge`,
`audio_only`, `source_duplicate`, `evidence_mismatch`, or `video_failure`.

## 6. Review protocol

Perform review in this order:

1. Blind answer: answer from evidence artifacts and question only.
2. Reconstruction: check counts, ordering, identity, or boundary calculation.
3. Negative check: inspect adjacent windows for missed or contradictory evidence.
4. Leakage check: compare against original questions and subtitles.
5. Long-video check: explain why a pre-localized short clip changes the task.

Record reviewer type (`human`, `codex_visual`, or `model`), reviewer ID, time,
verdict, reconstructed answer, and artifact hashes. Model-only agreement may set
`model_verified`; only a blind visual review may set `accepted`.
