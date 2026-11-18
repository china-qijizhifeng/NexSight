# NexAU compatibility

This source snapshot uses NexAU 0.3.5 from
`china-qijizhifeng/NexVideoAgent` at commit
`43c4eb6176fb9c5058918b53afbf1770dcda7906`, plus the existing
`nexau-artifact-ref.patch` change to `nexau/core/messages.py`.

The patch preserves an image's `artifact_ref` (path/hash metadata) through
tool-result conversion and message serialization. Without it, the framework
drops the reference and NexSight's trace persistence and history cleanup fail.
It does not change model, decoding, tool permissions, or grading settings.

Apply it to a clean checkout of the specified framework revision before
installing that checkout in editable mode; see the root README. Check the patch
before applying, and do not reapply it to a source tree that already contains
the change. The framework is a separate repository and requires its own access.

`tests/unit/test_artifact_trace_pipeline.py` exercises retention through
tool coercion, removal of transient image bytes, and replayable trace metadata.
Patch and original-source hashes are recorded in
[`docs/SOURCE_PROVENANCE.json`](../docs/SOURCE_PROVENANCE.json).
