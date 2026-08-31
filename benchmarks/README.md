# Benchmarks

`manifests/` contains small, versionable JSONL inputs used to select and
configure evaluation cases. `annotations/` contains the reviewed canonical
Video-MME long-video answer/evidence bundles (`final108` and `final270`).

Manifest video fields are portable basenames and are resolved through the
harness `--videos_root` argument. Paths retained only for annotation provenance
use the non-runnable `legacy://` scheme; they document where a source artifact
originally came from without embedding a developer machine path.

Raw videos, generated storyboards, model outputs, review logs, and intermediate
candidate pools are datasets or runtime artifacts rather than source code. They
should be stored externally and referenced by path or manifest.

