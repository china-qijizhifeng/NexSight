import hashlib
import json
from pathlib import Path

from nexsight.data.build_video_qa_sft import answer_to_text, main


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_answer_to_text() -> None:
    assert answer_to_text({"kind": "ordered_list", "value": ["B", "A"]}) == "B,A"
    assert answer_to_text(
        {
            "kind": "ordered_list",
            "value": ["Cheetos", "PEPPONI-", ["COMMENT", "WHAT NEXT?"]],
        }
    ) == "Cheetos,PEPPONI-,COMMENT\nWHAT NEXT?"
    assert answer_to_text({"kind": "boolean", "value": True}) == "yes"
    assert answer_to_text({"kind": "timestamp", "value": 12.5}) == "12.5s"


def test_build_native_video_sft(tmp_path: Path, monkeypatch) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    video_hash = hashlib.sha256(b"video").hexdigest()
    selection = tmp_path / "selection.jsonl"
    annotations = tmp_path / "accepted.jsonl"
    output = tmp_path / "qa.jsonl"
    write_jsonl(
        selection,
        [{"video_id": "1", "video_path": str(video), "video_sha256": video_hash}],
    )
    write_jsonl(
        annotations,
        [
            {
                "annotation_id": "item-1",
                "video_id": "1",
                "video_sha256": video_hash,
                "task_type": "event_order",
                "question": "What happened first?",
                "answer": {"kind": "ordered_list", "value": ["B", "A"]},
                "verification": {"status": "accepted"},
            }
        ],
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_video_qa_sft.py",
            "--selection",
            str(selection),
            "--annotations",
            str(annotations),
            "--output",
            str(output),
            "--expected-videos",
            "1",
            "--items-per-video",
            "1",
        ],
    )
    assert main() == 0
    record = json.loads(output.read_text())
    assert record["messages"][0]["content"][0] == {
        "type": "video",
        "video": str(video.resolve()),
    }
    assert record["messages"][-1]["content"] == "<answer>B,A</answer>"
    assert output.with_name(output.name + ".manifest.json").is_file()
