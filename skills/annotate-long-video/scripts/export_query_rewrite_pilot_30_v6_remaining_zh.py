#!/usr/bin/env python3
"""Resolve the final three user-flagged queries from the 30-item pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_query_review_sample import iter_jsonl
from export_query_review_sample_zh import CAPABILITY_ZH, DOMAIN_ZH, QUERY_ZH
from export_query_rewrite_pilot_30_v5_remaining_zh import V5


V6 = {
    "vmmv2_artistic_performance_identity_06": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "现有 Evidence 只有陌生男子在两种座椅画面中的外观对应，没有姓名、角色、行为目标或叙事关系；无论正问“坐哪边”还是反问“坐什么椅子”，需求都仍然是人为构造的。",
    ),
    "vmmv2_artistic_performance_state_07": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "现有答案只是陌生男子从沙发中间移动到沙发后面。这种舞台站位变化没有可解释的节目、规则或剧情意义，继续调整人物指代不能解决问题。",
    ),
    "vmmv2_sports_competition_state_08": (
        "FIXED",
        "视频用哪个词来概括接下来展示的 Ronaldo 表现？",
        "不再询问标题后的画面或关键词位置，而是询问视频对后续内容的编辑性概括；现有答案 SKILL 与 Evidence 保持不变。",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = {
        row["annotation_id"]: row
        for row in iter_jsonl(args.bundle_dir.resolve() / "accepted_annotations.jsonl")
    }
    lines = [
        "# V2-Core-270 Query 试改 V6：最后 3 题",
        "",
        "- 仅处理 V5 后仍被标记的 3 道题。",
        "- `UNRESOLVED` 表示现有题意本身不自然，不能通过润色 Query 修复。",
        "- 本文档没有修改冻结 bundle。",
        "",
    ]
    for index, item_id in enumerate(V6, 1):
        row = rows[item_id]
        status, proposal, reason = V6[item_id]
        lines.extend(
            [
                f"## {index}. {item_id} · {status}",
                "",
                f"- 内容域：`{DOMAIN_ZH[row['content_domain']]}`",
                f"- 能力：`{CAPABILITY_ZH[row['primary_capability']]}`",
                "",
                "**原始 Query（忠实中文翻译）**",
                "",
                QUERY_ZH[item_id],
                "",
                "**V5 Query**",
                "",
                V5[item_id][0],
                "",
                "**V6 结论**",
                "",
                proposal,
                "",
                f"**判断：** {reason}",
                "",
            ]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"items": len(V6), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
