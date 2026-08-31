#!/usr/bin/env python3
"""Revise the five remaining queries flagged after the V4 review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from export_query_review_sample import iter_jsonl
from export_query_review_sample_zh import CAPABILITY_ZH, DOMAIN_ZH, QUERY_ZH
from export_query_rewrite_pilot_30_v4_flagged_zh import V4


V5 = {
    "vmmv2_artistic_performance_identity_06": (
        "两名男子并排而坐时，左边那位此前坐在什么样的椅子上？",
        "把问题方向反过来：用简单、明确的“左边那位”建立当前指代，再询问他之前的状态，不再要求用户完成一长串同人定位。",
        "答案改为红色软垫、金色雕花的高背椅；现有两段 Evidence 可复用。",
    ),
    "vmmv2_artistic_performance_state_07": (
        "排名公布后，原本坐在两位女嘉宾中间的男子去了哪里？",
        "用节目内关系指代人物，删除酒红色夹克这一视觉指纹，并把位置变化改成自然的后续去向问题。",
        "现有答案“站到沙发后面”仍可直接回答，Evidence 不变。",
    ),
    "vmmv2_life_record_boundary_06": (
        "视频中打开冰箱的片段大约在什么时间？",
        "删除食物容器、冰箱前方和画面布局，只保留用户可能用于视频导航的事件。",
        "现有时间戳答案与 Evidence 不变。",
    ),
    "vmmv2_sports_competition_count_04": (
        "视频中，瑞典运动员坐在撑杆跳落地区边缘的画面分别来自哪两站世锦赛？",
        "不再预先给出 Belgrade 22 和 Oregon22 后让模型机械计数，而是询问这些画面的赛事来源。",
        "答案由整数 2 改为 Belgrade 22 和 Oregon22；现有 Evidence 可复用。",
    ),
    "vmmv2_sports_competition_state_08": (
        "“RONALDO”标题之后，视频用哪个关键词引出接下来的片段？",
        "把“下一张红黑画面新增什么词”改成视频编辑语义，避免像逐帧找差异。",
        "现有答案 SKILL 与 Evidence 不变。",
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
    if set(V5) - set(rows):
        raise ValueError(f"Missing IDs: {sorted(set(V5) - set(rows))}")
    lines = [
        "# V2-Core-270 Query 试改 V5：剩余 5 题",
        "",
        "- 仅处理 V4 后仍被标记有问题的 5 道题。",
        "- 未列出的题沿用已经认可的 V4 结论，包括无法仅靠改写修复的题。",
        "- 本文档没有修改冻结 bundle。",
        "",
    ]
    for index, item_id in enumerate(V5, 1):
        row = rows[item_id]
        proposal, reason, impact = V5[item_id]
        lines.extend(
            [
                f"## {index}. {item_id}",
                "",
                f"- 内容域：`{DOMAIN_ZH[row['content_domain']]}`",
                f"- 能力：`{CAPABILITY_ZH[row['primary_capability']]}`",
                "",
                "**原始 Query（忠实中文翻译）**",
                "",
                QUERY_ZH[item_id],
                "",
                "**V4 Query**",
                "",
                V4[item_id][1],
                "",
                "**V5 Query**",
                "",
                proposal,
                "",
                f"**修改理由：** {reason}",
                "",
                f"**答案与 Evidence：** {impact}",
                "",
            ]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"items": len(V5), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
