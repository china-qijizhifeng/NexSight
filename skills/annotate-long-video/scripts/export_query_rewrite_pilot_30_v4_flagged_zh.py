#!/usr/bin/env python3
"""Revise the 18 user-flagged queries from the fixed 30-item pilot."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from export_query_review_sample import iter_jsonl
from export_query_review_sample_zh import CAPABILITY_ZH, DOMAIN_ZH, QUERY_ZH
from export_query_rewrite_pilot_30_v3_zh import V3


V4 = {
    "vmmv2_artistic_performance_identity_06": (
        "FIXED",
        "坐过红色王座的男子，后来与另一名男子同坐时位于哪一边？",
        "用“红色王座”建立一次人物指代，不再使用“镜头中”“此前/后来同一个人”等标注式语言。",
    ),
    "vmmv2_artistic_performance_state_07": (
        "FIXED",
        "排名公布后，酒红色夹克男嘉宾站到了哪里？",
        "直接询问节目环节后的结果，不要求用户显式比较两个镜头。",
    ),
    "vmmv2_artistic_performance_boundary_02": (
        "FIXED",
        "扑克牌魔术中，展开的梅花牌变成五张牌背的时刻大约是多少？",
        "把纸牌构图描述压缩为一次完整的魔术变化。",
    ),
    "vmmv2_film_television_order_09": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "铂金发演讲者与巨大灰色面孔之间没有可见的剧情或语义关系；二者先后比较仍是随机画面排序。",
    ),
    "vmmv2_film_television_identity_09": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "Evidence 只能用举手、发色、桌边位置和服装识别背景人物，没有姓名或角色可以形成自然指代。",
    ),
    "vmmv2_film_television_boundary_06": (
        "FIXED",
        "“加沙医院沦为废墟”这则报道大约从什么时间开始？",
        "用户通常会查找某则报道的起点，不需要复述上一则新闻的完整标题。",
    ),
    "vmmv2_knowledge_identity_06": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "Evidence 没有显示 Paula Scher 的姓名或职业，三个相似采访镜头之间也没有值得询问的身份关系。",
    ),
    "vmmv2_knowledge_state_09": (
        "FIXED",
        "从 1613 年到 1905 年，地图显示俄国领土总体发生了什么变化？",
        "改成自然的历史变化问题，删除颜色和标签等视觉标注语言。",
    ),
    "vmmv2_knowledge_boundary_01": (
        "FIXED",
        "视频大约从什么时间开始比较水星计划和双子星计划？",
        "使用项目名称表达内容段落，不再描述并排画面布局。",
    ),
    "vmmv2_life_record_order_02": (
        "FIXED",
        "鸡群啄食之后，视频接着展示了什么动物？",
        "把三个随机画面排序改成一次自然的内容衔接询问。",
    ),
    "vmmv2_life_record_identity_05": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "人物没有姓名或角色，只能依靠发色、胡须、位置识别；当前答案中的自拍相机也未被 Evidence 描述支持。",
    ),
    "vmmv2_life_record_boundary_06": (
        "FIXED",
        "打开冰箱并摆出食物容器的画面，大约出现在视频什么位置？",
        "保留可用于视频导航的事件描述，删除容器形状和画面构图细节。",
    ),
    "vmmv2_sports_competition_count_04": (
        "FIXED",
        "在 Belgrade 22 和 Oregon22 两站比赛的落地区，这名瑞典运动员做了什么相同的动作？",
        "从机械统计两段是否命中，改为比较两站比赛中的共同表现。",
    ),
    "vmmv2_life_record_state_08": (
        "FIXED",
        "红衣领操者后来改做了什么地面动作？",
        "用视频中的功能角色替代发型、身材和服装组合，并直接询问后续动作。",
    ),
    "vmmv2_sports_competition_order_01": (
        "UNRESOLVED",
        "当前题无法仅靠 Query 改写修复。",
        "7 号球员跑动、球门前人群和橙色标杆训练缺少共同事件链，任意两项先后比较仍然没有真实需求。",
    ),
    "vmmv2_sports_competition_state_08": (
        "FIXED",
        "“RONALDO”标题之后介绍的第一项能力是什么？",
        "把画面文字变化改写为视频内容层面的能力介绍。",
    ),
    "vmmv2_sports_competition_fact_05": (
        "FIXED",
        "视频中那位爱沙尼亚运动员姓什么？",
        "使用视频内建立的国家身份，不再描述条纹服装、举手动作和号码布位置。",
    ),
    "vmmv2_sports_competition_boundary_03": (
        "FIXED",
        "短道速滑比赛画面大约从视频的什么时间开始？",
        "从标题卡到实拍画面的视觉切换，改为自然的视频段落起点查询。",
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
    if set(V4) - set(rows):
        raise ValueError(f"Missing IDs: {sorted(set(V4) - set(rows))}")
    counts = Counter(value[0] for value in V4.values())
    lines = [
        "# V2-Core-270 Query 试改 V4：用户标记的 18 题",
        "",
        "- 仅复核用户指出的 18 道题，不引入其他候选题。",
        "- `FIXED`：可在当前视频和 Evidence 上继续改。",
        "- `UNRESOLVED`：现有题意缺少自然语义关系，继续润色会掩盖问题。",
        f"- 结果：FIXED {counts['FIXED']}，UNRESOLVED {counts['UNRESOLVED']}。",
        "- 本文档没有修改冻结 bundle。",
        "",
    ]
    for index, item_id in enumerate(V4, 1):
        row = rows[item_id]
        status, proposal, reason = V4[item_id]
        previous = V3[item_id][1]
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
                "**V3 Query**",
                "",
                previous,
                "",
                "**V4 建议**",
                "",
                proposal,
                "",
                f"**判断：** {reason}",
                "",
            ]
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"items": len(V4), "status": dict(counts), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
