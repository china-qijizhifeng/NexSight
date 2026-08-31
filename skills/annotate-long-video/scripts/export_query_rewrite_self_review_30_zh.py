#!/usr/bin/env python3
"""Export a stricter self-review of the first 30-query rewrite pilot."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from export_query_review_sample import CAPABILITIES, DOMAINS, iter_jsonl
from export_query_review_sample_zh import CAPABILITY_ZH, DOMAIN_ZH, QUERY_ZH
from export_query_rewrite_pilot_30_zh import PILOT


OVERRIDES = {
    "vmmv2_artistic_performance_fact_01": (
        "REWRITE",
        "这场舞台表演的节目名称是什么？",
        "第一版仍保留服装和登台时刻，继续带有证据定位痕迹；节目名称本身已是足够明确的自然需求。",
    ),
    "vmmv2_artistic_performance_count_09": (
        "REPLACE",
        "不建议继续改写；应换成具有明确节目语义的互动计数问题。",
        "虽然删除了三个证据窗口，但人物仍只能靠服装识别，统计不同男伴的需求也缺少可解释的节目目的。",
    ),
    "vmmv2_artistic_performance_state_07": (
        "REPLACE",
        "不建议继续改写；应换成对表演、规则或叙事有意义的状态变化。",
        "从坐在沙发上变为站在沙发后只是舞台位置变化，问题虽然可答，但真实用户需求较弱。",
    ),
    "vmmv2_film_television_identity_09": (
        "REPLACE",
        "不建议继续改写；应换成有姓名、角色或剧情关系的人物跟踪问题。",
        "第一版仍以“双手举起的棕发女性”作为临时身份，追踪背景人物服装的一致性不像自然剧情问题。",
    ),
    "vmmv2_knowledge_fact_05": (
        "REWRITE",
        "1784 年的卡片展示了什么事件？",
        "用卡片自身的年份作稳定锚点，比列出前后两张卡片更接近真实检索。",
    ),
    "vmmv2_life_record_count_09": (
        "REPLACE",
        "不建议继续改写；可改造为“她展示了哪些类型的首饰”并重新定义答案。",
        "按身体部位计数仍是从现有 Evidence 反向设计的统计规则，语言缩短没有解决意图问题。",
    ),
    "vmmv2_life_record_identity_05": (
        "REPLACE",
        "不建议继续改写；应换成具有姓名、同行关系或明确事件角色的人物题。",
        "人物仍依赖发色识别，而且当前答案包含“手持自拍相机”，Evidence 描述并未明确支持这一细节。",
    ),
    "vmmv2_sports_competition_fact_05": (
        "REWRITE",
        "那名爱沙尼亚运动员的号码布上印着什么姓氏？",
        "视频已经通过 ESTONIA 建立语义身份，应使用国家身份而不是“蓝白条纹并举手”的视觉指纹。",
    ),
    "vmmv2_sports_competition_count_04": (
        "REWRITE",
        "在 Belgrade 22 和 Oregon22 两段比赛中，有几段出现了身穿黄色比赛服的瑞典运动员坐在撑杆跳落地区边缘？",
        "第一版使用没有前文的“这名运动员”，必须恢复一个最小、可独立理解的人物锚点。",
    ),
    "vmmv2_sports_competition_state_08": (
        "REWRITE",
        "“RONALDO”标题再次出现后，下一张画面上的关键词是什么？",
        "第一版仍强调“新增”，暗示标注者已经比较过画面；直接询问下一张画面的关键词更自然。",
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="v2-query-review-30-v1")
    args = parser.parse_args()

    cells = defaultdict(list)
    for row in iter_jsonl(args.bundle_dir.resolve() / "accepted_annotations.jsonl"):
        cells[(row["content_domain"], row["primary_capability"])].append(row)
    rng = random.Random(args.seed)
    selected = []
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            candidates = sorted(cells[(domain, capability)], key=lambda row: row["annotation_id"])
            selected.append(rng.choice(candidates))

    reviewed = {}
    for row in selected:
        item_id = row["annotation_id"]
        first_decision, first_query, first_reason = PILOT[item_id]
        reviewed[item_id] = OVERRIDES.get(
            item_id,
            (first_decision, first_query, f"严格复核后维持第一版判断：{first_reason}"),
        )
    counts = Counter(value[0] for value in reviewed.values())
    changed = [
        item_id
        for item_id, value in reviewed.items()
        if value[0] != PILOT[item_id][0] or value[1] != PILOT[item_id][1]
    ]

    lines = [
        "# V2-Core-270 Query 试改 30 题严格自审",
        "",
        "- 本轮重新检查真实需求、人物指代、证据倒推、删减歧义以及 KEEP/REWRITE/REPLACE 判断。",
        "- 本文档没有修改冻结 bundle。",
        f"- 严格自审结果：KEEP {counts['KEEP']}，REWRITE {counts['REWRITE']}，REPLACE {counts['REPLACE']}。",
        f"- 相比第一版调整：{len(changed)} 题。",
        "",
        "## 判断变化汇总",
        "",
        "| ID | 第一版 | 严格自审 |",
        "| --- | --- | --- |",
    ]
    for item_id in changed:
        lines.append(f"| `{item_id}` | `{PILOT[item_id][0]}` | `{reviewed[item_id][0]}` |")
    lines.append("")

    for index, row in enumerate(selected, 1):
        item_id = row["annotation_id"]
        first_decision, first_query, _ = PILOT[item_id]
        decision, proposal, reason = reviewed[item_id]
        lines.extend(
            [
                f"## {index}. {item_id} · {decision}",
                "",
                f"- 内容域：`{DOMAIN_ZH[row['content_domain']]}`",
                f"- 能力：`{CAPABILITY_ZH[row['primary_capability']]}`",
                f"- 第一版判断：`{first_decision}`",
                "",
                "**原始 Query（忠实中文翻译）**",
                "",
                QUERY_ZH[item_id],
                "",
                "**第一版试改**",
                "",
                first_query,
                "",
                "**严格自审后的建议**",
                "",
                proposal,
                "",
                f"**自审结论：** {reason}",
                "",
            ]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"samples": 30, "changed": len(changed), "decisions": dict(counts), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
