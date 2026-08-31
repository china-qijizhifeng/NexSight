#!/usr/bin/env python3
"""Export a Chinese before/after query-rewrite pilot for the fixed 30 samples."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from export_query_review_sample import CAPABILITIES, DOMAINS, iter_jsonl
from export_query_review_sample_zh import CAPABILITY_ZH, DOMAIN_ZH, QUERY_ZH


PILOT = {
    "vmmv2_artistic_performance_fact_01": ("REWRITE", "浅金色服装的表演者登台时，屏幕显示的节目名称是什么？", "删除舞台方位和姿态等不必要定位信息。"),
    "vmmv2_artistic_performance_order_04": ("REPLACE", "不建议表面改写；应换成具有表演流程意义的顺序问题。", "四个舞台构图彼此缺少语义关系，属于从证据画面反向拼出的排序任务。"),
    "vmmv2_artistic_performance_count_09": ("REWRITE", "身穿黑色无袖上衣和浅色裙子的女性，在视频中一共与多少位不同男伴进行餐桌互动？", "删除对领结、领带和衬衫三个证据窗口的逐项提示。"),
    "vmmv2_artistic_performance_identity_06": ("REWRITE", "曾坐在华丽红色座椅上的男子，后来在双人镜头中坐在哪一侧？", "改为一个人物锚点加一个明确问题。"),
    "vmmv2_artistic_performance_state_07": ("REWRITE", "从沙发排名环节到后面的客厅环节，酒红色夹克男子的位置发生了什么变化？", "保留必要的前后事件，压缩镜头式描述。"),
    "vmmv2_artistic_performance_boundary_02": ("REWRITE", "展开的梅花牌变成五张背面朝上的纸牌，大约发生在什么时间？", "保留边界两侧状态，删除牌阵布局说明。"),
    "vmmv2_film_television_fact_02": ("KEEP", "燃烧的壁炉上方显示了什么文字？", "原题已经是简洁的找针型问题，仅作中文表达调整。"),
    "vmmv2_film_television_order_09": ("REPLACE", "不建议表面改写；应换成围绕剧情发展或角色行动的顺序问题。", "五个视觉奇观只是随机画面集合，没有自然的用户信息需求。"),
    "vmmv2_film_television_count_01": ("REWRITE", "关于虎鲸和鲸类研究的报道中，一共包含多少个带独立标题的专题？", "把多个报道窗口概括为一个有意义的报道集合。"),
    "vmmv2_film_television_identity_09": ("REWRITE", "双手举起的棕发女性后来在桌边再次出现时，两次都穿着什么上衣？", "用首次动作作为人物锚点，删除发色、相对位置和周围人物的叠加描述。"),
    "vmmv2_film_television_state_06": ("KEEP", "关于学校被大火烧毁的报道，从废墟画面转到后面的采访时，场景发生了什么变化？", "前后状态明确，问题具有正常的报道理解目的。"),
    "vmmv2_film_television_boundary_06": ("KEEP", "屏幕上的新闻标题大约在什么时间从“国际援助人员在加沙袭击中丧生”切换为“加沙医院在突袭后沦为废墟”？", "时间边界题需要同时说明转换前后的标题。"),
    "vmmv2_knowledge_fact_05": ("KEEP", "在“普加乔夫起义 1773–74”和“提尔西特 1807”之间的卡片上，显示的事件名称是什么？", "相邻卡片是简洁且必要的检索锚点。"),
    "vmmv2_knowledge_order_01": ("REWRITE", "视频按什么顺序展示以下三种电脑部件？\nA. 主板上的 M.2 组件\nB. 透明盒中的 Ryzen 7 处理器\nC. 已装入电脑的 Radeon 显卡\n请只用字母标签作答。", "把三个孤立镜头概括为电脑部件展示流程，同时保留原标签和答案格式。"),
    "vmmv2_knowledge_count_07": ("REWRITE", "视频一共介绍了暗物质的多少种不同相互作用性质？", "删除“开头定义”和“后面图示”等证据路径。"),
    "vmmv2_knowledge_identity_06": ("REPLACE", "不建议保留当前姓名题；可另造一个有视频内姓名依据的人物问题。", "Paula Scher 这一答案没有出现在 Evidence 中，改成是否再次出现虽可作答，但信息价值过低。"),
    "vmmv2_knowledge_state_09": ("KEEP", "在 1613 年和 1905 年的地图中，标为 RUSSIA 的红色领土有何变化？", "年份和地图区域都是自然、稳定的语义锚点。"),
    "vmmv2_knowledge_boundary_01": ("KEEP", "视频大约在什么时间开始并排比较“PROJECT MERCURY”和“PROJECT GEMINI”飞行器？", "目标段落有明确标题，适合直接询问起始时间。"),
    "vmmv2_life_record_fact_01": ("KEEP", "菜单上的波兰香肠售价是多少？", "已经符合局部视觉细节问题风格。"),
    "vmmv2_life_record_order_02": ("REPLACE", "不建议表面改写；应换成具有饲养流程或事件发展意义的顺序问题。", "鸡、棚门水禽和水盆周围鸭鹅只是三个分散画面，排序目的不自然。"),
    "vmmv2_life_record_count_09": ("REWRITE", "这名女性在视频中一共展示了佩戴在多少个不同身体部位的首饰？", "把多个展示窗口概括为完整的首饰展示过程。"),
    "vmmv2_life_record_identity_05": ("REWRITE", "此前出现的红金色短发男子，在后面的海滩合影中站在哪里？", "删除胡须等次要特征，把问题改成自然的跨场景人物定位。"),
    "vmmv2_life_record_state_08": ("REWRITE", "红衣光头男子从站立操转到后面的地面动作时，姿势发生了什么变化？", "保留人物的最短可用指代和两个有意义的运动阶段。"),
    "vmmv2_life_record_boundary_06": ("KEEP", "视频大约在什么时间切换到打开的冰箱前摆着带盖食物容器的画面？", "这是简洁的局部场景边界检索。"),
    "vmmv2_sports_competition_fact_05": ("KEEP", "此前举手的蓝白条纹运动员，号码布上印着什么姓氏？", "动作加队服构成足够简短的跨场景人物锚点。"),
    "vmmv2_sports_competition_order_01": ("REPLACE", "不建议表面改写；应换成围绕一次进攻、训练流程或比赛进程的顺序问题。", "球门、橙色杆和 7 号球员三个画面缺少可解释的事件关系。"),
    "vmmv2_sports_competition_count_04": ("KEEP", "在 Belgrade 22 和 Oregon22 两段比赛中，有几段出现了这名瑞典运动员坐在撑杆跳落地区边缘？", "比赛名称和目标状态都是必要条件，没有逐项泄露证据内容。"),
    "vmmv2_sports_competition_identity_07": ("REWRITE", "坐在粉衣女性旁边的黑衣男子，是不是后来穿着带白色圆形图案上衣的那个人？", "去掉发色、亮度和图案大小等多余属性。"),
    "vmmv2_sports_competition_state_08": ("KEEP", "“Castrol EDGE PRESENTS RONALDO”标题再次出现后，下一张红黑色画面新增了什么单词？", "标题是稳定锚点，问题是自然的前后画面变化。"),
    "vmmv2_sports_competition_boundary_03": ("KEEP", "全屏“SHORT TRACK 2018”标题大约在什么时间切换到四名选手过弯的比赛画面？", "边界前后状态清晰，描述长度合理。"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="v2-query-review-30-v1")
    args = parser.parse_args()

    bundle = args.bundle_dir.resolve()
    cells = defaultdict(list)
    for row in iter_jsonl(bundle / "accepted_annotations.jsonl"):
        cells[(row["content_domain"], row["primary_capability"])].append(row)
    rng = random.Random(args.seed)
    selected = []
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            candidates = sorted(cells[(domain, capability)], key=lambda row: row["annotation_id"])
            selected.append(rng.choice(candidates))
    if {row["annotation_id"] for row in selected} != set(PILOT):
        raise ValueError("Pilot map does not match the fixed 30-item sample")

    counts = Counter(PILOT[row["annotation_id"]][0] for row in selected)
    lines = [
        "# V2-Core-270 Query 试改 30 题前后对比",
        "",
        "- 范围：每个“内容域 × 能力”单元抽取 1 题，共 30 题",
        f"- 抽样种子：`{args.seed}`",
        "- 本文档仅为风格试改，没有修改冻结 bundle。",
        "- `KEEP`：原意和结构可保留；`REWRITE`：保留答案与 Evidence；`REPLACE`：问题意图本身需要换题。",
        f"- 结果：KEEP {counts['KEEP']}，REWRITE {counts['REWRITE']}，REPLACE {counts['REPLACE']}。",
        "",
    ]
    for index, row in enumerate(selected, 1):
        decision, proposal, reason = PILOT[row["annotation_id"]]
        impact = "答案与 Evidence 均不变" if decision in {"KEEP", "REWRITE"} else "需要重新造题并重新验收答案与 Evidence"
        lines.extend(
            [
                f"## {index}. {row['annotation_id']} · {decision}",
                "",
                f"- 内容域：`{DOMAIN_ZH[row['content_domain']]}`",
                f"- 能力：`{CAPABILITY_ZH[row['primary_capability']]}`",
                f"- 影响：{impact}",
                "",
                "**原始 Query（忠实中文翻译）**",
                "",
                QUERY_ZH[row["annotation_id"]],
                "",
                "**试改 Query**",
                "",
                proposal,
                "",
                f"**理由：** {reason}",
                "",
            ]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"samples": len(selected), "decisions": dict(counts), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
