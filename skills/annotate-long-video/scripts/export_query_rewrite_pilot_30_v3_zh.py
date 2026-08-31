#!/usr/bin/env python3
"""Export a third rewrite pass constrained to the same 30 items and evidence."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from export_query_review_sample import CAPABILITIES, DOMAINS, iter_jsonl
from export_query_review_sample_zh import CAPABILITY_ZH, DOMAIN_ZH, QUERY_ZH


# Mode is QUERY_ONLY when the existing answer remains responsive, and REDESIGN when
# the same evidence is reused but the answer contract needs a small adjustment.
V3 = {
    "vmmv2_artistic_performance_fact_01": ("QUERY_ONLY", "这场舞台表演的节目名称是什么？", "删除人物服装、舞台位置和具体镜头时刻。"),
    "vmmv2_artistic_performance_order_04": ("REDESIGN", "高空群舞和圆形平台群舞，哪一个先出现？", "将四个随机舞台画面排序收缩为两个主要表演段落的先后比较。"),
    "vmmv2_artistic_performance_count_09": ("QUERY_ONLY", "黑衣女演员在这段节目中先后与几位不同的男演员搭档？", "用节目角色代替领结、领带和衬衫等证据窗口描述。"),
    "vmmv2_artistic_performance_identity_06": ("QUERY_ONLY", "曾坐在华丽红色座椅上的男子，后来在双人镜头中坐在哪一侧？", "保留一个人物锚点和一个明确目标。"),
    "vmmv2_artistic_performance_state_07": ("QUERY_ONLY", "排名结果公布前后，酒红色夹克男嘉宾从沙发上的什么位置移动到了哪里？", "把琐碎的镜头位置比较改写成节目环节前后的移动。"),
    "vmmv2_artistic_performance_boundary_02": ("QUERY_ONLY", "展开的梅花牌变成五张背面朝上的纸牌，大约发生在什么时间？", "只保留定义时间边界所需的前后状态。"),
    "vmmv2_film_television_fact_02": ("QUERY_ONLY", "燃烧的壁炉上方显示了什么文字？", "保持简洁的找针型问题。"),
    "vmmv2_film_television_order_09": ("REDESIGN", "铂金发演讲者是在巨大灰色面孔出现之前还是之后登台？", "将五个无关画面排序收缩为两个容易理解的先后事件。"),
    "vmmv2_film_television_count_01": ("QUERY_ONLY", "关于虎鲸和鲸类研究的报道中，一共包含多少个带独立标题的专题？", "把分散窗口概括为同一报道主题。"),
    "vmmv2_film_television_identity_09": ("REDESIGN", "后来出现在桌边的棕发女性，是不是早些时候在人群中举起双手的那个人？", "不再追问背景人物的服装一致性，改为直接判断跨场景身份。"),
    "vmmv2_film_television_state_06": ("REDESIGN", "学校废墟画面之后的采访是在什么环境中进行的？", "从机械比较两个场景改为询问报道后续采访地点。"),
    "vmmv2_film_television_boundary_06": ("QUERY_ONLY", "新闻标题大约在什么时间从“国际援助人员在加沙遇难”切换到“加沙医院沦为废墟”？", "时间边界题保留转换前后的最短标题。"),
    "vmmv2_knowledge_fact_05": ("QUERY_ONLY", "1784 年的卡片展示了什么事件？", "使用卡片自身年份，不再列举前后证据卡片。"),
    "vmmv2_knowledge_order_01": ("QUERY_ONLY", "视频按什么顺序展示以下三种电脑部件？\nA. 主板上的 M.2 组件\nB. 透明盒中的 Ryzen 7 处理器\nC. 已装入电脑的 Radeon 显卡\n请只用字母标签作答。", "把镜头描述压缩为有意义的电脑部件展示顺序。"),
    "vmmv2_knowledge_count_07": ("QUERY_ONLY", "视频提到暗物质具有多少种不同的相互作用性质？", "删除开头定义和后面图示等证据路径。"),
    "vmmv2_knowledge_identity_06": ("REDESIGN", "后面白色背景前的黑衣受访者，是不是早些时候近景采访中的同一人？", "取消无证据姓名，改为现有三段 Evidence 能够支持的身份判断。"),
    "vmmv2_knowledge_state_09": ("QUERY_ONLY", "在 1613 年和 1905 年的地图中，标为 RUSSIA 的红色领土有何变化？", "年份和地图区域是自然语义锚点。"),
    "vmmv2_knowledge_boundary_01": ("QUERY_ONLY", "视频大约在什么时间开始并排比较“PROJECT MERCURY”和“PROJECT GEMINI”飞行器？", "直接询问有明确标题的段落起点。"),
    "vmmv2_life_record_fact_01": ("QUERY_ONLY", "菜单上的波兰香肠售价是多少？", "保持自然的局部视觉细节问题。"),
    "vmmv2_life_record_order_02": ("REDESIGN", "视频先展示鸡群啄食，还是先展示棚门口的长颈水禽？", "把三个分散动物画面缩减为一组清楚的先后比较。"),
    "vmmv2_life_record_count_09": ("REDESIGN", "这名女性在视频中展示了哪些类型的首饰？", "取消按身体部位计数的人工规则，直接询问展示内容。"),
    "vmmv2_life_record_identity_05": ("REDESIGN", "海滩合影中最靠近镜头的男子，是不是早些时候停车场旁的那个人？", "取消发色和胡须指纹，也删除 Evidence 未明确支持的自拍相机细节。"),
    "vmmv2_life_record_state_08": ("QUERY_ONLY", "在后面的地面训练中，红衣光头男子从站立变成了什么姿势？", "用训练阶段表达前后变化。"),
    "vmmv2_life_record_boundary_06": ("QUERY_ONLY", "视频大约在什么时间切换到打开的冰箱前摆着带盖食物容器的画面？", "保持简洁的场景边界检索。"),
    "vmmv2_sports_competition_fact_05": ("QUERY_ONLY", "那名爱沙尼亚运动员的号码布上印着什么姓氏？", "使用视频内可见的国家身份代替服装和举手动作。"),
    "vmmv2_sports_competition_order_01": ("REDESIGN", "7 号红衣球员跑过球场，是在绕橙色标杆训练之前还是之后？", "把三个松散画面缩减为两个训练事件的先后关系。"),
    "vmmv2_sports_competition_count_04": ("REDESIGN", "在 Belgrade 22 和 Oregon22 两站比赛中，身穿黄衣的瑞典运动员是否都曾坐在撑杆跳落地区边缘？", "把对两个比赛段落的机械计数改为自然的是非比较。"),
    "vmmv2_sports_competition_identity_07": ("QUERY_ONLY", "坐在粉衣女性旁边的黑衣男子，后来是否再次出现？", "删除白色圆形图案等用于反向定位的服装指纹。"),
    "vmmv2_sports_competition_state_08": ("QUERY_ONLY", "“RONALDO”标题再次出现后，下一张画面上的关键词是什么？", "删除“新增”这一已经比较过画面的暗示。"),
    "vmmv2_sports_competition_boundary_03": ("QUERY_ONLY", "全屏“SHORT TRACK 2018”标题大约在什么时间切换到四名选手过弯的比赛画面？", "保持清楚的标题到比赛画面的时间边界。"),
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
    if {row["annotation_id"] for row in selected} != set(V3):
        raise ValueError("V3 map does not match the fixed 30-item sample")

    counts = Counter(V3[row["annotation_id"]][0] for row in selected)
    lines = [
        "# V2-Core-270 当前 30 题 Query 继续试改（V3）",
        "",
        "- 只处理原来的 30 道题，不引入其他候选题。",
        "- 所有建议继续使用当前视频和当前 Evidence。",
        "- `QUERY_ONLY`：现有答案仍能回答新 Query；`REDESIGN`：Evidence 可复用，但需同步调整答案形式并重新验收。",
        f"- 结果：QUERY_ONLY {counts['QUERY_ONLY']}，REDESIGN {counts['REDESIGN']}。",
        "- 本文档没有修改冻结 bundle。",
        "",
    ]
    for index, row in enumerate(selected, 1):
        mode, proposal, reason = V3[row["annotation_id"]]
        impact = "只改 Query，答案与 Evidence 保持不变" if mode == "QUERY_ONLY" else "保留当前 Evidence，调整答案形式并重新验收"
        lines.extend(
            [
                f"## {index}. {row['annotation_id']} · {mode}",
                "",
                f"- 内容域：`{DOMAIN_ZH[row['content_domain']]}`",
                f"- 能力：`{CAPABILITY_ZH[row['primary_capability']]}`",
                f"- 影响：{impact}",
                "",
                "**原始 Query（忠实中文翻译）**",
                "",
                QUERY_ZH[row["annotation_id"]],
                "",
                "**V3 试改 Query**",
                "",
                proposal,
                "",
                f"**修改理由：** {reason}",
                "",
            ]
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"samples": 30, "modes": dict(counts), "output": str(args.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
