#!/usr/bin/env python3
"""Export the fixed 30-query review sample in Chinese."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from export_query_review_sample import CAPABILITIES, DOMAINS, format_time, iter_jsonl


DOMAIN_ZH = {
    "Artistic Performance": "艺术表演",
    "Film & Television": "影视",
    "Knowledge": "知识",
    "Life Record": "生活记录",
    "Sports Competition": "体育竞赛",
}
CAPABILITY_ZH = {
    "unlocalized_fact_retrieval": "无定位事实检索",
    "event_order": "事件顺序",
    "cross_window_count": "跨窗口计数",
    "identity_tracking": "身份跟踪",
    "state_attribute_change": "状态/属性变化",
    "temporal_boundary": "时间边界定位",
}
COMPLEXITY_ZH = {"core": "核心", "challenging": "挑战", "stress": "压力"}

QUERY_ZH = {
    "vmmv2_artistic_performance_fact_01": "当身穿浅金色紧身服的表演者在光亮舞台左侧摆好姿势时，屏幕上显示的节目名称是什么？",
    "vmmv2_artistic_performance_order_04": "视频中的以下时刻按什么顺序发生？\nA. 一名身穿浅色服装的表演者在伸展台上倒立，双腿抬起\nB. 一名身穿红色花纹服装的表演者双臂向上托举，上方另一名表演者水平伸展身体\nC. 一群表演者分布在升高的圆形舞台上，围绕着中央站立的人物\nD. 几名空中表演者分别悬挂在高处，下方身穿橙色服装的表演者向上伸手\n请只用字母标签作答，并以逗号分隔。",
    "vmmv2_artistic_performance_count_09": "在分别出现领结、紫色条纹领带和浅绿色衬衫的餐桌互动中，有多少名不同的男性与身穿黑色无袖上衣和浅色裙子的女性互动？",
    "vmmv2_artistic_performance_identity_06": "在两名男子并排而坐的镜头中，哪一位与此前坐在华丽红色软垫椅上的人是同一个人？",
    "vmmv2_artistic_performance_state_07": "从较早的沙发排名场景到之后的客厅场景，身穿酒红色夹克的男子的位置发生了什么变化？",
    "vmmv2_artistic_performance_boundary_02": "大幅展开的正面朝上梅花牌扇形排列，大约在什么时间变成四张在上、一张在下的五张背面朝上纸牌？",
    "vmmv2_film_television_fact_02": "燃烧的壁炉上方出现了哪几个准确的单词？",
    "vmmv2_film_television_order_09": "这段长视频中出现了以下视觉差异明显的时刻，这里特意没有按时间顺序排列：\nA. 一张巨大的棱角分明的灰色面孔出现在一个小得多的铠甲人物旁边\nB. 两个面色苍白、形似骷髅的人形角色一起站在橙光照亮的岩石内部\nC. 三名身穿戏服的男子在青色灯光照亮的走廊中面向前方\nD. 电视新闻画面中，一名金发女性出现在一名身穿红色制服的胡须男子旁边\nE. 一名铂金色头发的发言者站在木制讲台后\n这些时刻的时间顺序是什么？请只用字母标签作答，并以逗号分隔。",
    "vmmv2_film_television_count_01": "在关于虎鲸和鲸类研究的报道中，屏幕标题标识了多少个不同的专题报道？",
    "vmmv2_film_television_identity_09": "那名双手举起、与多人站在一起的长发棕发女性，后来又出现在一名赤褐色头发女性身后几步远的桌子旁。她两次出现时上身穿着什么服装？",
    "vmmv2_film_television_state_06": "在关于学校被大火烧毁的报道中，从外部废墟画面到后面的采访，所处环境发生了什么变化？",
    "vmmv2_film_television_boundary_06": "屏幕上的新闻标题大约在什么时间从“据报道国际援助人员在加沙袭击中丧生”变为“以色列持续两周的突袭后，加沙医院沦为废墟”？",
    "vmmv2_knowledge_fact_05": "在“普加乔夫起义 1773–74”和“提尔西特 1807”两张卡片之间的带日期卡片上，显示的事件名称是什么？",
    "vmmv2_knowledge_order_01": "视频中的以下时刻按什么顺序发生？\nA. 一条银色的长条 M.2 组件平放在灰色主板上\nB. 一枚方形 AMD Ryzen 7 处理器放在透明塑料盒中\nC. 一张 Radeon 显卡水平安装在电脑内部\n请只用字母标签作答，并以逗号分隔。",
    "vmmv2_knowledge_count_07": "结合开头的定义和后面介绍粒子性质的图示，视频一共说明了暗物质的多少种不同相互作用性质？",
    "vmmv2_knowledge_identity_06": "采访式近景镜头中，那名浅色齐肩发、身穿黑色上衣并面向镜头的女性是谁？",
    "vmmv2_knowledge_state_09": "在 1613 年和 1905 年的地图图示中，标为 RUSSIA 的红色领土呈现方式有何不同？",
    "vmmv2_knowledge_boundary_01": "视频大约在什么时间转入标有“PROJECT MERCURY”和“PROJECT GEMINI”的并排飞行器对比画面？",
    "vmmv2_life_record_fact_01": "菜单上标注的波兰香肠价格是多少？",
    "vmmv2_life_record_order_02": "视频中的以下时刻按什么顺序发生？\nA. 几只灰白色长颈水禽聚集在木棚或禽舍门口\nB. 鸭和鹅混合成群，聚集在数个盛水容器周围及里面\nC. 一大群鸡聚在一起，啄食地上的浅色饲料\n请只用字母标签作答，并以逗号分隔。",
    "vmmv2_life_record_count_09": "在展示首饰的多个片段中，这名女性一共在多少个不同身体部位展示了首饰？",
    "vmmv2_life_record_identity_05": "海滩场景中的哪一个人，与视频其他地方出现的那名红金色短发并留有短胡须的男子是同一个人？",
    "vmmv2_life_record_state_08": "对比身穿红色无袖上衣的光头男子直立进行集体锻炼和后来进行地面锻炼时的画面，他的姿势发生了什么变化？",
    "vmmv2_life_record_boundary_06": "视频大约在什么时间切换到打开的冰箱前摆着一个带盖大圆形食物容器的画面？",
    "vmmv2_sports_competition_fact_05": "那名身穿蓝白条纹背心、此前曾举起一只手臂的运动员，其号码布上印着什么姓氏？",
    "vmmv2_sports_competition_order_01": "视频中的以下时刻按什么顺序发生？\nA. 夜晚明亮灯光下，几个人位于绿色足球场的通道上，远处有一座球门\nB. 一名身穿黄色上衣的人在绿色草地上从两根高大的橙色杆旁跑过\nC. 一名身穿 7 号红色球衣的足球运动员背向镜头跑过球场\n请只用字母标签作答，并以逗号分隔。",
    "vmmv2_sports_competition_count_04": "在 Belgrade 22 和 Oregon22 两段锦标赛画面中，有多少段出现了身穿黄色服装的瑞典运动员坐在撑杆跳落地区边缘？",
    "vmmv2_sports_competition_identity_07": "坐在亮粉色上衣金发女性旁边的黑衣男子，与视频其他地方那名衣服上有巨大白色圆形图案的男子是同一位参与者吗？",
    "vmmv2_sports_competition_state_08": "当“Castrol EDGE PRESENTS RONALDO”标题卡在视频后面再次出现时，紧接着的红黑色画面上新增了什么单词？",
    "vmmv2_sports_competition_boundary_03": "全屏“SHORT TRACK 2018”标题卡大约在什么时间切换为四名滑冰运动员俯身过弯的实拍画面？",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="v2-query-review-30-v1")
    args = parser.parse_args()

    bundle = args.bundle_dir.resolve()
    output = args.output.resolve()
    cells = defaultdict(list)
    for row in iter_jsonl(bundle / "accepted_annotations.jsonl"):
        cells[(row["content_domain"], row["primary_capability"])].append(row)

    rng = random.Random(args.seed)
    selected = []
    for domain in DOMAINS:
        for capability in CAPABILITIES:
            candidates = sorted(cells[(domain, capability)], key=lambda row: row["annotation_id"])
            selected.append(rng.choice(candidates))
    if {row["annotation_id"] for row in selected} != set(QUERY_ZH):
        raise ValueError("Translation map does not match the fixed sample")

    lines = [
        "# V2-Core-270 Query 中文审阅样本 30 题",
        "",
        "- 抽样方式：每个“内容域 × 能力”单元抽取 1 题",
        f"- 抽样种子：`{args.seed}`",
        "- 为避免影响对 Query 风格的判断，本文档有意省略答案。",
        "- Evidence 链接指向冻结版本 `final_bundle_270` 中的证据图片。",
        "- Query 仅作忠实翻译，没有进行自然化改写。",
        "",
    ]
    for index, row in enumerate(selected, 1):
        legacy = bool((((row.get("provenance") or {}).get("assembly") or {}).get("legacy")))
        lines.extend(
            [
                f"## {index}. {row['annotation_id']}",
                "",
                f"- 内容域：`{DOMAIN_ZH[row['content_domain']]}`",
                f"- 能力：`{CAPABILITY_ZH[row['primary_capability']]}`",
                f"- 难度：`{COMPLEXITY_ZH[row['complexity_band']]}`",
                f"- 来源：`{'旧题' if legacy else '新题'}`",
                "",
                "**问题**",
                "",
                QUERY_ZH[row["annotation_id"]],
                "",
                "**证据**",
                "",
            ]
        )
        for evidence_index, evidence in enumerate(row.get("evidence") or [], 1):
            start = evidence.get("claimed_start_sec", evidence.get("start_sec"))
            end = evidence.get("claimed_end_sec", evidence.get("end_sec"))
            artifact = bundle / str(evidence["artifact_path"])
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
            relative = Path("..") / artifact.relative_to(bundle)
            lines.append(
                f"{evidence_index}. [{format_time(start)}–{format_time(end)}] "
                f"[{evidence['artifact_path']}]({relative.as_posix()})"
            )
        lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"samples": len(selected), "translations": len(QUERY_ZH), "output": str(output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
