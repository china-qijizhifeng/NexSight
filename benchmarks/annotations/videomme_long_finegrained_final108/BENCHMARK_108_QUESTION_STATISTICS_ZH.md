# 长视频细粒度理解 Benchmark：108 题统计

生成日期：2026-08-20

后续二维均衡工作见：`BENCHMARK_V2_BALANCING_TODO_ZH.md`。

## 核心结论

最终数据在**视频内容领域（content domain）层面实现了严格均衡**：共 6 个领域，每个领域恰好 9 个视频、18 道题，占总题量的 16.67%。54 个视频均为每个视频 2 题，因此总计 108 题。

这也验证了从旧 60 题扩充到 108 题的主要目的：新增 48 题不是等比例追加，而是针对原有内容领域缺口进行补齐，使最终各领域题量完全一致。

需要注意：**内容领域均衡不等于题型均衡**。最终 108 题中有 91 题是 `event_order`，占 84.26%。因此该 benchmark 的核心能力仍然是长视频中的多事件定位与时序排序，稀疏 OCR、跨窗口计数和长间隔身份跟踪是补充能力。

## 统计范围与数据来源

- 最终标注：`accepted_annotations.jsonl`
- 视频选择清单：`../selection_final_54.jsonl`
- 自动验证报告：`accepted_validation.json`
- 数据规模：54 个长视频、108 道 accepted 问题
- 组装方式：每个视频固定选择 2 道题
- 原始部分：60 题
- 平衡扩充部分：48 题
- 自动验证结果：0 errors、0 warnings，108/108 valid

这里的“旧 60 / 新增 48”按照最终标注的 `provenance.accepted_assembly.source_annotations_path` 统计，并与 `assembly_run.json` 中的 60 + 48 组装记录一致。

## 一、内容领域均衡情况

| 内容领域 | 旧 60 题 | 新增 48 题 | 最终题数 | 最终视频数 | 最终占比 | 子类别数 | 平均视频时长 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Artistic Performance | 8 | 10 | 18 | 9 | 16.67% | 4 | 40.09 分钟 |
| Film & Television | 8 | 10 | 18 | 9 | 16.67% | 4 | 44.90 分钟 |
| Knowledge | 18 | 0 | 18 | 9 | 16.67% | 9 | 39.53 分钟 |
| Life Record | 14 | 4 | 18 | 9 | 16.67% | 7 | 39.68 分钟 |
| Multilingual | 2 | 16 | 18 | 9 | 16.67% | 1 | 42.99 分钟 |
| Sports Competition | 10 | 8 | 18 | 9 | 16.67% | 5 | 45.11 分钟 |
| **合计** | **60** | **48** | **108** | **54** | **100%** | **30 个唯一子类别** | **42.05 分钟** |

补齐逻辑非常清楚：旧 60 题的领域题量范围为 2–18 题，其中 Multilingual 缺口最大；新增 48 题分别补充 Multilingual 16 题、Artistic Performance 10 题、Film & Television 10 题、Sports Competition 8 题和 Life Record 4 题。Knowledge 原本已经有 18 题，因此没有继续增加。

## 二、各领域的子类别覆盖

| 内容领域 | 子类别及题量 |
|---|---|
| Artistic Performance | Acrobatics 4；Magic Show 4；Stage Play 6；Variety Show 4 |
| Film & Television | Animation 4；Documentary 4；Movie & TV Show 4；News Report 6 |
| Knowledge | Astronomy 2；Biology & Medicine 2；Finance & Commerce 2；Geography 2；Humanity & History 2；Law 2；Life Tip 2；Literature & Art 2；Technology 2 |
| Life Record | Daily Life 2；Exercise 4；Fashion 2；Food 4；Handicraft 2；Pet & Animal 2；Travel 2 |
| Multilingual | Multilingual 18 |
| Sports Competition | Athletics 4；Basketball 4；Esports 2；Football 4；Other Sports 4 |

高层内容领域是完全均衡的，但子类别并没有强制完全均匀。Knowledge 的 9 个子类别各 2 题，分布最均匀；其他领域存在每个子类别 2–6 题的差异。Multilingual 在当前元数据中只有一个同名子类别，因此不能用“子类别数”衡量其内部语言多样性。

## 三、题型分布

| 题型 | 题数 | 占比 | 主要能力 |
|---|---:|---:|---|
| `event_order` | 91 | 84.26% | 在长视频中定位多个相距较远的事件并恢复其时间顺序 |
| `sparse_ocr` | 13 | 12.04% | 定位稀疏出现的文字片段并读取精确文本 |
| `cross_window_count` | 2 | 1.85% | 跨多个窗口汇总计数，而非单个局部片段计数 |
| `identity_tracking` | 2 | 1.85% | 在长时间间隔后重新识别同一对象或人物 |
| **合计** | **108** | **100%** | — |

旧 60 题由 51 道事件排序、8 道稀疏 OCR 和 1 道身份跟踪组成。新增 48 题包含 40 道事件排序、5 道稀疏 OCR、2 道跨窗口计数和 1 道身份跟踪。新增部分不仅平衡了内容领域，也补入了旧 60 题中缺失的跨窗口计数题。

## 四、题型在各内容领域中的分布

| 内容领域 | Event order | Sparse OCR | Cross-window count | Identity tracking | 合计 |
|---|---:|---:|---:|---:|---:|
| Artistic Performance | 14 | 3 | 1 | 0 | 18 |
| Film & Television | 12 | 4 | 1 | 1 | 18 |
| Knowledge | 15 | 3 | 0 | 0 | 18 |
| Life Record | 15 | 3 | 0 | 0 | 18 |
| Multilingual | 18 | 0 | 0 | 0 | 18 |
| Sports Competition | 17 | 0 | 0 | 1 | 18 |
| **合计** | **91** | **13** | **2** | **2** | **108** |

这张表说明模型总分可以公平地按内容领域比较，但不能把每个领域的得分差异完全解释为“领域理解能力”：例如 Multilingual 的 18 题全部是事件排序，而 Film & Television 同时覆盖了四种题型。

## 五、视频规模与时长

| 指标 | 数值 |
|---|---:|
| 视频数 | 54 |
| 总视频时长 | 37.84 小时 |
| 平均视频时长 | 42.05 分钟 |
| 中位视频时长 | 42.33 分钟 |
| 最短视频 | 31.26 分钟 |
| 最长视频 | 57.87 分钟 |
| 视频文件总体积 | 14.34 GiB |
| 视频选择 fine-grained score 均值 | 8.02 |

评测直接使用时长为 31.26–57.87 分钟的完整源视频文件，没有在 benchmark 构建阶段人为把短片拼接成长上下文。不同内容领域的平均视频时长约为 39.53–45.11 分钟，没有明显由某一个领域独占更长视频的情况。

## 六、答案与长视频证据结构

### 答案结构

- `ordered_list`：105 题。
- `short_text`：3 题。
- 91 道事件排序题中，17 题要求排序 3 个事件，55 题排序 4 个事件，16 题排序 5 个事件，3 题排序 6 个事件。
- 108 题中有 56 题的标准答案包含 4 个条目，是最常见的答案长度。

### 证据规模

- 共 407 个证据条目/证据工件，平均每题 3.77 个。
- 14 题有 2 个证据，19 题有 3 个，56 题有 4 个，16 题有 5 个，3 题有 6 个。
- 按“最早证据开始时间到最晚证据结束时间”计算，单题证据时间跨度平均为 27.78 分钟，中位数为 27.64 分钟。
- 证据时间跨度四分位区间为 20.58–36.33 分钟，最小 3.24 分钟，最大 54.06 分钟。

长视频需求类型如下：

| 长视频需求类型 | 题数 |
|---|---:|
| `multi_event_order` | 91 |
| `cross_window_aggregation` | 8 |
| `unlocalized_search` | 6 |
| `long_gap_identity` | 2 |
| `distant_state_comparison` | 1 |

这里的长视频需求类型与最终 `task_type` 不是一一对应关系。例如部分 sparse OCR 问题的本质是跨窗口聚合或无预定位搜索。

## 七、标注与验证质量

| 指标 | 数值 |
|---|---:|
| Accepted 问题 | 108/108 |
| 自动验证错误 | 0 |
| 自动验证警告 | 0 |
| 平均标注置信度 | 0.958 |
| 最低标注置信度 | 0.900 |
| 审核记录 | 216 条，即每题 2 条 |
| 模型盲审 | 108 条 |
| Codex visual 复核 | 108 条 |
| `supported` 审核结论 | 216/216 |

每道题都保留了标准答案、时间戳证据、证据工件及 SHA-256、视频 SHA-256、来源 provenance、长视频必要性说明和双重审核记录。最终 bundle 的自动验证报告确认 108 条记录全部有效。

## 八、如何解读这个 Benchmark

1. **可以声称内容领域均衡。** 六个高层内容领域严格各占 1/6，总分不会被某个内容领域的样本数量主导。
2. **不能声称题型均衡。** 84.26% 的问题是事件排序，整体分数主要衡量长视频多事件搜索、证据定位和时序整合能力。
3. **适合报告总体分数和分领域分数。** 建议论文表格同时报告 Overall 与 6 个 content-domain accuracy。
4. **题型分数应谨慎解释。** Sparse OCR 尚有 13 题，可以作为辅助指标；Count 和 Identity 各只有 2 题，只适合做案例分析，不适合作为稳定的独立定量结论。
5. **后续扩容优先补题型，而不是继续补内容领域。** 内容领域配额已经完全平衡；若继续造题，最有价值的是在每个领域补充 sparse OCR、cross-window count、identity tracking 等非 event-order 题型，并保持每个领域同步增加。

综上，这套 108 题 benchmark 的准确定位应是：**内容领域严格均衡、以长视频多事件时序理解为核心、带有稀疏 OCR 与少量跨窗口计数/身份跟踪能力探针的高证据密度测试集。**
