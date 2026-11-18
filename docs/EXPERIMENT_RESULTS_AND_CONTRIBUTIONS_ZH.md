# NexVideoAgent 全部实验结果、分析与工作贡献

> 历史记录：本文描述当时的题集与实验，不代表当前 Core310 的结果。当前 Query、GT 和版本哈希见 [Core310 发布说明](../benchmarks/annotations/core310/README.md)；旧题集可在 Git 历史 `8595c2a` 中查询。

> 统计截止：2026-08-11  
> 当前主评测集：`videomme_long_finegrained_v1`  
> 文档定位：项目汇报、论文实验章节和后续实验设计的统一事实底稿

## 1. 执行摘要

本阶段完成了从保密交通视频评测向公开来源长视频评测的迁移，并形成了一个可追溯的细粒度长视频 benchmark、一套可复现的 Direct/Agent 评测框架、一套证据台账机制，以及覆盖 GPT、Qwen 和 Nex 系列模型的实验矩阵。

当前最重要的结论如下：

1. **Agent 方法对具备较强工具规划能力的模型有效。** GPT-5.6-Sol 从最佳 Direct 的 `29/60` 提升到 Agent 的 `35/60`，提升 `6` 题、`10.0` 个百分点；GPT-5.6-Luna 从 `23/60` 提升到 `28/60`，提升 `5` 题、`8.3` 个百分点。
2. **效果不是所有模型自动获得的。** Qwen3.5-35B 从最佳 Direct 的 `22/60` 降到 Agent 的 `11/60`；Qwen3.5-397B 的 Agent 为 `20/59`，按完整 60 题计为 `33.3%`，没有超过 Direct 的 `22/60`。这说明 Agent 收益高度依赖基础模型的工具调用、时间规划和证据维护能力。
3. **证据台账同时改善准确率和执行效率。** 对 Sol 和 Luna，台账均带来 `+3/60`、即 `+5.0` 个百分点；同时总工具调用分别下降 `16.7%` 和 `35.1%`，`watch_clip` 调用分别下降 `28.2%` 和 `32.4%`。
4. **Agent 的主要价值不是简单增加输入帧，而是主动发现和组织证据。** Direct 的帧数扩展并不单调有效：Sol 的 64 帧明显低于 32/128 帧，Luna 的 64/128 帧均未超过 32 帧；Nex-N2-Pro-RS 在 128 帧时出现 46 次 OOM。
5. **当前 Nex 结果主要反映部署容量，而非模型能力。** N2-Pro-RS 的 32/64 帧 Direct 均为 `20/60`，但 128 帧只有 14 题正常返回、46 题 OOM；N2-Mini 的最新完整 Agent 请求在首次模型调用就 OOM，尚不能形成有效 Agent 分数。
6. **实验资产已经具备复现和审计能力。** Direct 保存 query、图像顺序与哈希、原始响应和每次 HTTP 尝试；Agent 保存 query、最终回答、完整 history、raw 和 trace。重复 resume 的结果采用按 `question_id` 保留最后一条的统一统计口径。

因此，本阶段最稳健的科研主张不是“Agent 对所有模型都有效”，而是：

> **长视频细粒度理解可以通过主动证据搜索和显式证据管理获得显著收益，但这种收益要求基础模型具备足够强的 agentic policy；证据台账是一个可测量、可消融、同时改善准确率与工具效率的关键机制。**

## 2. 我们完成了什么

### 2.1 构建了不依赖保密交通视频的新 benchmark

由于交通视频不能泄露，本项目没有继续把交通视频 benchmark 作为最终公开识别标准，而是从 Video-MME 的公开长视频池中重新构建细粒度长视频题目。

最终 v1 数据集包含：

| 指标 | 数值 |
|---|---:|
| 视频数 | 30 |
| 问题数 | 60，每视频严格 2 题 |
| 视频总时长 | 20.98 小时 |
| 单视频时长范围 | 31.3 至 57.9 分钟 |
| 平均单视频时长 | 42.0 分钟 |
| `event_order` | 51 |
| `sparse_ocr` | 8 |
| `identity_tracking` | 1 |
| 最终证据 artifact | 227 |
| 最终校验错误/警告 | 0 / 0 |

数据构建 manifest 位于 [`dataset_bundle/build_manifest.json`](annotations/videomme_long_finegrained_v1/dataset_bundle/build_manifest.json)，最终 accepted 校验位于 [`accepted_validation.json`](annotations/videomme_long_finegrained_v1/accepted_final/accepted_validation.json)。源视频不打包、不再分发，只保留来源标识并遵守上游 Video-MME 条款。

### 2.2 沉淀了可复用的标注管线

标注不采用“模型生成一次即作为真值”的方式，而是形成了以下闭环：

```text
冻结来源与哈希
  -> 全时间线 storyboard
  -> 模型生成候选
  -> 确定性规范化
  -> 密集证据抽取
  -> 模型盲验
  -> answer-free 人工/Codex 视觉盲审
  -> 拒绝或 accepted
  -> 最终校验与 bundle
```

关键规则包括：

- 模型只负责提出候选，不能自行决定 accepted。
- 最终审核者在记录答案前不能看到候选答案。
- 盲重建与隐藏答案不一致时必须拒绝，不能事后修改盲答案。
- 每道题绑定时间窗、证据图片路径和 SHA-256。
- 完成的 run 不原地修改；替换和扩量使用新 run ID。
- 扩量时冻结旧 selection，在排除已有视频后补选，不能覆盖旧集合。

完整中文策略见 [`annotation-strategy.zh-CN.md`](skills/annotate-long-video/references/annotation-strategy.zh-CN.md)，可执行入口见 [`SKILL.md`](skills/annotate-long-video/SKILL.md)。管线中已经实现选择、storyboard、候选生成、证据抽取、盲审、汇总和校验等脚本。

### 2.3 建成了统一 Direct/Agent 评测与审计框架

Direct 评测采用完整分辨率 JPEG 质量 95 的均匀帧采样，图像逐张上传，不使用拼图作为正式输入。正式比较覆盖 32、64、128 帧。

Agent 框架支持：

- `get_video_metadata`、`glance_video`、`watch_clip`、`save_frame`；
- `ledger_add`、`ledger_read`；
- 单帧图像子 Agent；
- OCR timeline 和单帧 OCR；
- 运行时可发现的检测、ReID、深度和光流专家工具；
- 文件、shell 等辅助工具；
- 100 轮上限、并发、断点续跑、错误重试和 trace 导出。

需要特别说明：**工具被注册不等于工具被实际调用，工具被调用也不等于调用成功。** 本文的工具行为结论均来自 `raw.jsonl` 中的真实 history，而不是 YAML 工具列表。

## 3. 统计口径

所有结果按以下口径重新核验：

1. 以 `preds.jsonl` 为主，不直接信任可能被 resume 覆盖的 `summary.json`。
2. 同一目录出现重复 `question_id` 时，按文件顺序保留最后一条。
3. Direct 仅将 `status=ok` 视为正常模型返回；OOM/error 单独统计。
4. Agent 同时检查非空回答、`<answer>`、history、工具错误和缺失题。
5. 不把部分完成、错误占位或 OOM 结果与完整 60 题准确率混为一谈。
6. `Accuracy = correct / 60`；若运行不满 60 题，同时报告完成样本准确率和完整集合口径。

带有 `stale`、`stopped_lowres` 的目录和早期 `direct_uniform*` 试跑不进入正式主表；它们保留为工程审计资产。正式 Direct 统一采用 `direct_frames*` 结果。

## 4. Direct 全部结果

### 4.1 GPT 与 Qwen：32/64/128 帧

| 模型 | 32 帧 | 64 帧 | 128 帧 | 最佳 Direct |
|---|---:|---:|---:|---:|
| GPT-5.6-Sol | 28/60，46.7% | 22/60，36.7% | **29/60，48.3%** | **29/60，48.3%** |
| GPT-5.6-Luna | **23/60，38.3%** | 21/60，35.0% | 22/60，36.7% | **23/60，38.3%** |
| Qwen3.5-35B-A3B | 16/60，26.7% | 18/60，30.0% | **22/60，36.7%** | **22/60，36.7%** |
| Qwen3.5-397B-A17B | 18/60，30.0% | 19/60，31.7% | **22/60，36.7%** | **22/60，36.7%** |

Direct 的关键观察：

- 帧数不是单调收益。Sol 的 64 帧比 32 帧低 10 个百分点；Luna 的 128 帧仍低于 32 帧。
- Qwen 两个规模都随帧数增加而改善，但到 128 帧时均停在 `36.7%`。
- Qwen397B 没有在该 benchmark 上超过 Qwen35B 的 128 帧结果，说明规模增长没有自动转化为更好的细粒度时序理解。
- Sol 128 帧是当前最强 Direct：`29/60`。

### 4.2 Direct 按题型观察

各模型最佳总体 Direct 的题型分解如下：

| 模型/设置 | Event order | Sparse OCR | Identity | 总体 |
|---|---:|---:|---:|---:|
| Sol 128 帧 | 26/51 | 2/8 | 1/1 | 29/60 |
| Luna 32 帧 | 20/51 | 2/8 | 1/1 | 23/60 |
| Qwen35B 128 帧 | 19/51 | 2/8 | 1/1 | 22/60 |
| Qwen397B 128 帧 | 19/51 | 2/8 | 1/1 | 22/60 |
| N2-Pro-RS 32 帧 | 19/51 | 0/8 | 1/1 | 20/60 |

`event_order` 是决定总体排名的主要题型；Direct 模式下所有模型的 sparse OCR 都较弱。

## 5. Agent 全部有效结果

### 5.1 总体与题型结果

| 模型 | 完成 | Event order | Sparse OCR | Identity | 完整 60 题口径 |
|---|---:|---:|---:|---:|---:|
| **GPT-5.6-Sol Agent** | 60/60 | 27/51 | **7/8** | 1/1 | **35/60，58.3%** |
| **GPT-5.6-Luna Agent** | 60/60 | 22/51 | 5/8 | 1/1 | **28/60，46.7%** |
| Qwen3.5-397B Agent | 59/60 | 14/50 | 5/8 | 1/1 | 20/60，33.3%（完成样本 20/59，33.9%） |
| Qwen3.5-35B Agent | 60/60 | 9/51 | 1/8 | 1/1 | 11/60，18.3% |

### 5.2 Agent 相对最佳 Direct

| 模型 | 最佳 Direct | Agent | 变化 |
|---|---:|---:|---:|
| GPT-5.6-Sol | 29/60，48.3% | **35/60，58.3%** | **+6 题，+10.0pp** |
| GPT-5.6-Luna | 23/60，38.3% | **28/60，46.7%** | **+5 题，+8.3pp** |
| Qwen3.5-397B | 22/60，36.7% | 20/60，33.3% | -2 题，-3.3pp |
| Qwen3.5-35B | 22/60，36.7% | 11/60，18.3% | -11 题，-18.3pp |

这一组结果证明两件事：

1. 框架并非普遍无效，因为两个 GPT 模型都获得了明确绝对增益。
2. 框架也不是“加工具必涨分”，Qwen 的退化表明 agentic policy 本身是独立能力维度。

### 5.3 Agent 的收益来自哪里

相对各自最佳 Direct：

- Sol：event order `26 -> 27`，sparse OCR `2 -> 7`，总计 `+6`。
- Luna：event order `20 -> 22`，sparse OCR `2 -> 5`，总计 `+5`。
- Qwen397B：event order `19 -> 14`，sparse OCR `2 -> 5`，净结果 `-2`。
- Qwen35B：event order `19 -> 9`，sparse OCR `2 -> 1`，净结果 `-11`。

因此，Agent 的主要风险不是“完全找不到文字”，而是模型在长时间轴上不能稳定完成：

- 全局覆盖；
- 每个事件的独立定位；
- 时间边界合法性；
- 已找到证据的持续维护；
- 最终完整排序。

Qwen397B 的 OCR 有提升，但 event-order 退化抵消了增益。这是当前最直接的模型诊断。

## 6. 证据台账消融

消融只移除台账工具、台账 prompt 指令和 reset middleware；OCR、视频工具和子 Agent 保持不变。台账由 prompt 引导模型主动调用，当前并不是框架强制每条观察自动写入。

### 6.1 准确率

| 模型 | 无台账 | 有台账 | 增益 |
|---|---:|---:|---:|
| GPT-5.6-Sol | 32/60，53.3% | **35/60，58.3%** | **+3 题，+5.0pp** |
| GPT-5.6-Luna | 25/60，41.7% | **28/60，46.7%** | **+3 题，+5.0pp** |

配对结果：

| 模型 | 台账独赢 | 无台账独赢 | 两者都对 | 两者都错 | 双侧精确检验 |
|---|---:|---:|---:|---:|---:|
| Sol | 10 | 7 | 25 | 18 | p=0.629 |
| Luna | 9 | 6 | 19 | 26 | p=0.607 |

两组都呈现一致的正向点估计，但 60 题规模下尚未达到统计显著。正确表述是“**稳定正向信号**”，不能表述为已经完成显著性证明。

### 6.2 工具效率

| 模型 | 设置 | 总工具调用 | 每题平均 | `watch_clip` | 相对无台账变化 |
|---|---|---:|---:|---:|---:|
| Sol | 无台账 | 4,229 | 70.5 | 2,873 | - |
| Sol | 有台账 | **3,522** | **58.7** | **2,062** | 总调用 -16.7%，watch -28.2% |
| Luna | 无台账 | 8,873 | 147.9 | 3,459 | - |
| Luna | 有台账 | **5,757** | **96.0** | **2,340** | 总调用 -35.1%，watch -32.4% |

这是台账最有价值的结果：它不仅提高准确率，还减少重复看视频。台账把已经找到的事件外化后，模型更少重复扫描相同时间窗。

### 6.3 实际台账遵循率

| 模型 | 至少调用一次 `ledger_add` 的题 | 至少调用一次 `ledger_read` 的题 |
|---|---:|---:|
| Sol | 60/60 | 59/60 |
| Luna | 60/60 | 56/60 |
| Qwen397B | 52/59 | 53/59 |
| Qwen35B | 23/60 | 31/60 |

Qwen35B 的台账遵循明显较弱，这与其 Agent 大幅退化一致。该结果进一步支持“基础模型的 agentic instruction-following 是方法能否生效的前置条件”。

## 7. Trace 与运行质量审计

### 7.1 Qwen397B Agent

Qwen397B 目录中有 59 个唯一问题的 pred/raw/trace，缺失 `vmmfg_820_01`。

对已有 59 题：

- 59 题都有非空模型输出和 `<answer>`；
- 59 题 runner 均写出正式结果；
- 共 3,108 次工具调用，平均 52.68 次/题；
- 21 题出现过显式工具错误，共 46 次失败结果；
- 30 次为 `watch_clip` 时间越界或参数问题；
- 5 次为 `save_frame` 参数错误；
- 10 次为单帧 OCR 图片不存在或连接失败；
- 1 次为视频 OCR incomplete chunked read；
- 59 个最终答案中有 57 个结构完整；两条不完整项也都是 event-order。严格按“无工具错误且答案结构完整”计为 37/59。

有工具错误的 21 题为 `7/21=33.3%`，无显式工具错误的 38 题为 `13/38=34.2%`。两组几乎相同，因此 Qwen397B 没超过 Direct 不能简单归因于工具异常，主要还是时序规划能力不足。

与 Direct 128 帧在共同 59 题上的配对结果为：Agent 独赢 9 题、Direct 独赢 11 题、两者都对 11 题、两者都错 28 题，双侧检验 `p=0.824`。当前 `-2` 题差距很小，不能证明 Agent 对 Qwen397B 有稳定负作用；但同样没有证据表明它带来增益。

### 7.2 OCR 工具实际状态

必须区分“模型获得 sparse OCR 正确答案”和“OCR 专家工具成功”：

- Qwen397B 实际有 14 次成功 OCR 工具结果，同时有 11 次 OCR 工具失败；其 sparse OCR 从 Direct `2/8` 提升到 Agent `5/8`。
- Qwen35B 有 13 次成功视频 OCR timeline 结果，但台账和整体规划不足，最终 sparse OCR 仅 `1/8`。
- Sol 和 Luna 正式 Agent 运行中的 OCR MCP 调用均遭遇 SSE timeout 或连接类错误；它们的 OCR 题增益主要来自直接看帧、截图和图像子 Agent，不能归因于外部 OCR 服务。

因此，当前实验可以证明“主动视觉搜索提高了 sparse-text 任务表现”，但还不能干净证明“外部 OCR 工具本身贡献了多少”。后续需要在稳定 OCR 服务上做单独 `OCR on/off` 消融。

### 7.3 早期 Qwen35B 无 OCR 探索实验

在当前 60 题正式协议之前，项目还运行过一组 52 题非 OCR 子集实验。该实验使用较早的 Agent 配置，不含 OCR/MCP 和持久台账，图像子 Agent 也没有成功注册，因此不与第 5 节主表直接比较。

| 指标 | 结果 |
|---|---:|
| 全量端到端准确率 | 4/52，7.69% |
| 成功作答准确率 | 4/49，8.16% |
| 答题覆盖率 | 49/52，94.23% |
| Event order 全量 | 3/51，5.88% |
| Identity | 1/1 |
| 内容审查阻断 | 3/52，均为 `DataInspectionFailed` |
| 主 Agent 工具调用 | 2,181 |
| `watch_clip` | 2,077 |
| 持久台账写入 | 0 |

该实验的贡献不是提供一个强分数，而是暴露了早期系统的三个问题：过度重复扫描、没有结构化证据记忆、以及上游安全审查会造成不可归因于识别能力的缺失。完整记录见 [`RESULTS.zh-CN.md`](results/qwen35b_a3b_finegrained_noocr_20260803/RESULTS.zh-CN.md)。

## 8. Nex 系列实验与 OOM 结论

### 8.1 Direct

| 模型/设置 | 正常返回 | OOM | 正确 | 结论 |
|---|---:|---:|---:|---|
| Nex-N2-Pro-RS 32 帧 | 60/60 | 0 | 20/60，33.3% | 有效结果 |
| Nex-N2-Pro-RS 64 帧 | 60/60 | 0 | 20/60，33.3% | 有效结果，未超过 32 帧 |
| Nex-N2-Pro-RS 128 帧 | 14/60 | 46 | 6/60 | OOM 污染，不作为有效能力点 |
| Nex-N2-Mini 32 帧 | 14/60 | 46 | 3/60 | OOM 污染，不作为有效能力点 |
| Nex-N2-Pro 128 帧失败子集重跑 | 0/14 | 14 | 0 | 单并发仍全部 OOM，已停止 |

128 帧失败不是并发导致：在停止其他 N2 任务、只用单并发重跑失败题后，N2-Pro 仍连续 14/14 OOM。这说明当时的部署显存容量不足。

### 8.2 Agent

- N2-Mini 旧 all-tools 运行没有完成任何题。
- N2-Pro-RS 旧 all-tools 运行只完成 1 题且答错；该题耗时约 2 小时 14 分，调用 187 次工具，不能形成 benchmark 分数。
- 2026-08-11 的 N2-Mini core-tools 真实 benchmark smoke 在首次完整 Agent 模型请求时返回 HTTP 500 OOM：额外请求 620 MiB 时仅余 312.62 MiB，`agent_history=0`，尚未进入工具循环。
- N2-Mini 和 N2-Pro-RS 的纯文本 `/responses` 探针均可返回 HTTP 200，说明模型名、鉴权和基础接口可用；问题发生在完整 Agent payload/服务显存阶段。

因此，Nex Agent 目前的正确状态是“**尚未获得有效结果**”，不能与 GPT/Qwen Agent 分数横向比较。根据当前停止规则，OOM 不再继续消耗请求。

## 9. 综合研究结论

### 9.1 我们的方法有效，但有效性是条件性的

对两个 GPT 模型，Agent 相对最佳 Direct 都获得了 5 至 6 题提升；对两个模型的台账消融也都得到 `+3/60`。这构成了方法有效的正向证据。

但 Qwen 没有获得同样收益，因此更准确的结论是：

> 主动视频搜索和证据台账是有效机制；是否能把机制转化为最终准确率，取决于基础模型是否能稳定规划工具、遵守时间边界、完整维护事件集合并在最后收敛。

### 9.2 Qwen 当前的核心短板是 agentic execution，不是单纯视觉能力

Qwen35B/397B 在 128 帧 Direct 都能达到 `22/60`，说明模型能从一次性视觉输入中提取一定信息。进入 Agent 后：

- 35B 台账调用遵循率低，event-order 从 19/51 降到 9/51；
- 397B 会更多地使用台账和 OCR，但仍出现时间越界、无效参数和不完整事件排序；
- 397B 的 OCR 提升无法抵消 event-order 下降。

这为后续训练给出明确方向：需要训练的不是更多通用视频知识，而是长视频工具轨迹，包括完整覆盖、合法时间参数、证据写入、相邻验证和终止策略。

### 9.3 台账是当前最清晰、最可发表的机制贡献

台账具备三项同时成立的证据：

1. 两个模型上准确率方向一致，均 `+5.0pp`；
2. 两个模型上总工具调用显著减少；
3. `watch_clip` 重复调用减少约三成。

这使台账不仅是“prompt 里要求记笔记”，而是一个可量化的长上下文证据管理机制。下一步应将其从模型自愿行为升级为框架可控行为，并在更大测试集上验证显著性。

### 9.4 当前 benchmark 确实测到了长视频 Agent 的关键难点

30 个视频平均 42 分钟，51/60 为多事件排序题。Direct 加帧不稳定，Agent 又容易在全局覆盖和跨窗证据保持上失败，说明该数据集不是普通单帧识别题的简单扩充，而是在测量：

- 未知位置的证据发现；
- 多个远隔事件的完整召回；
- 跨窗口时间排序；
- 稀疏文字定位；
- 长轨迹中的证据维护。

## 10. 本阶段工作的贡献

### 10.1 数据贡献

构建了一个以公开长视频为来源、避免泄露保密交通数据、包含 30 个视频和 60 道细粒度问题的新 benchmark。每道题都有可追溯证据、来源哈希、审核记录和最终校验。

### 10.2 标注方法贡献

建立了“候选生成不等于真值”的双层盲审管线，将模型候选、模型盲验和人工/Codex 视觉盲审严格分离；支持拒绝、替换、immutable run 和确定性 bundle 构建。

### 10.3 Agent 方法贡献

实现了“证据发现 -> 证据记账 -> 证据回读 -> 最终验证”的长视频 Agent，将长视频理解明确建模为视觉证据的长上下文管理问题，而不是单次大规模帧输入。

### 10.4 证据台账贡献

通过双模型消融证明台账具有准确率和效率的双重正向信号：`+5pp`，同时减少 16.7% 至 35.1% 的总工具调用。这是当前最扎实的机制级贡献。

### 10.5 评测工程贡献

统一了 Direct 与 Agent 的实验记录，保存真实 query、图像输入、模型回答、HTTP 尝试、raw history 和 trace；支持 tmux、并发、resume、失败题重跑和去重统计，使结果能够复查而不是只剩一个 accuracy 数字。

### 10.6 实证贡献

完成了 4 个 GPT/Qwen 模型的 32/64/128 帧 Direct 矩阵、4 个有效 Agent 主实验、2 组台账消融和 Nex 容量诊断。结果揭示：

- 帧数扩展不是稳定替代方案；
- Agent 收益具有显著模型依赖性；
- Qwen 的工具执行能力是可训练瓶颈；
- OOM 和工具服务失败必须与模型能力分开报告。

### 10.7 训练方向贡献

现有 trace 已经提供可用于 Qwen SFT/RL 的行为监督信号：

- 合法/非法时间窗；
- 是否完成全时间线覆盖；
- 是否为每个事件建立证据；
- 是否调用并回读台账；
- 是否检查相邻帧与重复场景；
- 是否输出完整标签集合；
- 单位正确答案所消耗的工具调用数。

这使后续训练不必只优化最终答案，可以直接优化 agentic trajectory。

## 11. 当前不能过度声称的内容

1. 不能声称 Agent 对所有模型都有效；Qwen 结果明确不支持这一说法。
2. 不能声称台账增益已经统计显著；当前 p 值为 0.629 和 0.607。
3. 不能把 GPT 的 sparse OCR 增益归因于 OCR MCP；其正式运行中 OCR 服务调用多数失败。
4. 不能把 Nex 128 帧和 Agent 失败当成模型能力分数；这些结果主要是显存容量诊断。
5. 不能把“工具在 YAML 中存在”写成“模型实际使用了工具”。
6. 当前 benchmark 只有 60 题，且题型以 event-order 为主；需要扩量和增加 identity、boundary、count、state-change 等题型。
7. Agent 与 Direct 的计算预算不同；当前结果证明系统级收益，不等价于同 token/同图像预算下的纯算法公平比较。

## 12. 后续最有价值的实验

1. **扩量到 200 至 300 题。** 沿用冻结 selection、盲审和 immutable run 管线，提升台账消融的统计功效。
2. **Qwen trajectory SFT。** 用 GPT 成功 trace 和 Qwen 失败 trace 构造工具规划训练集，重点训练时间边界、覆盖、台账和终止。
3. **强制台账消融。** 对比 prompt 自愿调用、middleware 自动写入、关键节点强制回读三种机制。
4. **稳定 OCR 后做正交消融。** `Direct tools only`、`+ ledger`、`+ OCR`、`+ image sub-agent`、`full`，分别量化贡献。
5. **预算匹配实验。** 在相同图像数、token 和延迟预算下比较 Direct、无台账 Agent 和台账 Agent。
6. **可靠性指标。** 除 accuracy 外报告 completion rate、有效工具调用率、时间越界率、重复窗口率和每道正确题工具成本。

## 13. 关键结果路径

Benchmark 与标注：

- [`dataset_bundle/eval.jsonl`](annotations/videomme_long_finegrained_v1/dataset_bundle/eval.jsonl)
- [`dataset_bundle/build_manifest.json`](annotations/videomme_long_finegrained_v1/dataset_bundle/build_manifest.json)
- [`accepted_validation.json`](annotations/videomme_long_finegrained_v1/accepted_final/accepted_validation.json)
- [`annotation-strategy.zh-CN.md`](skills/annotate-long-video/references/annotation-strategy.zh-CN.md)

Direct 正式结果：

- `results/gpt56_sol_direct_frames{32,64,128}_20260805/`
- `results/gpt56_luna_direct_frames{32,64,128}_20260805/`
- `results/q35b_direct_frames{32,64,128}_20260805/`
- `results/q397b_direct_frames{32,64,128}_20260805/`
- `results/nex_n2_pro_rs_direct_frames{32,64,128}_fullres_20260807/`

Agent 与消融：

- `results/gpt56_sol_finegrained_alltools_ocr_20260807/`
- `results/gpt56_luna_finegrained_alltools_ocr_20260807/`
- `results/qwen35b_a3b_finegrained_alltools_ocr_20260806/`
- `results/qwen397b_a17b_finegrained_alltools_ocr_20260806/`
- `results/gpt56_sol_finegrained_alltools_ocr_noledger_20260810/`
- `results/gpt56_luna_finegrained_alltools_ocr_noledger_20260810/`

---

**最终结论：** 本项目已经完成了从数据、标注、方法、工具、评测到 trace 审计的完整研究闭环。当前最有说服力的结果是 GPT Agent 的绝对增益和台账的准确率/效率双收益；最有价值的负结果是 Qwen 无法自动获得相同收益，它把“agentic execution 能力”明确暴露为下一阶段可训练、可验证的核心问题。
