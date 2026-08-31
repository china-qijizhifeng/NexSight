# 长视频细粒度问答标注策略

本文档说明如何从 Video-MME 或结构相近的长视频集合中，构建可追溯、可复现、可验证的细粒度问答 benchmark。它面向数据负责人、标注执行者、视觉审核者和评测工程师。

本文档是中文策略总览。实际执行入口见 [SKILL.md](../SKILL.md)，字段级规范见 [annotation-standard.md](annotation-standard.md)。如三者存在差异，以校验脚本、字段级规范和冻结 run 的 manifest 为准。

## 目录

1. 目标与适用边界
2. 核心原则
3. 标注对象的生命周期
4. 视频选择策略
5. 端到端标注流程
6. 题型设计
7. 证据设计
8. 双层盲审
9. 验收与拒绝
10. 数据结构
11. 可复现性
12. 目录与审计产物
13. 扩量方法
14. 隐私与发布边界
15. 当前 v1 结果
16. 执行检查表

## 1. 目标与适用边界

### 1.1 目标

每一道题都必须满足以下目标：

- 问题针对长视频中的细粒度视觉事实，而不是视频主题或摘要。
- 回答需要在未知时间位置搜索，或组合多个相隔较远的时间窗。
- 答案能够只依据带时间戳的视觉证据重新构造。
- 从源视频、候选生成、证据抽取、盲审到最终 bundle 都有稳定记录和哈希。
- 模型只能生成候选，不能自行决定 accepted。

每个入选视频应达到预先规定的 accepted 配额。当前 v1 使用严格的每视频 2 题，而不是平均每视频 2 题。

### 1.2 什么才算长视频题

视频时长很长，并不自动意味着问题具有长视频价值。至少满足以下一种条件才成立：

- 不预先给出位置，需要在长时间轴上搜索稀疏事件。
- 需要跨多个分离窗口计数、排序或比较状态。
- 需要在遮挡、切镜或长时间间隔后确认同一对象。
- 需要找到短暂出现的文字、数字或视觉属性。

如果把相关 10 秒片段直接交给模型后，问题退化为普通单帧识别，则必须说明“搜索未知位置”为什么仍是任务的一部分；否则应拒绝。

### 1.3 不纳入的题目

- 视频主题、类型、剧情概述或主旨总结。
- 单个普通画面即可回答的物体识别。
- 依赖外部常识而不是视频证据的题目。
- 只能依靠音频或字幕、无法视觉验证的题目。
- 主观判断、模糊程度词或没有稳定判定标准的题目。
- 复制或近似改写 Video-MME 原题的题目。
- 为了凑配额而扩大答案容差或放宽证据标准的题目。

## 2. 核心原则

1. **先冻结来源，再开始标注。** 选择列表、源数据哈希、视频哈希、抽样算法和 seed 必须先固定。
2. **证据优先。** 候选答案不是事实；只有能从证据独立重建的答案才有资格进入 accepted。
3. **模型只负责提出候选和辅助核验。** 同一模型前后两次回答一致，不构成独立真值。
4. **答案不可提前泄露给最终审核者。** Codex 或人工视觉审核只能读取 answer-free queue 和证据图片。
5. **先记录盲答案，再与隐藏答案比较。** 如果不一致，拒绝并替换，不允许看到差异后修改盲答案。
6. **拒绝优先于解释。** 证据不清、重复、时间边界不稳或身份不确定时，直接使用稳定原因码拒绝。
7. **完成 run 不原地修改。** 新一轮候选、替换或扩量使用新 run ID，并保留旧文件和旧哈希。
8. **最终按精确配额汇总。** 先按来源优先级选择，再全局重编号和复制证据，不能手工拼接 JSONL。
9. **不默认获得视频再分发权。** bundle 不携带源视频；证据帧对外发布也必须服从上游条款。

## 3. 标注对象的生命周期

一个候选只能沿以下状态前进：

~~~text
frozen source
  -> draft candidate
  -> candidate_valid
  -> model_verified
  -> blind visual review
       -> accepted
       -> rejected
~~~

各状态含义如下：

| 状态 | 含义 | 是否可进入最终集 |
|---|---|---:|
| draft candidate | 模型基于缓存观察生成的问题、答案和证据计划 | 否 |
| candidate_valid | schema、时间范围、哈希和题型规则通过 | 否 |
| model_verified | 模型在看不到草稿答案时，从密集证据重建成功 | 否 |
| accepted | 人工或 Codex 完成答案隐藏的视觉审核，且独立答案匹配 | 是 |
| rejected | 任一关键门槛失败，并记录原因和证据 | 否 |

<code>model_verified</code> 绝不能直接转换为 <code>accepted</code>。最终接受必须包含 reviewer type 为 <code>human</code> 或 <code>codex_visual</code> 的 supporting blind review。

## 4. 视频选择策略

### 4.1 输入范围

当前选择器只读取元数据中 <code>duration=long</code> 的 Video-MME 记录。相同 <code>video_id</code> 的原始题目只用于计算细粒度信号和后续泄漏检查，不作为新题模板。

### 4.2 确定性分层抽样

<code>select_videomme_long.py</code> 使用 <code>videomme-long-stratified-v1</code>：

1. 按 domain 的候选数量比例分配目标配额。
2. 在每个 domain 内按 sub-category 轮转，避免集中在单一子类。
3. 优先选择原始题型中包含 Counting、OCR、Temporal、Spatial、Attribute 等细粒度信号的视频。
4. 同分项目使用 seed 和 <code>video_id</code> 的 SHA-256 稳定排序。
5. 对实际视频执行 OpenCV probe，并默认计算完整视频 SHA-256。

输出包括：

- <code>selection.jsonl</code>：冻结的视频列表、路径、时长、媒体属性、原始题目元数据和视频哈希。
- <code>selection_run.json</code>：输入哈希、算法版本、seed、domain 配额、运行环境和选择结果哈希。

### 4.3 扩展已有集合的注意事项

如果目标是新建一个独立 N-video benchmark，可以在新目录中调整 <code>--count N</code>。

如果目标是扩展现有 v1，不能仅把 30 改成 100 并覆盖原目录。domain 配额变化后，新选择不保证包含原来的 30 个视频。正确做法是冻结旧 selection，排除旧 video ID 后补选新增视频，再生成新的合并 selection 和哈希。

## 5. 端到端标注流程

| 阶段 | 脚本 | 主要产物 | 必须通过的门槛 |
|---|---|---|---|
| 1. 冻结选择 | <code>select_videomme_long.py</code> | selection、selection manifest | 数量、视频可读性、源/视频哈希 |
| 2. 粗粒度时间轴 | <code>extract_storyboards.py</code> | timestamped overview sheets | 覆盖完整视频、索引可追踪 |
| 3. 视觉观察缓存 | <code>summarize_storyboards.py</code> | raw responses、summaries、failures | 每张 sheet 有独立缓存，可 resume |
| 4. 确定性压缩 | <code>compact_summaries.py</code> | compact summaries、manifest | 输入输出哈希固定，不再调用模型 |
| 5. 候选生成 | <code>generate_from_summaries.py</code> | candidates、raw responses、run manifest | 自包含问题、客观答案、跨窗依据 |
| 6. 合并与规范化 | <code>merge_candidate_runs.py</code>、<code>canonicalize_event_order.py</code> | canonical candidates | 去重、配额、事件标签规范化 |
| 7. 密集证据抽取 | <code>extract_candidate_evidence.py</code> | evidence sheets、evidence manifest | 时间窗合法、图片哈希正确 |
| 8. 候选校验 | <code>validate_annotations.py --stage candidate</code> | candidate validation report | 0 errors；warning 必须解释 |
| 9. 模型盲验 | <code>verify_candidates.py</code> | verified candidates、raw reviews | 独立答案匹配、无关键歧义 |
| 10. 视觉盲审 | <code>prepare_blind_review.py</code>、<code>record_blind_review.py</code> | answer-free queue、decision | 先重建答案，再比较隐藏答案 |
| 11. 应用审核 | <code>apply_blind_reviews.py</code> | accepted、rejected、review manifest | accepted 必须包含 supporting blind review |
| 12. 补缺替换 | 重复阶段 5 至 11 | immutable replacement rounds | 不复用已拒绝或近重复问题 |
| 13. 最终汇总 | <code>assemble_accepted_annotations.py</code> | unified accepted root、assembly manifest | 每视频严格达到配额，全局 ID 唯一 |
| 14. 最终验证 | <code>validate_annotations.py --stage accepted</code> | accepted validation report | 视频覆盖、配额、schema、证据和 reviewer 全通过 |
| 15. 构建 bundle | <code>build_dataset.py</code> | annotations、eval、sources、evidence、manifest | 输入 validation 哈希一致，不含源视频 |

v1 默认 storyboard 对每个视频按固定中点均匀抽取 72 帧，并渲染为 6 张 overview sheet。V2 使用可复现的分层随机抖动：把视频均分为 72 段，在每段内部按冻结 seed 抽取一帧，并保证 construction 与 Direct evaluation 使用不同 seed namespace。密集证据默认对每个证据区间抽取 16 帧，组成 4×4 拼图。采样方法、算法版本、seed、抖动边距和时间点必须进入 run manifest。

## 6. 题型设计

### 6.1 支持的题型

| task_type | 任务定义 | 核心证据要求 |
|---|---|---|
| <code>cross_window_count</code> | 跨窗口统计不同事件或对象 | 每个计数单元一个 <code>counted_event</code>，题目说明去重规则 |
| <code>temporal_boundary</code> | 定位首次、末次或状态切换 | 同时包含 <code>boundary_before</code> 和 <code>boundary_after</code> |
| <code>identity_tracking</code> | 跨遮挡、切镜或长间隔匹配对象 | 至少两个 <code>identity_anchor</code>，说明稳定视觉属性 |
| <code>event_order</code> | 排序三个及以上分离事件 | 每个事件一个 supporting 窗口，答案长度与事件数一致 |
| <code>state_change</code> | 比较远隔时间的状态变化 | 同时包含 <code>state_before</code> 和 <code>state_after</code> |
| <code>attribute_change</code> | 判断可见属性如何变化 | 同时包含 <code>state_before</code> 和 <code>state_after</code> |
| <code>sparse_ocr</code> | 读取短暂出现且影响答案的文字或数字 | 可读帧，并尽量包含相邻的消失/变化帧 |
| <code>spatial_relation</code> | 比较需要时间搜索的空间关系 | 支持关系判断的分离时间窗 |

### 6.2 推荐优先级

优先选择：

- 相隔较远、视觉上可明确区分的事件排序。
- 需要跨窗口去重的计数。
- 能用稳定衣着、号码、颜色、形状或位置关系支撑的身份跟踪。
- 短暂出现、清晰可读且不能由字幕代替的 OCR。
- 有明确前后状态、且不存在中间反复切换的状态变化。

### 6.3 event_order 的特殊处理

事件排序题至少包含 3 个事件。规范化脚本把事件描述确定性映射为打乱后的标签，问题只展示非时间顺序的标签列表，答案保存标签的真实时间顺序。

审核者必须从证据重建标签顺序，不能利用 evidence 数组顺序、草稿答案或模型 review。如果重建顺序与隐藏答案不一致，即使隐藏答案看起来“也有道理”，仍拒绝候选。

## 7. 证据设计

### 7.1 通用要求

- 每个区间尽量窄，默认不超过 30 秒。
- start/end 必须位于视频时长范围内。
- description 只写可直接观察的事实，不写模型推理过程。
- 每张证据图片都记录相对路径和 SHA-256。
- 跨窗口任务至少包含两个分离区间。
- 证据中心时间的总跨度必须支撑声明的长视频要求。

### 7.2 证据角色

| role | 用途 |
|---|---|
| <code>supporting</code> | 一般视觉事实或 event_order 的单个事件 |
| <code>counted_event</code> | cross-window count 的一个计数单元 |
| <code>identity_anchor</code> | 身份跟踪的稳定锚点 |
| <code>boundary_before</code> | 时间边界前的相邻负/旧状态 |
| <code>boundary_after</code> | 时间边界后的相邻正/新状态 |
| <code>state_before</code> | 状态变化前 |
| <code>state_after</code> | 状态变化后 |

### 7.3 相邻负检查

只看到目标帧不够。审核者还要检查：

- 边界附近是否更早或更晚出现同一事件。
- 计数事件是否是 replay、同一对象重复出现或摄像机切回。
- 排序事件是否存在视觉相似的重复场景。
- OCR 是否跨多个画面出现不同值。
- 状态变化是否在中间反复切换。

支持性审核必须明确记录 <code>adjacent_negative_check=true</code>。

## 8. 双层盲审

### 8.1 第一层：模型盲验

<code>verify_candidates.py</code> 只向模型提供问题和密集证据，不提供草稿答案或生成理由。模型需返回：

- reconstructed answer；
- verdict；
- ambiguities；
- missing checks；
- long-video requirement 是否成立。

该阶段通过后只设置 <code>model_verified</code>。模型 agreement 不能替代最终视觉审核。

### 8.2 第二层：人工或 Codex 视觉盲审

1. 使用 <code>prepare_blind_review.py</code> 生成 answer-free queue。
2. 只读取 queue 中的问题、时间窗、证据路径和证据图片。
3. 不打开 candidate JSON、verified candidate 或 model raw review。
4. 独立重建答案，并完成相邻负检查和长视频检查。
5. 使用 <code>record_blind_review.py</code> 先写入 decision。
6. 使用 <code>apply_blind_reviews.py</code> 与隐藏答案比较并应用结果。

如果独立答案不匹配，不能修改 decision 去迎合草稿答案。正确动作是把原始重建保留下来，记录 <code>evidence_mismatch</code>，然后生成新候选。

## 9. 验收与拒绝

### 9.1 accepted 的必要条件

以下条件必须全部成立：

1. 视频 SHA-256 与冻结 selection 一致。
2. 问题不复制或近似改写源 benchmark 原题。
3. 答案能够只依赖列出的证据重建。
4. 证据时间合法，文件存在，图片哈希匹配。
5. 题型所需 evidence role 完整。
6. long-video requirement 合法且有充分时间跨度。
7. 答案类型、单位和容差在审核前固定。
8. 模型盲验通过。
9. 人工或 Codex 的答案隐藏视觉审核通过。
10. 相邻负检查和长视频检查均为 true。
11. verification status 为 <code>accepted</code>，且没有未解决备注。

### 9.2 稳定拒绝原因

| reason_code | 含义 |
|---|---|
| <code>not_long_required</code> | 不需要长时间搜索或跨窗组合 |
| <code>single_frame_trivial</code> | 普通单帧即可回答 |
| <code>ambiguous_answer</code> | 多个答案均可能成立 |
| <code>insufficient_evidence</code> | 证据缺失、不可读或不能支持全部答案 |
| <code>outside_knowledge</code> | 依赖视频外知识 |
| <code>audio_only</code> | 无法视觉验证 |
| <code>source_duplicate</code> | 与源题或已有题近重复 |
| <code>evidence_mismatch</code> | 盲重建与隐藏答案不一致 |
| <code>video_failure</code> | 视频不可读、损坏或媒体信息异常 |

拒绝记录与 accepted 同样属于审计资产，不应删除。

## 10. 数据结构

完整 JSON schema 见 [annotation-standard.md](annotation-standard.md)。核心字段如下：

| 字段 | 作用 |
|---|---|
| <code>annotation_id</code> | 最终全局 ID，格式为 <code>vmmfg_&lt;video_id&gt;_&lt;nn&gt;</code> |
| <code>video_id</code>、<code>video_sha256</code> | 绑定冻结源视频 |
| <code>task_type</code> | 主任务类型 |
| <code>question</code>、<code>answer</code> | 自包含问题和结构化答案 |
| <code>evidence</code> | 时间窗、角色、可见事实、文件路径和图片哈希 |
| <code>long_video_requirement</code> | 为什么必须搜索长视频或组合远隔窗口 |
| <code>provenance</code> | 选择、prompt、模型、raw response 和汇总来源 |
| <code>verification</code> | 状态、审核者、盲答案、判定、时间和备注 |

允许的答案类型为 integer、timestamp、duration、short_text、ordered_list 和 boolean。所有时间统一使用秒。

## 11. 可复现性

### 11.1 确定性部分

在输入文件和参数不变时，以下阶段应得到相同哈希：

- 视频选择与排序。
- storyboard 时间点和布局。
- summary 的确定性压缩。
- event_order 标签规范化。
- 证据抽取时间窗和图片。
- accepted 来源优先级选择、全局重编号和证据复制。
- validation report 和 bundle 文件内容。

### 11.2 模型非确定性部分

重新请求远程模型时，候选文本和盲验回复不保证逐 token 一致。可复现性通过以下方式实现：

- 保存每项 raw response。
- 保存 prompt version、prompt SHA-256 和 request SHA-256。
- 使用 per-item cache 和 <code>--resume</code>。
- 保存失败项和重试记录。
- 固定模型名和 reasoning effort。

因此，现有 run 可以从缓存和审计产物精确恢复；完全重新调用模型时，能够复现流程和门槛，但不承诺生成文本逐字相同。

### 11.3 凭据与运行目录

网络脚本只从进程环境读取：

- <code>ANNOTATION_API_KEY</code>
- <code>ANNOTATION_BASE_URL</code>
- <code>ANNOTATION_MODEL</code>

manifest 只记录模型、接口类型和 reasoning effort，不记录 key 或 Authorization header。每次新实验使用新的 immutable run 目录。

## 12. 目录与审计产物

典型目录如下：

~~~text
videomme_long_finegrained_vN/
├── selection.jsonl
├── selection_run.json
├── storyboards/
│   ├── <video_id>/overview_*.jpg
│   └── storyboard_run.json
├── model_runs/
│   ├── sheet_summaries/
│   └── candidates_<run_id>/
├── replacement_rounds/
│   └── round_<nn>/
├── blind_visual_review_<run_id>/
├── reviewed_<run_id>/
├── accepted_final/
│   ├── accepted_annotations.jsonl
│   ├── artifacts/
│   ├── assembly_run.json
│   └── accepted_validation.json
└── dataset_bundle/
    ├── annotations.jsonl
    ├── eval.jsonl
    ├── sources.json
    ├── evidence/
    └── build_manifest.json
~~~

关键 manifest 必须能回答：输入是什么、运行参数是什么、脚本版本是什么、输出在哪里、输出哈希是什么、失败了哪些项目。

## 13. 扩量方法

### 13.1 新建独立的大规模集合

1. 新建 run 目录，例如 <code>videomme_long_finegrained_v2</code>。
2. 设置目标视频数 N 和严格的每视频题数 K。
3. 使用新的稳定 seed 或明确复用旧 seed。
4. 完整执行选择、storyboard、summary、候选、证据和双层盲审。
5. 准备超过最低配额的候选池，因为部分候选一定会被拒绝。
6. 只从 accepted runs 汇总，最终要求总数严格等于 N×K。

### 13.2 在当前 v1 上追加

1. 保留当前 30 个 selection records 和 60 条 accepted records。
2. 从候选源中排除已有 30 个 video ID。
3. 只对新增视频运行昂贵的 storyboard、summary 和审核阶段。
4. 将旧 accepted source 置于最高优先级，新 accepted source 用于补充新视频。
5. 重新生成 annotation ID、accepted validation 和 bundle manifest。

### 13.3 扩量时的工程约束

- 网络调用使用 per-item cache、<code>--resume</code> 和稳定 run ID。
- 代理不稳定时保持低并发；失败重试不能覆盖已成功缓存。
- 先小批量验证 prompt 和证据质量，再扩大到全部视频。
- 统计目标使用 accepted 数量，不使用 generated 或 model_verified 数量。
- 每轮 replacement 都累积规避旧问题，防止近重复。
- 视觉盲审是主要质量与人力瓶颈，不能因规模扩大而取消。

## 14. 隐私与发布边界

- 当前替代 benchmark 使用 Video-MME long videos，不使用不可泄露的交通视频。
- 最终 bundle 不包含源视频文件；<code>sources.json</code> 只记录 source ID、视频哈希、大小、时长和类别。
- evidence 图片仍是源视频的派生内容。对外发布前必须确认 Video-MME 和原始视频的使用条款。
- 如果再分发权限不明确，对外只发布 source IDs、annotations 和必要 manifest，证据图片保留在内部。
- 不把本地绝对视频路径、API key、Authorization header 或私有 endpoint 凭据写入可发布文件。
- 对外发布前扫描 bundle，确认没有 <code>.mp4</code>、交通视频路径或敏感凭据。

## 15. 当前 v1 结果

当前审计 run 位于 <code>benchmarks/annotations/videomme_long_finegrained_v1/</code>。

### 15.1 数据规模

| 指标 | 结果 |
|---|---:|
| 视频数 | 30 |
| 总时长 | 20.9838 小时 |
| domain 数 | 6 |
| accepted 题目数 | 60 |
| 每视频题目数 | 严格 2 |
| accepted evidence artifacts | 234 |
| bundle 去重证据文件 | 227 |
| accepted validation | 0 errors，0 warnings |

domain 分布：

| domain | 视频数 |
|---|---:|
| Artistic Performance | 4 |
| Film & Television | 4 |
| Knowledge | 9 |
| Life Record | 7 |
| Multilingual | 1 |
| Sports Competition | 5 |

题型分布：

| task_type | 数量 |
|---|---:|
| event_order | 51 |
| sparse_ocr | 8 |
| identity_tracking | 1 |

### 15.2 审核与汇总

- 第一轮视觉审核：47 accepted，13 rejected。
- replacement round 3：16 accepted，3 rejected；最终按配额选用其中 12 条。
- 视频 764 的最终替代轮：1 accepted。
- 最终来源优先级为 47 + 12 + 1，共 60 条。

### 15.3 固定哈希

| 对象 | SHA-256 |
|---|---|
| frozen selection | <code>165f26f0392bc5359a8fb0275d25e58fa7cfc4c3350211c5a0ab2f1893df644f</code> |
| accepted annotations | <code>dd9223157f75fbf75acc4dc294ef7043c01d3f8cf675c63c0b61215595acdfe3</code> |
| bundle annotations.jsonl | <code>b9482b13a767b8b04e8fdaaf54c9862fbea3f0a6663c37f4f3b9764a660fd9c1</code> |
| bundle eval.jsonl | <code>628065752be8e87897f6cdf7c6fd62e1011ea06647f89e95ae03f36db7d48137</code> |

审计入口：

- [selection_run.json](../../../annotations/videomme_long_finegrained_v1/selection_run.json)
- [assembly_run.json](../../../annotations/videomme_long_finegrained_v1/accepted_final/assembly_run.json)
- [accepted_validation.json](../../../annotations/videomme_long_finegrained_v1/accepted_final/accepted_validation.json)
- [build_manifest.json](../../../annotations/videomme_long_finegrained_v1/dataset_bundle/build_manifest.json)

## 16. 执行检查表

### 运行前

- [ ] 确认输入 JSONL 和源视频均可读。
- [ ] 新建 immutable run 目录。
- [ ] 明确视频数 N、每视频 accepted 配额 K 和 seed。
- [ ] 确认不会选入不可发布的私有交通视频。
- [ ] 仅在进程环境设置模型凭据。

### 候选与证据阶段

- [ ] selection 和视频哈希已经冻结。
- [ ] storyboard 覆盖完整时间轴。
- [ ] raw model responses、failures 和 cache 均保留。
- [ ] 每题声明 long-video requirement。
- [ ] evidence role 满足对应题型。
- [ ] candidate validation 没有 error。

### 盲审阶段

- [ ] 最终审核者没有打开 candidate answer。
- [ ] queue 明确声明不含 answer 和 model review 字段。
- [ ] reconstructed answer 在隐藏答案比较前已经写入。
- [ ] 完成相邻负检查和长视频检查。
- [ ] 不一致项保留原始重建并拒绝，不事后改答案。

### 汇总与发布前

- [ ] 每个视频严格 K 条，合计严格 N×K。
- [ ] annotation ID 和 normalized question 全局唯一。
- [ ] 所有 evidence 文件存在且哈希匹配。
- [ ] accepted validation 为 true，error 和 warning 都为 0。
- [ ] build manifest 与输入 annotations、validation report 哈希一致。
- [ ] bundle 不包含源视频、敏感路径或凭据。
- [ ] 已确认上游数据和证据帧的发布条款。
