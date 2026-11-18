# 长视频细粒度 Benchmark 造题链路（简版）

> 历史记录：本文描述当时的题集与实验，不代表当前 Core310 的结果。当前 Query、GT 和版本哈希见 [Core310 发布说明](../benchmarks/annotations/core310/README.md)；旧题集可在 Git 历史 `8595c2a` 中查询。

本文说明 NexVideoAgent 如何从一批长视频构造可评测、可追溯的细粒度问答数据。完整执行规范由 annotate-long-video skill 定义；本文只介绍主要流程。

## 1. 目标

每道题应同时满足：

- 必须搜索较长时间轴，或组合多个分离时间窗，不能退化为普通单帧识别；
- 答案客观、结构化，单位和容差在评测前确定；
- 答案能从带时间戳的视觉证据独立重建；
- 视频来源、模型生成、证据、审核和最终合并过程都有路径与哈希记录；
- 模型生成的内容只算候选题，不能直接成为标准答案。

主要题型包括事件排序、跨窗口计数、身份跟踪、时间边界、状态或属性变化和稀疏 OCR。

## 2. 整体流程

    长视频源与元数据
      ↓
    冻结视频选择和视频哈希
      ↓
    均匀抽帧，生成全时间轴 Storyboard
      ↓
    模型生成逐 Storyboard 视觉观察并确定性压缩
      ↓
    模型生成候选问题、结构化答案和证据计划
      ↓
    抽取候选题对应的密集证据帧或证据区间
      ↓
    模型在看不到候选答案时进行第一次盲验
      ↓
    人工或 Codex 在看不到答案时进行视觉盲审
      ↓
    汇总 accepted、全量校验并构建评测 bundle

## 3. 各阶段

### 3.1 冻结视频源

从 Video-MME 等可用长视频源中，按 domain 和 sub-category 做确定性抽样。保存视频 ID、路径、时长、媒体信息、选择 seed 和完整视频 SHA256。

主要输出：

- selection.jsonl：本轮固定的视频列表；
- selection_run.json：输入、参数、配额和输出哈希。

完成后不在原目录修改选择结果；扩量时创建新的 run。

### 3.2 建立全视频视觉索引

对每个视频覆盖完整时间轴地抽帧。v1 默认按固定中点均匀抽取 72 帧；V2 把视频均分为 72 段，并在每段内部使用冻结 seed 进行可复现的随机抖动采样。两者均生成 6 张带时间戳的 overview sheet。V2 的造题 seed 与 Direct 评测 seed 必须隔离。模型对每张 sheet 生成可观察事实，随后由确定性脚本压缩为较短的时间轴摘要。

这一阶段用于降低长视频直接输入模型的成本，并为后续候选生成提供可定位的视觉线索。

### 3.3 生成候选题

模型依据缓存的时间轴观察生成：

- 自包含问题；
- 结构化答案；
- task_type；
- 为什么必须理解长视频；
- 建议检查的时间戳或时间区间。

候选必须避免复述源 benchmark 原题，也不能依赖标题、外部知识或主观解释。网络请求保存模型名、prompt 哈希、raw response 和失败记录，但不保存 API key。

### 3.4 抽取密集证据

根据候选题的时间计划回到原视频，抽取更密集的证据帧。每条证据记录时间区间、可观察描述、证据角色、图片路径和 SHA256。

不同题型有不同的证据要求：

- 事件排序：每个待排序事件都要有对应证据；
- 跨窗口计数：每个计数单元单独记录，并说明去重规则；
- 身份跟踪：至少两个分离的身份锚点；
- 时间边界：同时检查边界前后；
- 状态变化：同时提供变化前和变化后；
- 稀疏 OCR：提供文字清晰可读的帧，并尽量检查相邻帧。

### 3.5 双层盲审

第一层是模型盲验。模型只看到问题和证据，不看到草稿答案；即使重建正确，也只能标记为 model_verified。

第二层是人工或 Codex 视觉盲审。审核者只能查看 answer-free queue 和证据，必须先写下独立重建答案，再与隐藏答案比较。还需要检查相邻窗口中是否存在遗漏、重复计数、相似事件或相反证据。

如果盲审答案与隐藏答案不一致，候选直接拒绝并重新造题，不能在看到答案后修改审核结果。

### 3.6 汇总、校验与打包

从各轮 accepted 结果中按优先级汇总，要求每个视频严格达到预设题目配额，并保证问题 ID 和规范化问题全局唯一。

最终校验包括：

- 视频和证据文件存在，SHA256 匹配；
- 时间戳位于视频范围内；
- 题型、答案类型和证据角色合法；
- 盲审记录完整；
- 每视频配额、总题数和 domain 分布符合目标；
- 没有源题泄漏、API key 或不可发布的私有路径。

最终 bundle 通常包含：

    final_bundle/
    ├── accepted_annotations.jsonl   # 完整标注与审计字段
    ├── eval.jsonl                   # Direct 或 Agent 评测输入
    ├── accepted_validation.json     # 校验报告
    ├── assembly_run.json            # 汇总来源和哈希
    └── evidence/                    # 可选的证据图片

源视频本身不写入 bundle。发布权限不明确时，只发布 source ID、annotations 和必要 manifest，证据图片保留在内部。

## 4. accepted 的最低条件

一道题只有同时满足以下条件才能进入最终 benchmark：

1. 来源视频和证据哈希正确；
2. 问题确实需要长时间搜索或跨窗口组合；
3. 答案客观，类型、单位和容差明确；
4. 证据能够完整重建答案；
5. 模型盲验没有发现关键歧义；
6. 人工或 Codex 完成答案隐藏的视觉盲审；
7. 相邻负检查没有发现遗漏或矛盾；
8. accepted 阶段校验为 0 error、0 warning。

同一个模型生成答案后再次回答一致，不等于独立验证，不能据此直接 accepted。

## 5. 如何扩量

扩量时复用同一 skill 和 schema，但使用新的 immutable run：

1. 设定目标视频数、每视频 accepted 题数和各 domain 配额；
2. 排除已有视频，补选新视频；
3. 只对新增视频执行 Storyboard、候选生成、证据抽取和双层盲审；
4. 预先生成超过目标数量的候选，因为歧义题和证据不足题会被拒绝；
5. 将旧 accepted 作为高优先级来源，与新 accepted 重新汇总和校验；
6. 统计时只计算 accepted，不计算 generated 或 model_verified。

造题 skill 只在数据生产阶段需要。生成完成后的 eval.jsonl 是静态 benchmark，Direct 模型和 NexVideoAgent harness 都可以独立使用，不依赖 skill 运行。

## 6. 当前 108 题示例

当前自建集合包含 54 个视频、108 道 accepted 问题：

- 完整标注：annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/accepted_annotations.jsonl
- 评测输入：annotations/videomme_long_finegrained_balanced18_20260818/final_bundle_108/eval.jsonl
- 校验结果：108/108 通过，0 error、0 warning。

详细的脚本顺序和命令见 skills/annotate-long-video/SKILL.md；字段级要求见 skills/annotate-long-video/references/annotation-standard.md。
