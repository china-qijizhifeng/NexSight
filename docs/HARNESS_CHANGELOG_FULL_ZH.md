# NexVideoAgent Harness 完整修改说明

更新时间：2026-08-21

## 1. 文档范围

本文以 2026-08-19 之前依赖长 system prompt、模型自愿调用 ledger、允许大量
`watch_clip` 且只在整题结束后保存 trace 的旧 Agent Harness 为基线，整理到当前
GPT-5.6-Sol xhigh Harness 为止的全部相关改动。

纳入范围：

- 主 Agent 和图像子 Agent 的运行时控制；
- 工具路由、缓存、错误恢复和路径权限；
- 视频帧、图片及 trace 的存储；
- OCR timeline 的搜索与返回策略；
- evaluator 的判分、断点续跑和实验台账；
- NexAU 核心消息、日志和 OpenAI Responses 接口兼容；
- OCR 服务部署、预检和正式运行脚本。

不纳入范围：

- benchmark 造题、盲审和题目均衡策略；
- direct 均匀抽帧 runner 的模型效果；
- SFT 数据转换和训练配方。

这些模块与 Harness 共用部分审计规范，但不是本次 Agent Harness 改造本身。

## 2. 一句话结论

旧 Harness 的主要问题是“流程约束写在 prompt 中、是否执行取决于模型”；当前
Harness 把关键约束下沉为运行时状态机，并把图片、证据、错误、预算和 trace 变成
可审计的系统状态。模型仍决定如何理解视频，但不再能任意绕开路径、无限重复工具、
把 Base64 写进 trace，或者在没有答案时静默结束。

## 3. 前后对照总表

| 维度 | 旧 Harness | 当前 Harness |
|---|---|---|
| 工作流约束 | 主要依靠 system prompt | Middleware 状态机在运行时执行 |
| 证据台账 | 依赖模型自愿 `ledger_add/read` | Harness 自动维护客观 evidence index |
| 首次全局观察 | 模型自行决定 | 首次强制 metadata；event-order 首次 glance 至少 32 帧 |
| 工具次数 | 统一 100 iterations，缺少分项限制 | 模型、总工具、watch、子 Agent、墙钟分别设硬预算 |
| 收敛 | 模型可能持续重复观察 | 饱和检测 + termination guard + 强制 finalization |
| 重复调用 | 相同/重叠调用可反复执行 | 完全相同的视觉调用按题内缓存 |
| 工具失败 | 模型自行理解字符串错误 | 结构化错误码、幂等重试、副作用工具不重试 |
| 输出路径 | 模型可指定任意绝对路径 | 重写到 run/question 受控目录 |
| shell 旁路 | 可用 bash/OpenCV 自建抽帧拼图 | 正式 GPT 配置移除 shell、写入、glob、Web 旁路 |
| 图片持久化 | history/raw/trace 可能含内联 Base64 | 请求时临时传图片，持久化仅保留路径和 SHA256 |
| 图片去重 | 同一图片可能重复保存 | 内容寻址 ArtifactStore，按 SHA256 去重 |
| 上下文清理 | 清理旧图片后只剩 `[history image]` | 清理像素但保留可回放 artifact 引用 |
| OCR timeline | 稀疏采样也可能顺序解码整段视频 | 远距离帧直接 seek，近邻帧才顺序解码 |
| OCR 文本匹配 | 单 OCR 框匹配，拆行文字易漏 | 最多拼接 4 个相邻文本框 |
| OCR 返回量 | 大量命中直接进入 Agent 上下文 | 连续命中压缩成最多 16 个代表帧，完整数据落 JSON |
| JSON 明细读取 | 模型可能整文件读入上下文 | 当前题 artifact JSON 默认最多 200 行 |
| 失败恢复 | 整题结束后才写 raw/trace | 每次模型/工具事件原子更新 partial checkpoint |
| 续跑 | 手工重启，错误答案可能占位 | `--resume` + 跳过执行错误 + until-complete wrapper |
| 判分 | 可依赖外部 Judge，可能引入波动 | 支持题目 `answer_spec` 的确定性判分 |
| trace 清洗 | 无明确质量分层 | trainable / quarantined / failed，默认不物理删除 |
| 并发 | 常用 5–10 并发，易叠加限流 | 正式 Agent 默认单并发，按服务能力再扩大 |

## 4. 运行时控制状态机

### 4.1 每题状态隔离

新增 `HarnessControlMiddleware`，为每个实际 Agent 实例维护独立状态：

- run 和 question 标识；
- 模型、工具、`watch_clip`、子 Agent 调用计数；
- 视频时长和已观察时间范围；
- 已成功证据索引；
- 工具缓存和失败统计；
- 连续无新增证据次数；
- finalization 原因和 partial checkpoint 位置。

状态在 `before_agent` 初始化、`after_agent` 清理，不在题目之间泄漏。并行任务也不
共享同一个 evidence ledger。

### 4.2 首次工具路由

旧版本只在 prompt 中建议先了解视频。当前版本在模型第一次调用时强制路由
`get_video_metadata`，获得时长、FPS 和帧数后再恢复自动工具选择。这样 timeline
预算可在真实工具执行前按视频长度计算。

### 4.3 自动 evidence index

当前 GPT 配置不再把 ledger 工具暴露给模型。Harness 从真实成功工具输出中抽取：

- 工具名和调用参数；
- 时间点或时间区间；
- 帧时间戳；
- artifact 路径、SHA256 和 artifact id；
- 成功/失败和证据是否有效。

这解决了旧 trace 中 Qwen3.5-35B 有 37/60 题未调用 `ledger_add`、29/60 未调用
`ledger_read` 的问题。当前 evidence index 是系统自动状态，不依赖模型“愿不愿意
记账”。

### 4.4 精简进度注入

每轮模型调用前，Harness 注入一份短进度，而不是重复完整历史：

- 已用/剩余模型和工具预算；
- 最近有效证据；
- 当前覆盖范围；
- 连续无新增证据次数；
- 下一步是继续定位、局部复核还是立即作答。

上一轮进度提示会被移除，避免同类系统文字在上下文中累积。

### 4.5 硬预算

正式 108 题脚本默认值：

| 预算 | 默认值 |
|---|---:|
| 主 Agent 模型调用 | 10 |
| 总工具调用 | 24 |
| `watch_clip` | 12 |
| 图像子 Agent | 1 |
| 单题墙钟时间 | 1200 秒 |
| 连续无新增证据 | 4 次 |
| event-order 首次 glance | 32 帧 |
| 单次 timeline 上限 | 720 帧 |
| 当前题 scratch JSON 读取 | 200 行 |

达到任一预算后：

1. 标记 `finalization_required` 和具体原因；
2. 下一次模型调用隐藏全部工具；
3. 设置 `tool_choice=none`；
4. 注入“基于已有证据立即输出 `<answer>`”；
5. 已越界的并发工具调用直接返回 `BUDGET_EXHAUSTED`，不执行真实工具。

### 4.6 termination guard

如果模型准备结束但没有非空 `<answer>`，或者从未成功观察视频，Harness 会拒绝
静默终止并要求继续。它有独立次数上限，达到上限后仍会强制作答，避免 guard 自己
形成死循环。

### 4.7 题型自适应路由

- `event_order`：首次 `glance_video` 少于 32 帧时自动扩展到 32 张均匀帧；
  其他题型不改写。
- `sparse_ocr`：成功 `save_frame` 后，如果尚未进行单帧 OCR，下一轮强制一次
  `run_ocr_model`，成功后恢复自动选择。
- 文字任务：全局 OCR 只用于定位，最终答案应使用保存帧和单帧 OCR 复核。
- first-occurrence：提示模型在确认首次出现前检查前置窗口。

这些是最小的题型约束，尚未实现一个可学习的完整 planner。

## 5. 工具调用治理

### 5.1 完全相同调用缓存

缓存键由工具名和规范化后的全部参数组成。只有参数完全相同的视觉读取调用才复用，
避免错误地把相邻但不同区间当成同一证据。缓存是 question-scoped，不跨题共享。

### 5.2 结构化失败契约

工具异常和工具返回的失败对象统一分类为：

- `TIMEOUT`；
- `RATE_LIMITED`；
- `SERVICE_UNAVAILABLE`；
- `CONNECTION_ERROR`；
- `INVALID_ARGUMENT`；
- `POLICY_BLOCKED`；
- `BUDGET_EXHAUSTED`；
- 其他不可重试错误。

返回对象包含 `success`、`error_code`、`retryable` 和
`suggested_action`。失败输出不会进入有效 evidence index。

### 5.3 有限重试

- 只对幂等读取类工具重试 429、503、timeout 和典型 SSE/连接中断；
- 默认最多重试 2 次，退避 0.5 秒；
- `save_frame`、文件写入和 ledger 写入等有副作用工具不自动重试；
- OpenAI SDK 的 `max_retries=0` 现在会被真实传递，不再因 Python falsy 判断退回
  SDK 默认重试。

### 5.4 输出路径重写

`save_frame`、OCR timeline 和 detection timeline 的模型指定路径会被重写到：

```text
artifact_root/runs/<run_name>/<question_id>/frames/
artifact_root/runs/<run_name>/<question_id>/tool_outputs/
```

模型提供的 `/tmp`、用户目录或其他绝对路径不会在 benchmark Harness 中生效。

### 5.5 受控读取和最小权限

正式 GPT 主 Agent 仅保留：

- `get_video_metadata`；
- `glance_video`；
- `watch_clip`；
- `save_frame`；
- 受控 `file_read`、`grep`、`ls`；
- 图像子 Agent；
- 当前 OCR MCP 的 `run_ocr_model`、`run_video_ocr_timeline`。

`file_read/grep/ls` 只能访问当前 run/question 的 artifact 目录；越界返回
`POLICY_BLOCKED`。对其中的 JSON，`file_read` 默认最多返回 200 行，模型应先
`grep` 再小范围读取。

### 5.6 移除旁路

旧 bad case 中模型会用 bash 编写 OpenCV 脚本，以固定间隔生成 contact sheet，从而
绕过帧数、画质、路径和 trace 规则。当前 GPT benchmark 配置移除了：

- shell/bash；
- 通用写入和编辑；
- glob；
- Web 工具。

system prompt 也明确禁止临时代码重建抽帧、拼图、OCR 或其他视觉逻辑。

注意：代码仓库里仍有 detection、ReID、depth、flow 等实现，但当前
`matchcompact` OCR 服务只加载 OCR，当前分层实验并没有把这些能力暴露给模型。
不能把“仓库存在实现”写成“本次实验已使用全部视觉专家”。

## 6. 图片和 ArtifactStore

### 6.1 传输与持久化分离

OpenAI 兼容多模态接口当前仍需在单次请求中临时传递图片编码；这只存在于进程内的
请求对象。持久化时绝不把 data URI 或 Base64 写入实验文件。

`glance_video`、`watch_clip` 和图像子 Agent 生成的 JPEG bytes 只生成一次：

1. 当前模型请求使用相同 bytes；
2. 同时直接写 ArtifactStore；
3. trace 只保存引用，不从 trace 再解码图片。

### 6.2 内容寻址和去重

对象目录：

```text
artifact_root/objects/sha256/<前两位>/<sha256>.jpg
```

同一 JPEG 只保存一份。每次观察另外写入 run manifest，保留：

- run/question；
- 视频；
- 工具名；
- 时间戳和帧号；
- SHA256；
- 可回放路径。

### 6.3 消息协议中的 artifact 引用

NexAU `ImageBlock` 新增 `artifact_ref`。图片块可以在当前请求里同时携带临时
`base64/url` 和持久引用；历史清理后也允许只剩 `artifact_ref`。

标准持久化格式：

```json
{
  "type": "image_ref",
  "artifact_id": "sha256:...",
  "path": "objects/sha256/ab/....jpg",
  "sha256": "...",
  "status": "available",
  "timestamp_sec": 314.2,
  "frame_index": 9426,
  "tool_name": "watch_clip"
}
```

### 6.4 历史图片清理

`HistoryImageCleanupMiddleware` 仍只保留最近的像素轮次以控制上下文，但现在：

- 清除旧图片 bytes/data URI；
- 在 message metadata 中合并并保留 `artifact_refs`；
- 后续 trace、viewer 和训练数据清洗仍能定位原始图片。

### 6.5 递归 trace 清洗

`sanitize_trace_payload` 对任意嵌套字典、列表和消息对象执行：

- 移除 `data:image/...;base64,...`；
- 移除 bytes 和常见二进制字段；
- 有 artifact 时转成 `image_ref`；
- 不解码、不复制图片；
- 保留 bool、整数、浮点和 null 的原始 JSON 类型。

`raw.jsonl`、`traces.jsonl`、partial checkpoint 和 run log 都应用同一安全口径。

### 6.6 回放工具

`trace_viewer.py` 可从 `artifact_root` 和 trace 中的路径恢复图片，展示消息顺序、
工具统计和判分。trace 本身不包含大图片，因此查看器是按需读取文件。

## 7. OCR timeline 改造

### 7.1 单次工作量上限

Harness 在 metadata 后根据视频时长估算 timeline 帧数，必要时下调
`sampling_fps`。正式默认上限 720 帧；当前约 56 分钟的视频在 0.2 FPS 下不超过
该上限，因此保持既有对照口径。smoke 可显式降到 240 帧，但正式实验不会自动套用
smoke 参数。

### 7.2 稀疏 seek

旧实现即使只需要 240 个离散目标帧，也可能从头顺序解码中间所有原始帧。现在：

- 目标帧与当前位置相距超过约 2 秒时直接 seek；
- 近邻目标帧才顺序 decode；
- 不降低保存帧画质。

在同一 56 分钟、101443 帧视频上，50 个稀疏位置的确定性读取测试全部成功，耗时
2.812 秒。

### 7.3 拆行文字匹配

`plate_hint` 不再只匹配单个 OCR box，而是最多拼接 4 个相邻文本框。这样
`CAMBODIA'S GOT` 与下一框 `TALENT` 能被识别为同一目标短语。

### 7.4 命中压缩

连续命中按 30 秒区间聚类，返回 Agent 的高信息代表帧最多 16 个；所有原始命中、
文字框、时间戳和采样参数仍保存到受控 JSON。压缩只减少上下文，不删除可回放证据。

### 7.5 OCR 服务生命周期

新增可靠 OCR MCP 提交和启动链路：

- 启动前检查 Python、PaddleOCR cache 和 device 配置；
- job name 使用 UTC 时间戳，避免旧任务占名；
- endpoint 写入固定 env 文件；
- 正式运行前检查 `/health`；
- 发现 `run_ocr_model` 和 `run_video_ocr_timeline`；
- 使用已知图片执行单图 OCR smoke；
- 健康服务可复用，失效时才重新部署。

## 8. 图像子 Agent

图像子 Agent 的修改：

- 最大迭代从 20 降到 8；
- 额外设置 6 次模型、8 次工具和 600 秒墙钟预算；
- 主 Agent 最多调用一次子 Agent；
- 调用必须提供具体 `image_path`；
- 没有路径时返回明确输入错误，不再“请上传图片”后让主 Agent靠粗粒度观察继续；
- 移除冗余通用 `file_read`，crop/zoom/highlight/compare 直接接收路径；
- 产生的新图也写入同一个 ArtifactStore。

## 9. Evaluator、trace 和恢复

### 9.1 输出文件

每次正式运行保存：

- `preds.jsonl`：答案、标准答案和判分；
- `raw.jsonl`：清洗后的消息历史、证据索引、trace 质量；
- `traces.jsonl`：清洗后的 tracer spans；
- `summary.json`：最终汇总；
- `experiment_log.jsonl`：多次实验的简要台账；
- `partial_traces/<qid>/attempt_XXX.json`：崩溃可恢复 checkpoint；
- `run.log`：已脱敏运行日志。

### 9.2 partial checkpoint

Harness 在下列事件原子写 checkpoint：

- 模型调用开始/结束；
- 工具调用开始/结束；
- 缓存命中；
- 自动重试；
- 工具失败；
- 路径/预算拦截；
- Agent 结束。

外层 timeout、作业回收或 Ctrl-C 后，已完成事件仍保留。它无法恢复正在进行中的单次
远端模型请求内部状态。

### 9.3 Agent 级重试和续跑

- evaluator 对 `agent.run` 异常执行有限重试；
- `--skip_agent_errors` 不把执行失败占位写成“已完成题”；
- `run_eval_until_complete.py` 读取 benchmark qid 和 `preds.jsonl`，只 resume 缺题；
- 正式脚本最多 12 轮，并在轮间等待 15 秒。

### 9.4 确定性判分

当题目包含 `answer_spec` 时，可关闭外部 Judge，按题目声明执行：

- 有序标签列表严格匹配；
- 计数列表严格匹配；
- 文本归一化匹配；
- 整数、布尔和带容差时间匹配。

正式脚本新增 `NO_JUDGE=1` 开关。当前仍有一个已知边界：
`Mount Erebus` 与 `MT. EREBUS` 会被自动判错，需要补充缩写等价归一化或保留
人工复核列。

### 9.5 trace 质量分层

`trace_quality.status`：

- `trainable`：答案正确、trace 完整、证据引用可回放；
- `quarantined`：答案错误、证据不足或路径不可回放；
- `failed`：Agent 执行失败。

当前只分级，不自动物理删除。共享 SHA256 对象可能被多条 trace 引用，垃圾回收必须
依据 manifest 引用关系，不能按单条坏 trace 直接删图片。

## 10. NexAU 核心兼容修改

### 10.1 OpenAI Responses reasoning

共享配置中的 `reasoning_effort=xhigh` 现在会映射为 Responses API 的：

```json
{"reasoning": {"effort": "xhigh"}}
```

不会把 Chat Completions 风格的字段原样发送给 Responses 端点。

### 10.2 客户端零值参数

`timeout=0` 和 `max_retries=0` 现在按“显式配置”传给 SDK，不再因 falsy 判断被
忽略。正式 Agent 使用 `llm_client_max_retries=0`，让重试由 evaluator/Harness
统一控制，避免多层重试相乘。

### 10.3 日志脱敏

`LoggingMiddleware` 和 Executor 的工具预览共用递归媒体脱敏：

- data URI 替换为占位符；
- bytes 和 Base64 字段不打印；
- 存在 artifact_ref 时只打印引用；
- 标量类型不字符串化；
- API key 和 Authorization header 不进入实验产物。

## 11. 正式配置和运行入口

主配置：

```text
examples/video_understanding_agent/
video_understanding_agent_gpt56_finegrained_alltools_ocr_noledger_xhigh.yaml
```

图像子 Agent：

```text
examples/think_with_image_agent/
think_with_image_agent_gpt56_thinking_true_xhigh_no_tracer.yaml
```

正式启动脚本：

```text
examples/video_understanding_agent/run_gpt56_sol_new_harness_108.sh
```

运行前预检：

```text
examples/video_understanding_agent/validate_alltools_agent.py
```

当前固定 artifact root：

```text
/path/to/nexsight_artifacts
```

## 12. 文件级改动索引

| 文件 | 作用 |
|---|---|
| `harness_control_middleware.py` | 状态机、预算、缓存、重试、证据、路径、finalize、checkpoint |
| `artifact_store.py` | SHA256 内容寻址对象和 run manifest |
| `trace_artifacts.py` | trace 清洗、image_ref、证据索引和质量分层 |
| `trace_viewer.py` | 基于路径的 trace 回放 |
| `eval_traffic_open_qa.py` | Harness 接入、answer_spec、raw/trace/summary、重试和 partial trace |
| `run_eval_until_complete.py` | 按缺失 qid 循环 resume |
| `run_gpt56_sol_new_harness_108.sh` | 正式默认预算、OCR 预检、运行参数 |
| `validate_alltools_agent.py` | 本地工具、子 Agent、MCP health/tool/OCR smoke 预检 |
| `video_tools.py` | 视频帧一次编码、ArtifactStore 引用 |
| `history_image_cleanup_middleware.py` | 清像素、保留 artifact refs |
| `system-prompt.finegrained-alltools-no-ledger.md` | 新搜索流程和旁路禁令 |
| `vision_mcp_server.py` | OCR 稀疏 seek、拆框匹配和命中压缩 |
| `run_reliable_ocr_mcp.sh` 等 | OCR job 提交、健康检查和 endpoint 管理 |
| `think_with_image_agent/...yaml` | 子 Agent 工具表和预算 |
| `think_with_image_agent/visual_tools.py` | 子 Agent 生成图路径化 |
| `nexau/core/messages.py` | `ImageBlock.artifact_ref` |
| `nexau/.../hooks.py` | LoggingMiddleware 媒体脱敏 |
| `nexau/.../executor.py` | Executor 工具输出脱敏 |
| `nexau/.../llm_config.py` | 保留 timeout/max_retries 的显式零值 |
| `nexau/.../llm_caller.py` | Responses API reasoning 参数映射 |
| `test_harness_control_middleware.py` | 状态机和工具策略回归 |
| `test_artifact_trace_pipeline.py` | 去重、清洗、引用和质量分层回归 |
| `tests/unit/test_hooks.py` 等 | NexAU 日志、零值和 reasoning 回归 |

## 13. 已完成验证

已验证：

- 修改文件可静态编译，YAML 可加载，shell 脚本语法通过；
- 强制 metadata、状态隔离、精确缓存、幂等重试、结构化失败通过回归；
- 模型/工具/watch 预算越界会阻断真实调用；
- 路径重写和 artifact 目录越界访问拦截通过；
- event-order glance 和 sparse-OCR 单帧复核路由通过；
- ArtifactStore 去重、history 清理后保留引用、trace 去 Base64 通过；
- 人工中断后 partial checkpoint 保留模型和工具事件；
- OCR health、两项 MCP 工具发现和已知图片 OCR smoke 通过；
- event-order 和 sparse-OCR 单题均能在预算边界内强制 finalize 并落盘；
- 最新 12 题分层实验已实际覆盖 event-order、sparse-OCR、
  identity-tracking 和 cross-window-count。

截至本文写入时，分层实验完成 8/12：

- Agent 执行异常 0；
- raw/trace 完整 8/8；
- 自动判分 3/8；
- 修正 `Mount Erebus ≈ MT. EREBUS` 后人工口径 4/8。

这组中间结果只能说明新 Harness 的执行链路稳定，不能单独证明准确率相对旧
Harness 提升。最终效果必须在同模型、同题、同 OCR 服务、同判分口径下做 A/B。

## 14. 尚未解决或刻意未做

1. `max_run_seconds` 在模型/工具边界检查，不能强杀 MCP 内部已开始的 CPU 推理；
   若需要严格抢占，要把 timeline 改成服务端可取消任务。
2. “证据是否语义充分”目前用重复缓存、客观新引用和饱和阈值近似，尚无 progress
   critic。
3. answer_spec 文本归一化尚未覆盖 `MT.`/Mount 等语义等价缩写。
4. 两道跨窗口计数在当前分层样本中均答错；这更像视觉去重/计数策略或模型能力问题，
   不能只靠增加超时解决。
5. 当前 OCR-only 服务未启用 detection、ReID、depth、flow；若以后纳入实验，必须
   逐项预检并单独报告工具成功率。
6. 新 Harness 已改善工程成功率，但不能保证模型正确理解模糊事件、相似人物或复杂
   排序。
7. 108 题 benchmark 的题型仍以 event-order 为主，Harness 稳定性通过后仍应补做
   题型与内容领域双均衡评估。

## 15. 推荐的正式 A/B 指标

新旧 Harness 应固定模型、题目、OCR 服务和 Judge，至少报告：

- `normalized_correct`；
- 正常完成率、空答案率、超时率；
- 单题耗时中位数和 P95；
- 模型调用数、总工具数、`watch_clip` 数；
- 重复调用缓存命中率；
- OCR 和子 Agent 成功率；
- artifact 路径可回放率；
- trace 中 Base64 泄漏数；
- trainable / quarantined / failed trace 数；
- 正确且可用于后训练的 trace 比例。

Harness 有效的核心标准不是“调用工具越多”或“调用工具越少”，而是在不降低准确率
的前提下，提高正常完成率、减少无新增证据的重复调用，并产生可复现、可清洗的高
质量训练 trace。
