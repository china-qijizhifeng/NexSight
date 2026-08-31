# NexVideoAgent Harness 提升报告

更新时间：2026-08-21

## 1. 本轮目标

本轮不是单纯扩大超时，而是修复此前 GPT-5.6-Sol smoke 暴露出的四类系统问题：

1. Agent 已获得足够证据后仍持续调用工具，最终在作答前超时。
2. 模型能够指定任意 `output_path`，关键帧会写到用户目录而不是受控实验目录。
3. 运行日志可能打印工具返回的内联 Base64 图片，导致日志膨胀且不利于复现。
4. evaluator 只在整题完成后写 `raw.jsonl`/`traces.jsonl`，进程被杀时会丢失整题过程。

## 2. 已完成的 Harness 改进

### 2.1 硬预算与强制收敛

`HarnessControlMiddleware` 现在同时管理：

- 主 Agent 模型调用上限；
- 总工具调用上限；
- `watch_clip` 专项上限；
- 图像子 Agent 调用上限；
- 单题墙钟时间上限；
- 连续无新增证据的饱和阈值。

达到任一边界后，Harness 会：

1. 标记 `finalization_required` 和具体 `budget_reason`；
2. 在下一次模型调用中隐藏全部工具；
3. 设置 `tool_choice=none`；
4. 注入明确的“基于已有证据立即输出 `<answer>`”指令；
5. 对越界并发工具调用返回结构化 `BUDGET_EXHAUSTED`，不执行真实工具。

108 题正式脚本的默认值为：主模型 10 次、总工具 24 次、`watch_clip` 12 次、子 Agent 1 次、event-order 首次概览至少 32 帧、单次 timeline 720 帧、单题 1200 秒、连续 4 次无新证据后收敛。所有值都可通过命令行或环境变量做消融。

### 2.2 搜索策略与子 Agent 约束

- 主提示词从“连续扫完整时间线”改为“优先用最便宜的定位工具，再细看候选区间”。
- `event_order` 的首次 `glance_video` 若少于 32 帧，Harness 自动扩展到 32 张均匀帧；其他题型不改写，以一次受控全局覆盖替代后续旁路拼图。
- 当题目涉及文字时，优先用 OCR timeline 定位，再保存关键帧做单帧确认。
- 对 `sparse_ocr`，一旦 `save_frame` 成功且尚未调用单帧 OCR，下一轮强制路由到 `run_ocr_model`；成功执行一次后恢复自动选择。
- 图像子 Agent 从 20 轮降到 8 轮，并增加 6 次模型调用、8 次工具调用和 600 秒墙钟预算。
- 子 Agent 若没有收到具体 `image_path`，立即报告输入错误，不再返回“请上传图片”后继续空转。

### 2.3 图片与输出路径治理

图片数据采用“运行时可见、持久化只存引用”的口径：

- `glance_video`/`watch_clip` 生成 JPEG 字节一次；同一字节既用于当前模型请求，也直接写入内容寻址 ArtifactStore。
- crop/zoom/highlight/compare 的结果同样直接写 ArtifactStore，不从 trace 中解码 Base64。
- trace 只保留 `path`、`sha256`、`artifact_id`、题号、工具名和时间戳。
- `save_frame`、OCR timeline 和 detection timeline 的 `output_path` 会被 Harness 重写到：

```text
artifact_root/runs/<run_name>/<question_id>/frames/
artifact_root/runs/<run_name>/<question_id>/tool_outputs/
```

模型提供的 `/tmp`、个人目录或其他绝对路径不会在 benchmark Harness 中生效。

### 2.4 日志脱敏

NexAU 的 `LoggingMiddleware` 和 Executor 工具结果预览都增加了递归媒体脱敏：

- `data:image/...;base64,...` 替换为占位符；
- bytes 和常见 Base64 字段不进入日志；
- 若存在 `artifact_ref`，日志只打印引用；
- 脱敏后的 `bool`、整数、浮点数和 `null` 保持原 JSON 标量类型，便于机器分析日志；
- 脱敏过程不解码图片。

### 2.5 崩溃可恢复 partial trace

每个实际 Agent 尝试都会生成独立 checkpoint：

```text
<results>/partial_traces/<question_id>/attempt_XXX.json
```

Harness 在模型调用开始/结束、工具调用开始/结束、缓存命中、重试、失败、预算拦截和 Agent 结束时原子更新 checkpoint。即使外层 `timeout`、作业回收或人工 `Ctrl-C`，也能保留最后一次已完成事件、工具统计、证据索引和当前预算状态。

完整成功样本仍写入 `preds.jsonl`、`raw.jsonl` 和 `traces.jsonl`；partial trace 是故障恢复和诊断通道，不直接作为可训练数据。

### 2.6 并发与重试

- 正式 GPT Agent 脚本默认并发从 5 降到 1，避免主模型、子 Agent 和 Judge 叠加后超过上游请求配额。
- OCR 健康检查失败后的自动重部署使用带 UTC 时间戳的唯一 job name，避免旧 job 占名导致恢复失败。
- 只对幂等读取工具自动重试 429、503、timeout 和典型 SSE/连接中断。
- 写文件、台账等有副作用的工具不自动重试。
- 相同视觉调用使用缓存，减少重复请求和重复图片。

### 2.7 长视频 timeline 工作量上限

- 首次 `get_video_metadata` 成功后，Harness 记录该视频时长。
- 全视频 OCR/目标检测 timeline 调用会按时长自动下调 `sampling_fps`。正式实验默认单次不超过 720 帧，使当前 56 分钟视频仍保持原始 `0.2 FPS` 对照口径；smoke 显式使用 240 帧快速验证控制逻辑。保存帧分辨率和画质不变。
- OCR timeline 读取稀疏目标帧时，间隔超过约 2 秒就直接 seek；近邻帧才顺序解码，避免采样 240 帧却把长视频的全部原始帧都解码一遍。
- `plate_hint` 匹配支持最多 4 个相邻 OCR 文本框拼接，避免 `CAMBODIA'S GOT` / `TALENT` 这类拆行文字被过滤；返回 Agent 前按 30 秒连续区间压成最多 16 个高信息代表帧，完整匹配仍保留在 JSON。
- 调整前后采样率、扫描区间、预计帧数写入 partial trace，便于复现实验和定位慢调用。
- 模型不得立刻用更高 FPS 重复整段扫描；应转为候选区间细查和单帧专家工具。

### 2.8 工具明细文件的上下文治理

- OCR/detection timeline 的完整 JSON 继续保存在受控 artifact 目录，保证可回放，不把完整内容直接塞进 trace。
- 对本题 `tool_outputs/*.json` 的 `file_read` 默认最多返回 200 行；模型应先 `grep` 目标词，再按命中行读取小范围。
- 限制只作用于 Harness 为当前 run/question 创建的 JSON，不影响源视频、图片或其他用户文件。
- 改写次数和实际行数进入 partial trace，用于统计无效上下文消耗。

### 2.9 禁止旁路视觉管线

- bad case 中模型曾通过 `bash` 自写 OpenCV 脚本，以 8 秒间隔生成大 contact sheet，绕过 `glance_video`/`watch_clip` 的帧数、路径和 trace 规则。
- GPT benchmark 主 Agent 只保留正式视觉工具及 `file_read/grep/ls` 三个受控读取工具；shell、写入/编辑、glob 和 Web 旁路均移除。视频导航、保存帧、OCR、检测、ReID 和图像子 Agent 均保留，因此这不是视觉工具消融。
- `file_read/grep/ls` 只能访问当前 run/question 的 artifact 目录，越界调用返回 `POLICY_BLOCKED` 并写入 partial trace。
- 图像子 Agent 移除冗余的通用 `file_read`，直接通过现有视觉工具接收主 Agent 传入的 `image_path`。
- 提示词同时声明不得通过临时代码重建抽帧、拼图、OCR 或其他视觉逻辑。

## 3. 当前验证结果

已完成：

- 关键 Python 文件静态编译通过；
- 主 Agent 与图像子 Agent YAML 均可完整加载，子 Agent 中间件成功实例化；
- 手工回归通过：模型预算隐藏工具、`watch_clip` 越界拦截、路径重写、ArtifactStore 写入、日志/trace 去 Base64；
- 同一 56 分钟、101443 帧视频的 50 个稀疏位置读取基准全部成功，耗时 2.812 秒；
- 受控 timeline JSON 的 2000 行读取会被压到 200 行，artifact 目录外的 JSON 保持原请求不变；
- 在一次人工中断的真实 smoke 中，partial trace 保留了 2 次模型调用和 2 次工具调用；`run.log` 的 `data:image` 计数为 0。
- event-order 单题在 8 次模型调用、9 次工具调用后由 finalize 路由正常完成，完整/partial trace 均落盘；OCR timeline 的 239 帧调用耗时 225.5 秒。
- 该 event-order 预测为 `B,E,D,A,C`，标准答案为 `B,D,A,E,C`，因此此 smoke 只证明执行链路与硬收敛生效，不作为准确率提升证据。
- event smoke 的 `run.log`、`raw.jsonl`、`traces.jsonl`、partial trace 中 `data:image` 和 `;base64,` 计数均为 0。
- 旧工具表下该 trace 达到 1.45 MB，并暴露整段 JSON 读取与 bash contact-sheet 旁路；2.8、2.9 节的修复正是由这条 trace 驱动。
- 最新最小工具表的 sparse-OCR smoke 在 8 次模型调用、16 次实际工具调用后完成；4 个越界并行 `watch_clip` 被 Harness 拦截，finalize 正常写出答案和全部 trace，总耗时 535.6 秒。
- 该题预测为 `America’s Got Talent; America’s Got Talent`，标准答案为 `America's Got Talent Season 17; CAMBODIA'S GOT TALENT`，仍判错；持久化日志/trace 的 Base64 计数均为 0，保存帧与 520 KB OCR JSON 均在本题受控目录且可回放。
- 复盘确认 OCR JSON 已包含拆开的 `CAMBODIA'S GOT` 与 `TALENT`，但旧 `plate_matches` 过滤逻辑未向 Agent 返回；拆行匹配/代表帧压缩和保存帧后强制单帧 OCR 已完成确定性回归，未再重复运行这条约 9 分钟的端到端 smoke。
- 已部署加载上述修复的 `matchcompact` OCR 服务；健康检查、`run_ocr_model`/`run_video_ocr_timeline` 工具发现和单图 OCR smoke（3 个文本结果）全部通过。
- 最新主 Agent 配置预检显示 8 个本地能力，`optional_support_tools=[]`，图像子 Agent 与两项 OCR 专家工具均可发现。

当前运行环境没有安装 `pytest`，因此新增的 pytest 回归用例已写入仓库，但本轮执行的是覆盖同一断言的手工等价回归；正式合并前应在 CI/开发环境再跑完整 pytest。

仍需通过实验门槛确认：

1. 在包含最新 OCR 证据压缩修复的服务上跑 10–12 题分层小样本，确认无系统性超时并观察准确率；
2. 通过后再启动 108 题全量。

## 4. 推荐的效果评估口径

新旧 Harness 应使用同一模型、同一题目、同一工具服务和同一 Judge，对比：

- `normalized_correct` 准确率；
- 正常完成率、空答案率和超时率；
- 单题耗时的中位数/P95；
- 模型调用数、总工具数和 `watch_clip` 数；
- OCR/子 Agent 成功率；
- artifact 可回放率；
- 正确且 trace 可训练的样本比例。

核心成功标准不是“工具越少越好”，而是在不降低准确率的前提下，明显提高完成率、减少无新增证据的重复调用，并留下可复现、可清洗的训练 trace。

## 5. 当前边界

- “证据已经语义充分”目前无法由 Harness 完全客观判断，本轮采用重复调用缓存、无新增证据饱和和硬预算三层机制；后续可训练一个轻量 progress critic。
- MCP 输出路径必须位于 Agent 与服务共同可见的共享文件系统。
- partial trace 能保存已完成事件，但无法恢复正在进行中的单次远端模型请求内部状态。
- `max_run_seconds` 在模型/工具边界生效，无法强杀 MCP 服务内部已经启动的 CPU 推理线程；本轮通过 timeline 调用前的帧预算避免常见超长调用，后续若需要严格抢占，应把 timeline 改成可取消的服务端任务。
- 在 smoke 和分层小样本通过前，不应直接把新 Harness 的 108 题结果作为正式结论。
