# NexVideoAgent Harness 可靠性改造说明

## 核心约束

- 模型当前请求可以在内存中临时编码图片。
- JPEG bytes 直接写入固定目录，并按 SHA256 去重。
- Trace 只保存路径、哈希、时间戳、帧号和来源工具。
- raw.jsonl 与 traces.jsonl 不保存 data:image 或 Base64 图片字段。
- 默认不开启新行为，旧实验配置不受影响。

## 推荐启动参数

```bash
--artifact_mode path \
--artifact_root /path/to/nexsight_artifacts \
--harness_control \
--harness_tool_retries 2 \
--harness_retry_backoff_sec 0.5
```

每次应设置唯一的 `--run_name`。目录结构：

```text
nexvideoagent_artifacts/
├── objects/sha256/ab/<sha256>.jpg
└── runs/<run_name>/manifest.jsonl
```

同一 JPEG 只保存一次；manifest 保留每次观察的题号、视频、时间戳和工具来源。

## Harness 控制能力

开启 `--harness_control` 后：

1. 完全相同的视觉工具调用命中当前题内缓存。
2. 只对幂等工具自动重试 429、503 和 timeout。
3. file_write、ledger_add 等有副作用工具不会自动重试。
4. 工具异常统一返回 code、retryable 和 suggested_action。
5. Harness 自动维护客观证据索引，不依赖模型主动调用台账。
6. 每轮注入精简进度、最近证据和停滞提示。
7. 没有非空 answer 标签或没有成功观察视频就结束时，最多强制继续两轮。

消融开关：

```bash
--harness_no_tool_cache
--harness_no_termination_guard
```

## Trace 图片格式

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

raw.jsonl 额外保存 artifact_root、run_name、evidence_index、trace_quality 和 agent_error。

trace_quality.status：

- trainable：回答正确、Trace 完整、证据路径可重放。
- quarantined：回答错误、缺证据或路径不可重放。
- failed：Agent 执行失败。

当前只分级，不自动物理删除。后续垃圾回收必须依据 manifest 引用关系处理，不能直接删除共享 SHA256 图片。

## 验证标准

1. raw.jsonl、traces.jsonl 不含 data:image。
2. available 引用均能在 artifact_root 下找到。
3. 文件 SHA256 与 image_ref 一致。
4. trace_viewer.py 能通过路径显示图片。
5. 关闭新开关时，旧推理流程保持兼容。
6. 消融同时报告准确率、完成率、重复调用率、工具错误率、平均调用数与 trainable Trace 数。

## 已知边界

- OpenAI 兼容接口通常不能读取本地路径，当前请求仍可能在内存中临时构造 Base64，但不会落盘。
- 老 Trace 只有 history image 占位符而没有路径时无法精确恢复。
- save_frame 已输出共享路径，本版本不再额外复制，避免双份空间。
