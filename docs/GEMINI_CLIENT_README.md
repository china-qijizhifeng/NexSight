# Gemini Official API Client for Video Understanding Agent

本目录包含了使用 Gemini 官方 API 格式的自定义 LLM 客户端，支持 `media_resolution` 参数来控制图片/视频帧的处理精度。

## 文件说明

- **`nexsight/gemini_client.py`** - Gemini 官方 API 客户端实现
- **`tests/manual/test_gemini_client.py`** - 客户端连接测试脚本
- **`scripts/experiments/start_with_gemini.py`** - 历史实验入口
- **`nexsight-agent`** - 稳定的命令行入口

## 功能特性

### ✅ 支持的功能

1. **自定义 Base URL** - 支持使用代理或自定义端点，不限于 Google 官方 API
2. **Media Resolution 控制** - 完整支持 Gemini 的 `media_resolution` 参数：
   - `MEDIA_RESOLUTION_LOW` - 低分辨率（节省 token）
   - `MEDIA_RESOLUTION_MEDIUM` - 中等分辨率
   - `MEDIA_RESOLUTION_HIGH` - 高分辨率（最佳质量）
3. **OpenAI 格式转换** - 自动转换 nexau 的 OpenAI 格式到 Gemini 格式
4. **多模态支持** - 支持文本 + 图片混合内容
5. **Detail 参数映射** - 自动将 OpenAI 的 `detail` 参数映射到 Gemini 的 `media_resolution`

### 🔄 参数映射

| OpenAI `detail` | Gemini `media_resolution` |
|----------------|---------------------------|
| `"low"` | `MEDIA_RESOLUTION_LOW` |
| `"high"` | `MEDIA_RESOLUTION_HIGH` |
| `"auto"` | `MEDIA_RESOLUTION_HIGH` (默认) |

## 快速开始

### 1. 环境配置

确保你的 `.env` 文件包含以下配置：

```bash
# Gemini API 配置
LLM_MODEL="gemini-3-flash-preview"
LLM_API_KEY="your-gemini-api-key"
LLM_BASE_URL="https://your-gemini-compatible-endpoint/v1"
# 可选：限制暴露给 Gemini 的工具，避免描述过长导致 500
GEMINI_ALLOWED_TOOLS="get_video_metadata,glance_video,watch_clip,web_search,web_read"

# 可选：Langfuse tracing
LANGFUSE_SECRET_KEY=sk-lf-xxx
LANGFUSE_PUBLIC_KEY=pk-lf-xxx
LANGFUSE_HOST=https://us.cloud.langfuse.com
```

### 2. 测试连接

```bash
cd NexSight
uv run python tests/manual/test_gemini_client.py
```

预期输出：
```
🧪 Testing Gemini Client Connection
✅ Client created successfully
📍 API URL: https://your-gemini-compatible-endpoint/v1beta/models/gemini-3-flash-preview:generateContent

📝 Test 1: Simple Text Message
✅ Response received:
   Content: Hello from Gemini!
   
✅ All tests passed!
```

### 3. 运行 Video Understanding Agent

```bash
python start_with_gemini.py
```

或者在代码中使用：

```python
from nexsight.gemini_client import create_gemini_client_provider
from nexau import Agent
import os

# 创建 Gemini 客户端 provider
gemini_provider = create_gemini_client_provider(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
    model=os.getenv("LLM_MODEL"),
    media_resolution="MEDIA_RESOLUTION_HIGH"  # 使用高分辨率
)

# 加载 agent
agent = Agent.from_yaml("configs/agents/video_understanding_agent.yaml")

# 使用 Gemini 客户端运行
response = agent.run(
    "分析 /path/to/video.mp4 这个视频",
    custom_llm_client_provider=gemini_provider
)

print(response)
```

## 工作原理

### 核心机制

**重要：GeminiClient 使用纯 HTTP 请求（`requests.post()`），不依赖 OpenAI SDK！**

GeminiClient 是一个**自定义的 HTTP 客户端包装器**，它：
1. ✅ **使用 `requests` 库**直接发送 HTTP POST 请求
2. ❌ **不使用** OpenAI SDK 或 `openai.OpenAI()` 客户端
3. ✅ **模拟** OpenAI 客户端的接口（`.chat.completions.create()`）来兼容 nexau
4. ✅ **直接调用** Gemini 官方 API 格式的端点

### 架构流程

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. nexau Agent                                                  │
│    - 准备 OpenAI 格式的消息                                      │
│    - messages = [{"role": "user", "content": [...]}]            │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ↓ 调用 custom_llm_client_provider
                     │
┌────────────────────┴────────────────────────────────────────────┐
│ 2. GeminiClient (自定义 HTTP 客户端)                            │
│    ┌──────────────────────────────────────────────────────┐    │
│    │ def create(self, messages, **kwargs):                │    │
│    │     # 转换格式                                       │    │
│    │     gemini_request = self._convert_to_gemini_format()│    │
│    │                                                       │    │
│    │     # 使用 requests 库发送 HTTP POST                 │    │
│    │     response = requests.post(                        │    │
│    │         url=self.api_url,                            │    │
│    │         json=gemini_request,                         │    │
│    │         headers={                                    │    │
│    │             "Authorization": f"Bearer {api_key}",    │    │
│    │             "Content-Type": "application/json"       │    │
│    │         }                                            │    │
│    │     )                                                │    │
│    └──────────────────────────────────────────────────────┘    │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ↓ HTTP POST 请求
                     │
┌────────────────────┴────────────────────────────────────────────┐
│ 3. Gemini API 端点                                              │
│    URL: https://your-gemini-compatible-endpoint/v1beta/models/ │
│         gemini-3-flash-preview:generateContent                  │
│                                                                  │
│    Request Body (Gemini 格式):                                  │
│    {                                                             │
│      "contents": [{                                             │
│        "role": "user",                                          │
│        "parts": [                                               │
│          {"text": "Describe this image"},                       │
│          {                                                       │
│            "inline_data": {                                     │
│              "mime_type": "image/jpeg",                         │
│              "data": "base64..."                                │
│            },                                                    │
│            "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"}│
│          }                                                       │
│        ]                                                         │
│      }],                                                         │
│      "systemInstruction": {                                     │
│        "parts": [{"text": "You are a helpful assistant"}]      │
│      }                                                           │
│    }                                                             │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ↓ HTTP Response
                     │
┌────────────────────┴────────────────────────────────────────────┐
│ 4. Gemini API 响应                                              │
│    {                                                             │
│      "candidates": [{                                           │
│        "content": {                                             │
│          "role": "model",                                       │
│          "parts": [{"text": "This is an image of..."}]         │
│        },                                                        │
│        "finishReason": "STOP"                                   │
│      }]                                                          │
│    }                                                             │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ↓ 转换回 OpenAI 格式
                     │
┌────────────────────┴────────────────────────────────────────────┐
│ 5. GeminiClient 返回 Mock OpenAI Response                      │
│    ┌──────────────────────────────────────────────────────┐    │
│    │ class MockResponse:                                  │    │
│    │     choices = [{                                     │    │
│    │         "message": {                                 │    │
│    │             "content": "This is an image of...",     │    │
│    │             "role": "assistant"                      │    │
│    │         },                                           │    │
│    │         "finish_reason": "stop"                      │    │
│    │     }]                                               │    │
│    └──────────────────────────────────────────────────────┘    │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ↓ 返回给 nexau
                     │
┌────────────────────┴────────────────────────────────────────────┐
│ 6. nexau Agent                                                  │
│    - 接收 OpenAI 格式的响应                                     │
│    - 继续正常的 Agent 流程                                      │
└─────────────────────────────────────────────────────────────────┘
```

### 实际代码对比

#### ❌ 不是这样（OpenAI SDK 方式）：
```python
import openai

client = openai.OpenAI(api_key="...", base_url="...")
response = client.chat.completions.create(
    model="gemini-3-flash-preview",
    messages=[...]
)
```

#### ✅ 而是这样（纯 HTTP 请求）：
```python
import requests

response = requests.post(
    url="https://your-gemini-compatible-endpoint/v1beta/models/gemini-3-flash-preview:generateContent",
    headers={
        "Authorization": "Bearer your-api-key",
        "Content-Type": "application/json"
    },
    json={
        "contents": [{
            "role": "user",
            "parts": [
                {"text": "Hello"},
                {
                    "inline_data": {"mime_type": "image/jpeg", "data": "..."},
                    "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"}
                }
            ]
        }]
    }
)
```

### URL 构建逻辑

GeminiClient 会根据你的 `LLM_BASE_URL` 自动构建正确的 API URL：

| `LLM_BASE_URL` | 构建的完整 URL |
|----------------|----------------|
| `http://host:port/v1` | `http://host:port/v1beta/models/{model}:generateContent` |
| `http://host:port` | `http://host:port/v1beta/models/{model}:generateContent` |
| `http://host:port/v1beta/models/` | `http://host:port/v1beta/models/{model}:generateContent` |

### Media Resolution 的使用

在 `video_tools.py` 中，工具返回的图片会自动使用 `detail` 参数：

```python
# glance_video 工具 - 使用低分辨率节省 token
images.append({
    "type": "image",
    "image_url": data_uri,
    "detail": "low",  # 会映射到 MEDIA_RESOLUTION_LOW
})

# watch_clip 工具 - 根据目标高度动态选择
images.append({
    "type": "image",
    "image_url": data_uri,
    "detail": "high" if target_height >= 360 else "low",
})
```

GeminiClient 会自动将这些 `detail` 参数映射到 Gemini 的 `media_resolution`：
- `detail="low"` → `{"level": "MEDIA_RESOLUTION_LOW"}`
- `detail="high"` → `{"level": "MEDIA_RESOLUTION_HIGH"}`
- `detail="auto"` → `{"level": "MEDIA_RESOLUTION_HIGH"}` (默认)

## 工具兼容性提示

Gemini 的 Function Calling 接口对工具描述有更严格的限制（描述建议 ≤1024 字符，参数描述 ≤512 字符，且不支持 `$schema` 之类的字段）。  
本仓库内置的许多工具说明很长，因此 `GeminiClient` 会自动：

1. **折叠空白并截断描述**：保证函数描述 ≤1024 字符、参数描述 ≤512 字符；
2. **移除 `$schema` 等非标准字段**：避免服务端因为无法解析而返回 500；
3. **可选工具白名单**：通过环境变量 `GEMINI_ALLOWED_TOOLS` 或 `create_gemini_client_provider(..., allowed_tool_names=[...])` 来限制真正发送给 Gemini 的工具集合，进一步减小 payload。

如果你在自定义工具中仍然看到 400/500 错误，优先检查描述长度、JSON Schema 是否只包含基本字段（type/properties/required/enum/items 等），必要时也可以通过白名单临时关闭问题工具。

> ℹ️ 由于 Gemini 官方 API 尚未完全稳定它们的 `functionResponse` 载荷格式，本客户端在返回工具结果时会将其转换为纯文本（例如 `[Tool: glance_video] {...}`）并作为新的 `user` 消息发给模型。这样做可以避免多轮调用时的 500 错误，同时模型仍然能够解析 JSON 内容。如果后续 API 行为确定，我们再切换回真正的 `functionResponse`。

## 调试

### 启用详细日志

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

这会显示：
- 完整的 Gemini API 请求 JSON
- 完整的 Gemini API 响应 JSON
- URL 构建过程
- 格式转换详情

### 常见问题

#### 1. 404 Not Found

**原因**：URL 构建不正确

**解决**：检查 `LLM_BASE_URL` 格式，确保：
- 没有末尾的 `/v1beta/models/`
- 通常是 `http://host:port/v1` 或 `http://host:port`

#### 2. 401 Unauthorized / 无效令牌

**原因**：API key 不正确

**解决**：
- 检查 `.env` 文件中的 `LLM_API_KEY`
- 确保 API key 有效且未过期

#### 3. 图片未被正确处理

**原因**：base64 编码问题或 data URL 格式不正确

**解决**：
- 检查图片的 data URL 是否以 `data:image/...;base64,` 开头
- 确保 base64 数据没有换行符或空格

## 与 OpenAI 兼容模式的对比

| 特性 | OpenAI 兼容模式 | Gemini 官方 API (本客户端) |
|------|----------------|--------------------------|
| Base URL | OpenAI 兼容代理 | Gemini 官方格式端点 |
| `detail` 参数 | ✅ 支持 (可能被忽略) | ✅ 转换为 `media_resolution` |
| `media_resolution` | ❌ 不支持 | ✅ 原生支持 |
| System 消息 | role="system" | `systemInstruction` |
| 实现方式 | 通过 `llm_config` | 通过 `custom_llm_client_provider` |
| 灵活性 | 固定配置 | 可动态创建不同客户端 |

## 性能优化建议

1. **视频快速浏览** - 使用 `MEDIA_RESOLUTION_LOW` 节省 token
   ```python
   provider = create_gemini_client_provider(
       media_resolution="MEDIA_RESOLUTION_LOW"
   )
   ```

2. **详细分析** - 使用 `MEDIA_RESOLUTION_HIGH` 获取最佳质量
   ```python
   provider = create_gemini_client_provider(
       media_resolution="MEDIA_RESOLUTION_HIGH"
   )
   ```

3. **动态调整** - 在 `video_tools.py` 中根据 `target_height` 自动选择
   - 已实现：`detail="high" if target_height >= 360 else "low"`

## 贡献

如需添加新功能或修复 bug，请修改 `gemini_client.py` 并运行测试：

```bash
uv run python tests/manual/test_gemini_client.py
```

## 许可证

Copyright (c) Nex-AGI. All rights reserved.
Licensed under the Apache License, Version 2.0.
