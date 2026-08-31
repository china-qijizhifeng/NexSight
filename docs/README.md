# Video Understanding Agent 🎬

An agentic video exploration system that can intelligently sample and analyze video content to answer questions about long videos.

## Overview

This agent uses an **agentic approach** to video understanding:
- 📊 **Get metadata first**: Understand video properties before exploration
- 👀 **Glance through video**: Sample frames at regular intervals
- 🤔 **Reason about content**: Analyze visual information across frames
- 🎯 **Answer with context**: Provide timestamps and specific details

## Features

### Video Tools

1. **get_video_metadata**: Get basic video properties
   - Duration, FPS, resolution
   - Total frame count
   - File size, codec info

2. **glance_video**: Sample frames for visual overview
   - Samples at ~1 FPS by default
   - Uniformly samples if frames exceed limit (default: 100)
   - Outputs at 360p for token efficiency
   - Returns timestamp info for each frame

### Exploration Strategy

```
1. Get Video Metadata
   ↓ (understand duration, resolution, etc.)
2. Glance Video  
   ↓ (sample frames across the video)
3. Analyze Frames
   ↓ (observe content, track changes)
4. Synthesize Answer
   ↓ (provide timestamps, be specific)
```

## Installation

### Prerequisites

```bash
# From the NexSight repository root
uv sync
```

### Environment Setup

The agent uses environment variables from `.env` in the project root:

```bash
LLM_MODEL="your-model"           # e.g., gpt-4o, claude-3.5-sonnet (must support vision)
LLM_BASE_URL="your-api-url"
LLM_API_KEY="your-api-key"
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=16384

# Optional: Langfuse for tracing
LANGFUSE_SECRET_KEY=sk-lf-xxx
LANGFUSE_PUBLIC_KEY=pk-lf-xxx
LANGFUSE_HOST=http://your-langfuse-host
```

## Usage

### Interactive Mode

```bash
cd NexSight
uv run nexsight-agent
```

Then provide video path and question when prompted.

### CLI Mode

```bash
uv run nexsight-agent --video /path/to/video.mp4 --question "What happens in this video?"
```

### Programmatic Usage

```python
import os
from pathlib import Path
from nexau import Agent

# Load agent
agent = Agent.from_yaml(Path("configs/agents/video_understanding_agent.yaml"))

# Run with video path in message
response = agent.run(
    "Video path: /path/to/video.mp4\n\nQuestion: Describe the main events in this video.",
    context={
        "date": "2025-12-31",
        "video_path": "/path/to/video.mp4",
    }
)
print(response)
```

## Example Scenarios

### 1. General Video Summary

**Question**: "What happens in this video?"

**Agent Approach**:
```
1. get_video_metadata → 5 min video, 1920x1080, 30fps
2. glance_video → Sample 100 frames across 5 minutes
3. Observe: Different scenes, activities, transitions
4. Answer: "The video shows [specific content with timestamps]"
```

### 2. Finding Specific Content

**Question**: "Is there a car in this video? When does it appear?"

**Agent Approach**:
```
1. get_video_metadata → Understand video length
2. glance_video → Visual overview
3. Scan frames for cars, note timestamps
4. Answer: "Yes, a red car appears at 1:23-1:45"
```

### 3. Counting/Tracking

**Question**: "How many people appear in this video?"

**Agent Approach**:
```
1. get_video_metadata → Get video info
2. glance_video → Sample frames
3. Track people across frames (may miss brief appearances)
4. Answer: "At least 3 distinct people, appearing at..."
```

## Architecture

```
video_understanding_agent/
├── video_understanding_agent.yaml  # Agent configuration
├── system-prompt.md                 # Reasoning strategy & instructions
├── video_tools.py                   # Video tool implementations
├── start.py                         # Entry point script
├── tools/                           # Tool YAML definitions
│   ├── GetVideoMetadata.tool.yaml
│   └── GlanceVideo.tool.yaml
└── README.md                        # This file
```

## Tool Details

### Frame Sampling Strategy

**Default behavior** (`max_frames=100`, `target_height=360`):

| Video Length | Sampling Rate | Approx Frame Interval |
|--------------|---------------|----------------------|
| < 100 sec    | 1 FPS         | Every second         |
| 100-500 sec  | ~100 frames   | Every 1-5 seconds    |
| > 500 sec    | ~100 frames   | Every 5+ seconds     |

### Output Format

`glance_video` returns mixed content:
- **Text summary**: Sampling info, timestamps for each frame
- **Images**: Sampled frames at low resolution (360p)

Each frame includes:
- Frame number (1-indexed)

### Benchmark Audit Artifacts

For a concise Chinese overview of the long-video benchmark creation pipeline, see
[BENCHMARK_CREATION_PIPELINE_ZH.md](./BENCHMARK_CREATION_PIPELINE_ZH.md).

For the path-only Agent trace store, retry/cache controller, and rollout flags, see
[HARNESS_HARDENING_ZH.md](./HARNESS_HARDENING_ZH.md).

For the complete before/after Harness changelog, including runtime budgets,
artifact persistence, OCR routing, recovery, and remaining limitations, see
[HARNESS_CHANGELOG_FULL_ZH.md](./HARNESS_CHANGELOG_FULL_ZH.md).

Direct benchmark runs preserve an auditable query/response trail in the result directory:

- `requests.jsonl`: system prompt, rendered user query, ordered image paths, image SHA256 values, and generation parameters.
- `http_attempts.jsonl`: every HTTP attempt and the raw API response body, including failed retries.
- `raw.jsonl`: extracted model content and reasoning content.
- `preds.jsonl`: parsed answer, ground truth, and deterministic score.
- `frames/` or `storyboards/`: the exact visual inputs referenced by each request record.

Image bytes are not duplicated as base64 in `requests.jsonl`. Each request records the file path, order, size, SHA256, and exact data-URI reconstruction rule. API keys and authorization headers are never written to result artifacts.
- Original frame index in video
- Timestamp (seconds and formatted)

## Performance Tips

1. **Start with metadata**: Always call `get_video_metadata` first
2. **Adjust max_frames for long videos**: Use 50-60 for videos >10 min
3. **Use timestamps**: Reference specific moments in your answers
4. **Acknowledge limitations**: Sampling may miss brief events

## Limitations

- **Frame sampling**: Brief events between samples may be missed
- **No audio**: Current version doesn't process audio
- **Static analysis**: Each glance is independent (no temporal tracking)
- **Token usage**: Many frames = many tokens (use low resolution)

## Future Enhancements

- [ ] Audio transcription tool
- [ ] Targeted time-range sampling
- [ ] Scene detection and segmentation
- [ ] Object tracking across frames
- [ ] Multi-resolution analysis
- [ ] Caching of processed frames

## Related Work

- **think_with_image_agent**: Inspiration for visual reasoning approach
- **DeepEyes**: "Thinking with images" methodology
- **NexAU Framework**: [Documentation](../../docs/)

## License

Apache 2.0 - See LICENSE file in project root.
