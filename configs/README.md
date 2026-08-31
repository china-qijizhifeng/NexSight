# Configuration ownership

- `agents/` contains video-agent, provider, and ablation variants.
- `image_agent/` contains the image-analysis sub-agent used by video agents.
- `prompts/` contains video-agent system prompts.
- `tools/video/` contains video and ledger tool schemas.
- `tools/core/` contains the generic NexAU tool schemas needed by NexSight.

Configuration paths are resolved relative to the YAML file. Provider secrets,
model endpoints, and `VISION_MCP_URL` must come from environment variables.

