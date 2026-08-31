# NexSight

NexSight is the video-understanding application and evaluation layer built on
top of the NexAU agent framework. It collects the reusable video tools,
agentic evaluation harness, benchmark manifests, model configurations,
middleware, trace artifacts, and vision MCP service that previously lived in
`examples/video_understanding_agent`.

## Repository layout

```text
NexSight/
├── nexsight/              # Installable Python package
│   ├── harness/           # Agent/direct/oracle evaluation harnesses
│   ├── data/              # SFT and trace conversion utilities
│   └── validation/        # Config and audit validators
├── configs/
│   ├── agents/            # Video-agent and ablation configurations
│   ├── image_agent/       # Image sub-agent configurations
│   ├── prompts/           # Video-agent prompts
│   └── tools/             # Video and generic tool schemas
├── benchmarks/            # Versionable manifests and curated annotations
├── services/vision_mcp/   # OCR/detection MCP service
├── skills/                # Long-video benchmark construction workflow
├── scripts/               # Stable entry points and experiment launchers
├── tests/                 # Offline unit tests and explicit manual tests
└── docs/                  # Design, harness, and benchmark documentation
```

Runtime outputs are intentionally not source code. Keep `artifacts/`,
`results/`, extracted frames, model weights, and scheduler logs in ignored
directories or point `NEXSIGHT_RUNTIME_ROOT` at external storage.

## Development

NexSight declares the released `nexau>=0.3.5` package, so this directory can be
moved into its own Git repository without a parent-directory dependency:

```bash
cd NexSight
cp .env.example .env
uv sync --extra dev
uv run nexsight-validate
uv run pytest tests/unit
```

While developing NexSight beside this NexAU source checkout, you can override
the installed package after syncing with `uv pip install -e ..`.

Run the default video agent with:

```bash
uv run nexsight-agent \
  --video /path/to/video.mp4 \
  --question "What happens in this video?"
```

Run the agent harness with:

```bash
uv run nexsight-eval \
  --config configs/agents/video_understanding_agent.yaml \
  --data benchmarks/manifests/video_agent_test_bench.jsonl \
  --videos_root /path/to/videos \
  --out predictions.jsonl
```

The copied files in the old `examples/video_understanding_agent` directory are
kept temporarily as compatibility/reference material. NexSight is the intended
new ownership boundary; deleting the old copies should happen only after the
remaining experiment launchers have been ported and a representative benchmark
run has passed.
