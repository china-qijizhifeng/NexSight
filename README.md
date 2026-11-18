<p align="center">
  <img src="website/assets/logo.webp" width="380" alt="NexSight">
</p>

<h1 align="center">NexSight</h1>

<p align="center">
  <a href="https://nexsight-research.muthanks.chatgpt.site">Project page (private preview)</a> &middot;
  <a href="https://arxiv.org/abs/2611.22790">Paper (arXiv)</a> &middot;
  <a href="benchmarks/annotations/core310/README.md">SightLine annotations</a>
</p>

## Code and data

NexSight provides a video-understanding agent, an evaluation harness, and diagnostic baselines built on NexAU. The source includes uniform-frame Direct inference, tool-based inference, evidence-assisted Oracle diagnostics, a controlled matched-observation evaluator, and multiple-choice scoring adapters.

This release includes the code and the active [Core310 question annotations](benchmarks/annotations/core310/README.md): 310 questions across 108 source videos. It does not supply benchmark videos, evidence images, model weights, private model services, or the frozen artifacts needed to reproduce every historical paper table. The defaults in the source are not a declaration of the historical Core310 experimental protocol. See [evaluation and provenance](docs/EVALUATION.md) before comparing runs.

## Installation

Use Python 3.12 or newer. NexSight requires a compatible NexAU source installation; public package-index availability is not established. The integration reference is NexAU 0.3.5 at commit `43c4eb6176fb9c5058918b53afbf1770dcda7906`. From the root of your NexSight checkout, users with access to the parent repository can prepare it as follows:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
git clone git@github.com:china-qijizhifeng/NexVideoAgent.git ../NexVideoAgent
git -C ../NexVideoAgent checkout --detach 43c4eb6176fb9c5058918b53afbf1770dcda7906
git -C ../NexVideoAgent apply --check "$PWD/integrations/nexau-artifact-ref.patch"
git -C ../NexVideoAgent apply "$PWD/integrations/nexau-artifact-ref.patch"
python -m pip install -e ../NexVideoAgent
python -m pip install -e '.[dev]'
```

Configure dependency access before installation. Access to that SSH repository is required by these instructions; this release does not establish that the complete runtime is anonymously installable. The [compatibility patch](integrations/README.md) retains image artifact references required by the trace pipeline. Editable installation also keeps the repository's YAML configurations and prompt files available at their expected paths.

PyAV is included in the declared dependencies and is used by the matched-observation adapter. Vision experts require a separately configured service and its dependencies; see [services/vision_mcp](services/vision_mcp) and the evaluation guide.

## Configure a model

Set the non-secret connection settings for your own OpenAI-compatible vision endpoint:

```bash
export LLM_MODEL="your-vision-model"
export LLM_BASE_URL="https://your-provider.example/v1"
export LLM_TEMPERATURE="0"
export LLM_MAX_TOKENS="8192"
export NEXSIGHT_RUNTIME_ROOT="$PWD/artifacts"
```

Supply `LLM_API_KEY` through your environment or secret manager; do not commit it. Confirm your endpoint supports the chosen image and reasoning parameters. Agent configurations also select prompts, tools, subagents, MCP services, and optional tracing. Review these settings rather than assuming the default YAML is ready for your environment.

## Entry points

| Workflow | Entry point | Details |
| --- | --- | --- |
| One video and question | `nexsight-agent` | Agent configuration in `configs/agents/` |
| Tool-based evaluation | `nexsight-eval` | Explicit harness budgets and saved trajectories |
| Uniform-frame Direct | `nexsight-direct-eval` | Individual frames or storyboard sheets |
| Evidence-assisted diagnostic | `nexsight-oracle-eval` | Oracle or shifted-time evidence; image or replayed-tool delivery |
| Matched observation | `python -m nexsight.harness.eval_matched_observation` | Archived, frozen-cohort controlled protocol |
| Video-MME / LVBench scoring | `nexsight-videomme-score`, `nexsight-lvbench-score` | Deterministic choice scoring over a supplied manifest |
| Optional saved-answer Judge | `python -m nexsight.harness.judge_saved_predictions` | Generic Judge, separate from the paper's final SDK Judge |

Run an entry point with `--help` for its arguments. [EVALUATION.md](docs/EVALUATION.md) includes manifest preparation, one-question commands, output auditing, and protocol limitations.

## Source map

- [Core310 Query and GT](benchmarks/annotations/core310/qa.jsonl): lightweight index of the current 310 questions and reference answers.
- [benchmarks](benchmarks/README.md): canonical input, release hashes, and version history.

- [nexsight/harness](nexsight/harness): inference, budget controls, diagnostics, and analysis.
- [video_tools.py](nexsight/video_tools.py), [image_tools.py](nexsight/image_tools.py), and [ledger_tools.py](nexsight/ledger_tools.py): observation and evidence tools.
- [configs](configs): agent YAML, prompts, tool definitions, and the [Core310 profile](configs/benchmarks/core310.yaml).
- [scripts](scripts): manifest builders.
- [nexsight/benchmarks](nexsight/benchmarks): benchmark-specific scoring.
- [tests/unit](tests/unit): unit tests; these are not end-to-end model-service acceptance tests.

For a local unit check after installing dependencies:

```bash
python -m nexsight.validation.layout
python -m pytest tests/unit
```

The current benchmark input is [Core310 eval.jsonl](benchmarks/annotations/core310/eval.jsonl). Prepare the corresponding videos locally. External benchmark manifests can be built separately using the documented builders and adapters.
