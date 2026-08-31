"""Command-line entry point for an interactive or one-shot video agent."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from nexau import Agent

from .paths import CONFIG_ROOT, PROJECT_ROOT

logger = logging.getLogger(__name__)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NexSight agentic video understanding")
    parser.add_argument("--video", type=Path, help="Video file to analyze")
    parser.add_argument("--question", help="Question to ask about the video")
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_ROOT / "agents" / "video_understanding_agent.yaml",
        help="NexAU agent YAML configuration",
    )
    return parser


def _run(agent: Agent, video: Path, question: str) -> str:
    video = video.expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video file not found: {video}")
    return agent.run(
        f"Video path: {video}\n\nQuestion: {question}",
        context={
            "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "video_path": str(video),
        },
    )


def main() -> int:
    args = _parser().parse_args()
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv(PROJECT_ROOT.parent / ".env")
    agent = Agent.from_yaml(args.config.expanduser().resolve())

    if args.video and args.question:
        print(_run(agent, args.video, args.question))
        return 0
    if bool(args.video) != bool(args.question):
        raise SystemExit("--video and --question must be provided together")

    while True:
        try:
            video_text = input("Video path (or 'quit'): ").strip()
            if video_text.lower() in {"quit", "exit", "q"}:
                return 0
            question = input("Question: ").strip()
            if not video_text or not question:
                print("Both a video path and question are required.")
                continue
            print(_run(agent, Path(video_text), question))
        except KeyboardInterrupt:
            return 0
        except Exception:
            logger.exception("NexSight agent run failed")


if __name__ == "__main__":
    raise SystemExit(main())

