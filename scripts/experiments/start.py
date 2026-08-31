#!/usr/bin/env python3
# Copyright (c) Nex-AGI. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Video Understanding Agent - Agentic Video Exploration

This agent can explore and analyze video content through intelligent
frame sampling and visual reasoning.

Usage:
    uv run python start.py --video <path_to_video> --question "Your question"
    
    Or run interactively:
    uv run python start.py
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from nexau import Agent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def get_date():
    """Get current date for prompt template."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def main():
    """Main entry point for the Video Understanding Agent."""
    parser = argparse.ArgumentParser(
        description="Video Understanding Agent - Agentic Video Exploration"
    )
    parser.add_argument(
        "--video",
        type=str,
        help="Path to the video file to analyze"
    )
    parser.add_argument(
        "--question",
        type=str,
        help="Question to ask about the video"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="video_understanding_agent.yaml",
        help="Path to agent config YAML file"
    )
    
    args = parser.parse_args()
    
    # Get script directory
    script_dir = Path(__file__).parent
    config_path = script_dir / args.config
    
    print("=" * 80)
    print("🎬 Video Understanding Agent - Agentic Video Exploration")
    print("=" * 80)
    print()
    
    try:
        # Load agent from YAML configuration
        print("📋 Loading agent configuration...")
        agent = Agent.from_yaml(config_path=config_path)
        print("✓ Agent loaded successfully")
        print()
        
        # Interactive mode or CLI mode
        if args.video and args.question:
            # CLI mode with provided video and question
            video_path = os.path.abspath(args.video)
            question = args.question
            
            if not os.path.exists(video_path):
                print(f"❌ Video file not found: {video_path}")
                return 1
            
            print(f"🎬 Video: {video_path}")
            print(f"❓ Question: {question}")
            print()
            print("-" * 80)
            print("🤔 Agent is exploring the video...")
            print("-" * 80)
            print()
            
            # Create message with video path context
            message = f"Video path: {video_path}\n\nQuestion: {question}"
            
            # Run agent
            response = agent.run(
                message,
                context={
                    "date": get_date(),
                    "video_path": video_path,
                }
            )
            
            print()
            print("=" * 80)
            print("🎯 Answer:")
            print("=" * 80)
            print(response)
            print()
            
        else:
            # Interactive mode
            print("💡 Interactive Mode")
            print("   Enter video path and question, or 'quit' to exit")
            print()
            
            while True:
                try:
                    # Get video path
                    video_input = input("🎬 Video path (or 'quit'): ").strip()
                    if video_input.lower() in ['quit', 'exit', 'q']:
                        print("👋 Goodbye!")
                        break
                    
                    if not video_input:
                        print("⚠️  Please provide a video path")
                        continue
                    
                    video_path = os.path.abspath(video_input)
                    if not os.path.exists(video_path):
                        print(f"⚠️  Video not found: {video_path}")
                        continue
                    
                    # Get question
                    question = input("❓ Question: ").strip()
                    if not question:
                        print("⚠️  Please provide a question")
                        continue
                    
                    print()
                    print("-" * 80)
                    print("🤔 Agent is exploring the video...")
                    print("-" * 80)
                    print()
                    
                    # Create message
                    message = f"Video path: {video_path}\n\nQuestion: {question}"
                    
                    # Run agent
                    response = agent.run(
                        message,
                        context={
                            "date": get_date(),
                            "video_path": video_path,
                        }
                    )
                    
                    print()
                    print("=" * 80)
                    print("🎯 Answer:")
                    print("=" * 80)
                    print(response)
                    print()
                    print()
                    
                except KeyboardInterrupt:
                    print("\n👋 Goodbye!")
                    break
                except Exception as e:
                    print(f"❌ Error: {e}")
                    logger.exception("Error during interactive session")
                    print()
        
    except Exception as e:
        print(f"❌ Fatal Error: {e}")
        logger.exception("Fatal error")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
