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
Video Understanding Agent with Gemini Official API Client.

This example demonstrates using the custom_llm_client_provider to use
Gemini's official API format with media_resolution support.
"""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent))

from nexau import Agent
from nexau.archs.tracer.adapters.langfuse import LangfuseTracer

from gemini_client import create_gemini_client_provider

# Load environment variables
load_dotenv()

# Unset proxy to avoid connection issues with 10.1.2.1:7890 or similar proxies
# that might fail with large requests (videos/images)
for key in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    if key in os.environ:
        del os.environ[key]

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def main():
    """Run video understanding agent with Gemini client."""
    tracer = None
    
    logger.info("=" * 80)
    logger.info("🎬 Video Understanding Agent with Gemini Official API")
    logger.info("=" * 80)
    logger.info("")
    
    # Check environment variables
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")
    allowed_tools_env = os.getenv("GEMINI_ALLOWED_TOOLS")
    allowed_tool_names = (
        [name.strip() for name in allowed_tools_env.split(",") if name.strip()]
        if allowed_tools_env
        else None
    )
    
    if not api_key or not base_url or not model:
        logger.error("❌ Missing environment variables!")
        logger.error("Required: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL")
        logger.error("")
        logger.error("Example .env:")
        logger.error("  LLM_API_KEY=your-api-key")
        logger.error("  LLM_BASE_URL=http://14.103.60.158:3001")
        logger.error("  LLM_MODEL=gemini-3-flash-preview")
        return
    
    logger.info(f"🔷 Configuration:")
    logger.info(f"   Base URL: {base_url}")
    logger.info(f"   Model: {model}")
    logger.info(f"   API Key: {api_key[:20]}...")
    if allowed_tool_names:
        logger.info(f"   Allowed Gemini tools: {', '.join(allowed_tool_names)}")
    logger.info("")
    
    # Create Gemini client provider
    gemini_provider = create_gemini_client_provider(
        api_key=api_key,
        base_url=base_url,
        model=model,
        media_resolution="MEDIA_RESOLUTION_LOW",  # Reduced to LOW to prevent timeout on large payloads
        allowed_tool_names=allowed_tool_names,
    )
    
    logger.info("✅ Gemini client provider created")
    logger.info("")
    
    # Load agent configuration from YAML
    config_path = Path(__file__).parent / "video_understanding_agent.yaml"
    logger.info(f"📋 Loading agent from: {config_path}")
    
    try:
        from nexau.archs.main_sub.config import AgentConfig
        
        # Load agent config
        agent_config = AgentConfig.from_yaml(config_path=config_path)
        
        # Initialize optional Langfuse tracer and add to config
        if os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                tracer = LangfuseTracer()
                agent_config.tracers = [tracer]
                logger.info("✅ Langfuse tracer initialized")
            except Exception as e:
                logger.warning(f"⚠️ Failed to initialize Langfuse tracer: {e}")
        
        # Create agent instance
        agent = Agent(config=agent_config)
        logger.info("✅ Agent loaded successfully")
        logger.info("")
    except Exception as e:
        logger.error(f"❌ Failed to load agent: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Interactive loop
    logger.info("=" * 80)
    logger.info("🎥 Video Understanding Agent Ready!")
    logger.info("=" * 80)
    logger.info("")
    logger.info("Commands:")
    logger.info("  - Enter video path or question")
    logger.info("  - Type 'quit' or 'exit' to stop")
    logger.info("  - Press Ctrl+C to stop")
    logger.info("")
    
    # Example prompts
    logger.info("📝 Example prompts:")
    logger.info("  - Analyze the video at /path/to/video.mp4")
    logger.info("  - What happens in the video between 0:30 and 1:00?")
    logger.info("  - Describe the main actions in this video")
    logger.info("")
    
    try:
        while True:
            try:
                user_input = input("👤 You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() in ["quit", "exit", "q"]:
                    logger.info("👋 Goodbye!")
                    break
                
                logger.info("")
                logger.info("🤖 Agent thinking...")
                logger.info("")
                
                # Run agent with Gemini client
                response = agent.run(
                    user_input,
                    custom_llm_client_provider=gemini_provider,
                    context={"date": "2026-01-09"}
                )
                
                logger.info("")
                logger.info("=" * 80)
                logger.info("🤖 Agent Response:")
                logger.info("=" * 80)
                print(response)
                logger.info("")
                
            except KeyboardInterrupt:
                logger.info("\n👋 Interrupted by user")
                break
            except Exception as e:
                logger.error(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
                logger.info("")
                
    finally:
        if tracer:
            tracer.flush()
            logger.info("✅ Tracer flushed")


if __name__ == "__main__":
    main()
