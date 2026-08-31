#!/usr/bin/env python3
"""
Simple test script to verify Gemini Tool Calling via REST API.
Does not involve large payloads like video/images to isolate the issue.
"""
import logging
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from nexsight.gemini_client import GeminiClient

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def test_tool_calling():
    load_dotenv()
    
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")
    
    print(f"Testing with Model: {model}")
    print(f"Base URL: {base_url}")
    
    client = GeminiClient(api_key=api_key, base_url=base_url, model=model)
    
    # Define a simple weather tool
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City name"},
                    },
                    "required": ["location"]
                }
            }
        }
    ]
    
    messages = [
        {"role": "user", "content": "What is the weather in Shanghai right now?"}
    ]
    
    logger.info("🚀 Sending request with Tool definition...")
    try:
        response = client.create(messages, tools=tools)
        
        logger.info("✅ Response Received!")
        logger.info(f"Stop Reason: {response.choices[0].finish_reason}")
        
        msg = response.choices[0].message
        if msg.tool_calls:
            logger.info(f"🛠️  Tool Calls: {len(msg.tool_calls)}")
            for tc in msg.tool_calls:
                logger.info(f"   - Name: {tc.function.name}")
                logger.info(f"   - Args: {tc.function.arguments}")
        else:
            logger.info(f"📝 Content: {msg.content}")
            
    except Exception as e:
        logger.error(f"❌ Error: {e}")

if __name__ == "__main__":
    test_tool_calling()
