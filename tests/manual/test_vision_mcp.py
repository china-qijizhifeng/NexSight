#!/usr/bin/env python3
"""
Test script for Vision Expert Models MCP Server

Tests OCR, object detection, depth estimation, and optical flow capabilities.
"""

import asyncio
import sys
import os
from pathlib import Path

# Allow running the manual test directly from a source checkout.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from nexau import Agent

async def test_vision_mcp():
    """Test Vision MCP server with both OCR and object detection"""
    
    print("=" * 60)
    print("🧪 Vision Expert Models MCP Test")
    print("=" * 60)
    
    missing = [name for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL") if not os.getenv(name)]
    if missing:
        raise RuntimeError(f"Set these environment variables before running the manual test: {', '.join(missing)}")
    
    # Load agent from yaml
    yaml_path = PROJECT_ROOT / "configs" / "agents" / "video_understanding_agent.yaml"
    print(f"📋 Loading agent configuration from {yaml_path}...")
    
    # Initialize agent in a separate thread if we are already in an async loop to avoid conflicts
    # or just instantiate it here since we patched Agent to handle it.
    agent = Agent.from_yaml(yaml_path)
    print("✓ Agent loaded successfully")
    
    fixture_dir = PROJECT_ROOT / "tests" / "fixtures" / "images"
    
    # Test 1: OCR on text image
    print("\n📝 Test 1: OCR on text image")
    print("-" * 60)
    
    ocr_image_path = fixture_dir / "small_text_challenge.png"
    
    ocr_prompt = f"""
I have an image at: {ocr_image_path}

Please use the run_ocr_model tool to extract text from this image.
Pass the image path directly as the tool argument 'image_path'.
"""
    
    try:
        print("🔍 Running OCR test...")
        result = agent.run(ocr_prompt)
        print(f"✅ OCR Result:\n{result}")
    except Exception as e:
        print(f"❌ OCR test failed: {e}")
    
    # Test 2: Object detection
    print("\n🎯 Test 2: Object Detection")
    print("-" * 60)
    
    detect_image_path = fixture_dir / "detailed_scene.png"
    
    detection_prompt = f"""
I have an image at: {detect_image_path}

Please use the run_object_detect_model tool to detect objects in this image.
Look for: cats, dogs, people, furniture.
Pass the image path directly as the tool argument 'image_path'.
"""
    
    try:
        print("🔍 Running object detection test...")
        result = agent.run(detection_prompt)
        print(f"✅ Detection Result:\n{result}")
    except Exception as e:
        print(f"❌ Detection test failed: {e}")
    
    # Test 3: Depth Estimation
    print("\n🌊 Test 3: Depth Estimation")
    print("-" * 60)
    
    # Re-initialize agent to avoid context accumulation
    print("📋 Re-initializing agent for fresh context...")
    agent = Agent.from_yaml(yaml_path)
    
    # Use the same detect image for depth test (it should have objects at various depths)
    depth_image_path = detect_image_path
    
    depth_prompt = f"""
I have an image at: {depth_image_path}

Please use the run_depth_estimation_model tool to analyze the depth in this image.
Is the man in the yellow shirt in front of the woman in the black dress?
Pass the image path directly as the tool argument 'image_path'.
"""
    
    try:
        print("🔍 Running depth estimation test...")
        result = agent.run(depth_prompt)
        print(f"✅ Depth Estimation Result:\n{result}")
    except Exception as e:
        print(f"❌ Depth estimation test failed: {e}")
    
    # Test 4: Optical Flow (RAFT)
    print("\n🌊 Test 4: Optical Flow (RAFT)")
    print("-" * 60)
    
    # Re-initialize agent to avoid context accumulation
    print("📋 Re-initializing agent for fresh context...")
    agent = Agent.from_yaml(yaml_path)
    
    # Use real consecutive video frames for testing
    frame1_path = os.getenv("VISION_MCP_TEST_FRAME_1", "/path/to/frame_0016.png")
    frame2_path = os.getenv("VISION_MCP_TEST_FRAME_2", "/path/to/frame_0021.png")
    
    print(f"🎬 Using test frames:")
    print(f"   Frame 1: {frame1_path}")
    print(f"   Frame 2: {frame2_path}")
    
    flow_prompt = f"""
I have two consecutive video frames:
- Frame 1: {frame1_path}
- Frame 2: {frame2_path}

Please use the run_optical_flow_model tool to analyze the motion between these two frames.
Pass image_path_1 as the first frame and image_path_2 as the second frame.
"""
    
    try:
        print("🔍 Running optical flow test...")
        result = agent.run(flow_prompt)
        print(f"✅ Optical Flow Result:\n{result}")
    except Exception as e:
        print(f"❌ Optical flow test failed: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    # Run the async test
    asyncio.run(test_vision_mcp())
