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

"""Test script for Gemini Client."""

import base64
import logging
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from nexsight.gemini_client import GeminiClient

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_connection():
    """Test basic connection to Gemini API."""
    
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")
    
    logger.info("=" * 80)
    logger.info("🧪 Testing Gemini Client Connection")
    logger.info("=" * 80)
    logger.info(f"Base URL: {base_url}")
    logger.info(f"Model: {model}")
    logger.info(f"API Key: {api_key[:20]}..." if api_key else "None")
    logger.info("")
    
    if not api_key or not base_url or not model:
        logger.error("❌ Missing environment variables!")
        logger.error("Please set: LLM_API_KEY, LLM_BASE_URL, LLM_MODEL")
        return False
    
    # Create client
    try:
        client = GeminiClient(
            api_key=api_key,
            base_url=base_url,
            model=model,
            media_resolution="MEDIA_RESOLUTION_HIGH"
        )
        logger.info(f"✅ Client created successfully")
        logger.info(f"📍 API URL: {client.api_url}")
        logger.info("")
        
    except Exception as e:
        logger.error(f"❌ Failed to create client: {e}")
        return False
    
    # Test 1: Simple text message
    logger.info("=" * 80)
    logger.info("📝 Test 1: Simple Text Message")
    logger.info("=" * 80)
    
    try:
        messages = [
            {"role": "user", "content": "Say 'Hello from Gemini!' in one short sentence."}
        ]
        
        response = client.create(messages)
        logger.info(f"✅ Response received:")
        logger.info(f"   Model: {response.model}")
        logger.info(f"   Content: {response.choices[0].message.content}")
        logger.info(f"   Finish Reason: {response.choices[0].finish_reason}")
        logger.info("")
        
    except Exception as e:
        logger.error(f"❌ Test 1 failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 2: Message with image (if available)
    logger.info("=" * 80)
    logger.info("🖼️ Test 2: Message with Image")
    logger.info("=" * 80)
    
    # Try to find a test image
    test_image_paths = [
        Path(__file__).parent / "test_images" / "detailed_scene.png",
        Path(__file__).parent.parent / "think_with_image_agent" / "test_images" / "detailed_scene.png",
        Path(__file__).parent.parent.parent / "examples" / "think_with_image_agent" / "test_images" / "detailed_scene.png",
    ]
    
    test_image_path = None
    for path in test_image_paths:
        if path.exists():
            test_image_path = path
            break
    
    if test_image_path and test_image_path.exists():
        try:
            # Read and encode image
            with open(test_image_path, "rb") as f:
                img_data = base64.b64encode(f.read()).decode("utf-8")
            
            # Detect mime type
            suffix = test_image_path.suffix.lower()
            mime_types = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".webp": "image/webp",
            }
            mime_type = mime_types.get(suffix, "image/jpeg")
            
            # Create data URL
            data_url = f"data:{mime_type};base64,{img_data}"
            
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image in one sentence."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                                "detail": "high"  # This will map to MEDIA_RESOLUTION_HIGH
                            }
                        }
                    ]
                }
            ]
            
            logger.info(f"📷 Using test image: {test_image_path}")
            response = client.create(messages)
            logger.info(f"✅ Response received:")
            logger.info(f"   Content: {response.choices[0].message.content}")
            logger.info("")
            
        except Exception as e:
            logger.error(f"❌ Test 2 failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        logger.warning("⚠️ No test image found, skipping image test")
        logger.info("")
    
    # Test 3: Multiple images (24 images)
    logger.info("=" * 80)
    logger.info("🖼️✨ Test 3: Multiple Images (24 images)")
    logger.info("=" * 80)
    
    # Find test images directory
    test_images_dir = None
    test_dirs = [
        Path(__file__).parent / "test_images",
        Path(__file__).parent.parent / "think_with_image_agent" / "test_images",
        Path(__file__).parent.parent.parent / "examples" / "think_with_image_agent" / "test_images",
    ]
    
    for test_dir in test_dirs:
        if test_dir.exists():
            test_images_dir = test_dir
            break
    
    if test_images_dir:
        try:
            # Get available test images
            available_images = [
                test_images_dir / "detailed_scene.png",
                test_images_dir / "count_birds.png",
                test_images_dir / "find_difference.png",
                test_images_dir / "small_text_challenge.png",
            ]
            available_images = [img for img in available_images if img.exists()]
            
            if not available_images:
                logger.warning("⚠️ No test images found in directory, skipping multi-image test")
            else:
                logger.info(f"📁 Found {len(available_images)} test images in: {test_images_dir}")
                
                # Create 24 images by repeating available ones
                image_contents = []
                for i in range(24):
                    img_path = available_images[i % len(available_images)]
                    
                    # Read and encode image
                    with open(img_path, "rb") as f:
                        img_data = base64.b64encode(f.read()).decode("utf-8")
                    
                    # Detect mime type
                    suffix = img_path.suffix.lower()
                    mime_types = {
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".png": "image/png",
                        ".webp": "image/webp",
                    }
                    mime_type = mime_types.get(suffix, "image/jpeg")
                    
                    # Create data URL
                    data_url = f"data:{mime_type};base64,{img_data}"
                    
                    image_contents.append({
                        "type": "image_url",
                        "image_url": {
                            "url": data_url,
                            "detail": "high"
                        }
                    })
                
                # Create message with all images
                content_parts = [{"type": "text", "text": "I'm sending you 24 images. Please tell me how many unique different images you can identify, and briefly describe what you see."}]
                content_parts.extend(image_contents)
                
                messages = [
                    {
                        "role": "user",
                        "content": content_parts
                    }
                ]
                
                logger.info(f"🚀 Sending request with 24 images...")
                response = client.create(messages)
                logger.info(f"✅ Response received:")
                logger.info(f"   Content: {response.choices[0].message.content}")
                logger.info("")
                
        except Exception as e:
            logger.error(f"❌ Test 3 failed: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        logger.warning("⚠️ Test images directory not found, skipping multi-image test")
        logger.info("")
    
    logger.info("=" * 80)
    logger.info("✅ All tests passed!")
    logger.info("=" * 80)
    
    return True


if __name__ == "__main__":
    success = test_connection()
    sys.exit(0 if success else 1)
