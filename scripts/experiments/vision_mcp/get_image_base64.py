import base64
import requests
import json

def run_ocr(image_path):
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode()
    
    # The MCP server might be running and exposed via tools
    # But here I'll try to use the tool directly if I can, 
    # or write a script that would interact with it if it was a standard API.
    # Since I'm an agent, I should use the TOOL provided in the environment.
    
    return image_data

if __name__ == "__main__":
    img_path = "/gpfs/users/guopinxue/codes/NexVideoAgent/examples/video_understanding_agent/vision_expert_models_mcp/test_ocr.png"
    print(run_ocr(img_path))
