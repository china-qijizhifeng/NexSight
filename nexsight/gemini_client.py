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

"""Gemini Official API Client for nexau framework."""

import json
import logging
import re
from typing import Any, Sequence

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class GeminiClient:
    """
    Gemini Official API Client wrapper for nexau.
    
    Supports:
    - Custom base_url (not just official Google API)
    - media_resolution parameter for images
    - Converts between OpenAI format (nexau) and Gemini format
    
    Example usage:
        client = GeminiClient(
            api_key="your-key",
            base_url="https://your-gemini-compatible-endpoint",
            model="gemini-3-flash-preview"
        )
    """
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1alpha",
        model: str = "gemini-3-flash-preview",
        media_resolution: str = "MEDIA_RESOLUTION_HIGH",
        timeout: int = 300,
        max_retries: int = 3,
        allowed_tool_names: Sequence[str] | None = None,
        max_function_description_length: int = 1024,
        max_parameter_description_length: int = 512,
        include_thought_summaries: bool = False,
        thinking_level: str | None = None,
        thinking_budget: int | None = None,
        **kwargs
    ):
        """
        Initialize Gemini client.
        
        Args:
            api_key: Gemini API key (or proxy key)
            base_url: Base URL without /models/ path
            model: Model name (e.g., gemini-3-flash-preview)
            media_resolution: Default media resolution level
                - MEDIA_RESOLUTION_LOW
                - MEDIA_RESOLUTION_MEDIUM  
                - MEDIA_RESOLUTION_HIGH
            timeout: Request timeout in seconds
            max_retries: Max retries for connection errors (requests level)
            allowed_tool_names: Optional whitelist of tool/function names sent to Gemini
            max_function_description_length: Maximum characters for tool descriptions
            max_parameter_description_length: Maximum characters for parameter descriptions
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.media_resolution = media_resolution
        self.timeout = timeout
        self.allowed_tool_names = set(allowed_tool_names) if allowed_tool_names else None
        self.max_function_description_length = max_function_description_length
        self.max_parameter_description_length = max_parameter_description_length
        self.include_thought_summaries = include_thought_summaries
        self.thinking_level = thinking_level
        self.thinking_budget = thinking_budget
        
        # Setup session with retry
        self.session = requests.Session()
        # Avoid inheriting environment proxy settings (e.g. HTTP_PROXY) which can
        # break connectivity in cluster environments.
        self.session.trust_env = False
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[400, 429, 500, 502, 503, 504],
            allowed_methods=["POST"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        
        # Construct full URL: base_url + /v1beta/models/ + model + :generateContent
        # Handle different URL patterns
        if "/models/" in self.base_url:
            # URL already contains /models/, just append model and action
            self.api_url = f"{self.base_url}/{self.model}:generateContent"
        elif self.base_url.endswith("/v1"):
            # URL is like http://host:port/v1, append beta/models/...
            self.api_url = f"{self.base_url}beta/models/{self.model}:generateContent"
        elif self.base_url.endswith("/v1/"):
            # URL is like http://host:port/v1/, append beta/models/...
            self.api_url = f"{self.base_url.rstrip('/')}beta/models/{self.model}:generateContent"
        else:
            # Default: assume base_url is just http://host:port
            self.api_url = f"{self.base_url}/v1beta/models/{self.model}:generateContent"
        
        logger.info(f"🔷 Gemini Client initialized with URL: {self.api_url}")
    
    @property
    def chat(self):
        """Mock OpenAI-like structure for nexau compatibility."""
        return self
    
    @property
    def completions(self):
        """Mock OpenAI-like structure for nexau compatibility."""
        return self
    
    def create(self, messages: list[dict], **kwargs) -> Any:
        """
        Create a completion (OpenAI-compatible interface).
        
        Args:
            messages: OpenAI-format messages
            **kwargs: Additional OpenAI parameters (tools, tool_choice, etc.)
        
        Returns:
            Mock OpenAI response object
        """
        # Convert OpenAI format to Gemini format
        gemini_request = self._convert_to_gemini_format(messages)
        
        # Convert and add tools if provided
        tools = kwargs.get("tools")
        if tools:
            gemini_tools = self._convert_tools_to_gemini_format(tools)
            if gemini_tools:
                gemini_request["tools"] = gemini_tools

        generation_config = self._build_generation_config(kwargs)
        if generation_config:
            gemini_request["generationConfig"] = generation_config
        
        # Log request for debugging
        logger.debug(f"🔷 Gemini API Request: {json.dumps(gemini_request, indent=2, ensure_ascii=False)}")
        
        # Call Gemini API
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        
        try:
            response = self.session.post(
                self.api_url,
                json=gemini_request,
                headers=headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            gemini_response = response.json()
            
            logger.info(f"🔷 Gemini API Response (DEBUG): {json.dumps(gemini_response, indent=2, ensure_ascii=False)}")
            
        except requests.exceptions.RetryError as e:
            last_response = getattr(e, "last_response", None)
            if last_response is not None:
                logger.error(
                    "❌ Gemini API Retry Error: status=%s body=%s",
                    last_response.status_code,
                    last_response.text,
                )
            else:
                logger.error(f"❌ Gemini API Retry Error: {e}")
            raise
        except requests.exceptions.HTTPError as e:
            logger.error(f"❌ Gemini API HTTP Error: {e}")
            _body = e.response.text if e.response is not None else 'No response'
            logger.error(f"Response: {_body}")
            try:
                import os as _os
                with open("/tmp/gemini_400_body.txt","a") as _f:
                    _f.write(f"status={getattr(e.response,'status_code','?')} url={self.api_url}\n{_body}\n---\n")
            except Exception:
                pass
            raise
        except Exception as e:
            logger.error(f"❌ Gemini API Error: {e}")
            raise
        
        # Convert Gemini response to OpenAI format
        return self._convert_to_openai_response(gemini_response)
    
    def _convert_to_gemini_format(self, messages: list[dict]) -> dict:
        """
        Convert OpenAI-format messages to Gemini contents format.
        
        OpenAI format:
            [{"role": "user", "content": ...}, {"role": "assistant", "tool_calls": ...}, {"role": "tool", ...}]
        
        Gemini format:
            {"contents": [{"role": "user", "parts": [...]}, {"role": "model", "parts": [...]}]}
        """
        gemini_contents = []
        system_instruction = None
        
        # Track tool_call_id -> function_name mapping for tool responses
        tool_id_to_name = {}
        
        # First pass: map tool IDs to names from assistant messages
        for msg in messages:
            if msg.get("role") == "assistant" and "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    tool_id_to_name[tc["id"]] = tc["function"]["name"]

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")
            
            # Handle system message separately
            if role == "system":
                if isinstance(content, str):
                    system_instruction = {"parts": [{"text": content}]}
                continue
            
            parts = []
            
            # 1. Handle text/image content (User or Assistant)
            if role in ["user", "assistant"]:
                # Handle string content
                if isinstance(content, str):
                    if content.strip():
                        parts.append({"text": content})
                
                # Handle multimodal content (text + images)
                elif isinstance(content, list):
                    for item in content:
                        item_type = item.get("type")
                        
                        if item_type == "text":
                            text = item.get("text", "")
                            if text.strip():
                                parts.append({"text": text})
                        
                        elif item_type == "image_url":
                            image_part = self._convert_image_to_gemini(item)
                            if image_part:
                                parts.append(image_part)

            # 2. Handle Tool Calls (Assistant only)
            if role == "assistant" and "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    func_name = tc["function"]["name"]
                    func_args_str = tc["function"]["arguments"]
                    try:
                        func_args = json.loads(func_args_str)
                    except json.JSONDecodeError:
                        func_args = {} # fallback or handle error
                    
                    parts.append({
                        "functionCall": {
                            "name": func_name,
                            "args": func_args
                        }
                    })

            # 3. Handle Tool Responses (Role: tool)
            if role == "tool":
                tool_call_id = msg.get("tool_call_id")
                func_name = tool_id_to_name.get(tool_call_id)
                
                if func_name:
                    response_text = self._format_tool_response(func_name, content)
                    parts.append({"text": response_text})
            
            # Add to contents if we have parts
            if parts:
                # Gemini roles: 'user' or 'model'. 
                # Tool responses are typically sent as 'user' role (or 'function' in some contexts, but 'user' works for REST)
                # Actually, strictly mimicking conversation:
                # User -> Model (Call) -> User (Response) -> ...
                if role == "assistant":
                    gemini_role = "model"
                else:
                    gemini_role = "user"
                
                gemini_contents.append({
                    "role": gemini_role,
                    "parts": parts
                })
        
        # Build final request
        request_data = {"contents": gemini_contents}
        
        # Add system instruction if present
        if system_instruction:
            request_data["systemInstruction"] = system_instruction
            
        # Add safety settings to reduce blocking
        request_data["safetySettings"] = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        return request_data
    
    def _convert_image_to_gemini(self, image_item: dict) -> dict | None:
        """
        Convert OpenAI image_url format to Gemini inline_data format.
        
        Args:
            image_item: {"type": "image_url", "image_url": {"url": "data:...", "detail": "high"}}
        
        Returns:
            Gemini format: {"inline_data": {"mime_type": "...", "data": "..."}, "media_resolution": {...}}
        """
        image_url_obj = image_item.get("image_url", {})
        
        if isinstance(image_url_obj, str):
            image_url = image_url_obj
            detail = "auto"
        else:
            image_url = image_url_obj.get("url", "")
            detail = image_url_obj.get("detail", "auto")
        
        if not image_url:
            return None
        
        # Parse data URL
        if image_url.startswith("data:"):
            mime_type, base64_data = self._parse_data_url(image_url)
            if not base64_data:
                logger.warning(f"⚠️ Failed to parse data URL: {image_url[:100]}...")
                return None
            
            # Determine media resolution based on detail hint
            media_res = self._get_media_resolution(detail)

            return {
                "inline_data": {
                    "mime_type": mime_type,
                    "data": base64_data,
                },
                "media_resolution": {"level": media_res}
            }
        else:
            # HTTP(S) URL - Gemini supports file URIs but needs File API
            logger.warning(f"⚠️ HTTP image URLs not directly supported, need File API: {image_url}")
            return None
    
    def _parse_data_url(self, data_url: str) -> tuple[str, str]:
        """
        Parse data URL to extract mime type and base64 data.
        
        Format: data:image/jpeg;base64,/9j/4AAQSkZJRg...
        
        Returns:
            (mime_type, base64_data)
        """
        try:
            # Remove whitespace
            data_url = data_url.strip()
            
            # Split by comma
            if "," not in data_url:
                return "image/jpeg", ""
            
            header, data = data_url.split(",", 1)
            
            # Extract mime type
            mime_type = "image/jpeg"  # default
            if header.startswith("data:"):
                parts = header[5:].split(";")
                if parts[0]:
                    mime_type = parts[0]
            
            # Clean base64 data (remove any whitespace/newlines)
            data = "".join(data.split())
            
            # Handle accidental quoting
            if (data.startswith("b'") and data.endswith("'")) or \
               (data.startswith('b"') and data.endswith('"')):
                data = data[2:-1]
            
            return mime_type, data
            
        except Exception as e:
            logger.error(f"❌ Failed to parse data URL: {e}")
            return "image/jpeg", ""
            
    def _get_media_resolution(self, detail: str) -> str:
        """
        Map OpenAI detail parameter to Gemini media_resolution.
        
        Args:
            detail: "low" | "high" | "auto"
        
        Returns:
            Gemini media resolution level
        """
        if detail == "high":
            return "MEDIA_RESOLUTION_HIGH"
        elif detail == "low":
            return "MEDIA_RESOLUTION_LOW"
        else:
            # Default to high for auto
            return self.media_resolution

    def _build_generation_config(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Build Gemini generationConfig from OpenAI-style kwargs.

        Supported mappings:
        - temperature -> temperature
        - max_tokens -> maxOutputTokens
        - top_p -> topP
        - top_k -> topK
        """
        generation_config: dict[str, Any] = {}

        temperature = kwargs.get("temperature")
        if temperature is not None:
            generation_config["temperature"] = temperature

        max_tokens = kwargs.get("max_tokens")
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = max_tokens

        top_p = kwargs.get("top_p")
        if top_p is not None:
            generation_config["topP"] = top_p

        top_k = kwargs.get("top_k")
        if top_k is not None:
            generation_config["topK"] = top_k

        include_thoughts = kwargs.get("include_thought_summaries", self.include_thought_summaries)
        thinking_level = kwargs.get("thinking_level", self.thinking_level)
        thinking_budget = kwargs.get("thinking_budget", self.thinking_budget)
        thinking_config: dict[str, Any] = {}
        if include_thoughts:
            thinking_config["includeThoughts"] = True
        if thinking_level is not None:
            thinking_config["thinkingLevel"] = thinking_level
        if thinking_budget is not None:
            thinking_config["thinkingBudget"] = thinking_budget
        if thinking_config:
            generation_config["thinkingConfig"] = thinking_config

        return generation_config
    

    def _convert_tools_to_gemini_format(self, openai_tools: list[dict]) -> list[dict]:
        """
        Convert OpenAI tools format to Gemini tools format.
        
        OpenAI format:
            [{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}]
        
        Gemini format:
            [{"functionDeclarations": [{"name": "...", "description": "...", "parameters": {...}}]}]
        """
        function_declarations = []
        
        for tool in openai_tools:
            if tool.get("type") == "function":
                func = tool.get("function", {})
                func_name = func.get("name", "")

                if self.allowed_tool_names and func_name not in self.allowed_tool_names:
                    logger.debug(f"⚙️ Skipping tool '{func_name}' (not in allowlist)")
                    continue

                declaration = {
                    "name": func_name,
                }

                description = func.get("description")
                if description:
                    declaration["description"] = self._clean_description(
                        description,
                        self.max_function_description_length,
                    )
                
                # Convert parameters schema
                params = func.get("parameters")
                if params:
                    # Deep copy to avoid modifying original
                    gemini_params = json.loads(json.dumps(params))
                    gemini_params = self._sanitize_parameters_schema(gemini_params)
                    # Ensure generic 'object' type is uppercased for Gemini if needed, 
                    # but modern Gemini API is tolerant. 
                    # Main thing is to ensure no unsupported fields.
                    declaration["parameters"] = gemini_params
                
                function_declarations.append(declaration)
        
        if function_declarations:
            return [{"functionDeclarations": function_declarations}]
        return []
    
    def _convert_to_openai_response(self, gemini_response: dict) -> Any:
        """
        Convert Gemini response to OpenAI format (mock object).
        
        Gemini format:
            {"candidates": [{"content": {"parts": [{"text": "..."}, {"functionCall": {...}}], "role": "model"}}]}
        
        OpenAI format:
            {"choices": [{"message": {"content": "...", "role": "assistant", "tool_calls": [...]}}]}
        """
        # Extract text, thought summary, and function calls from Gemini response
        text = ""
        reasoning_content = None
        tool_calls = []
        finish_reason = "stop"
        
        if "candidates" in gemini_response:
            candidates = gemini_response["candidates"]
            if candidates:
                candidate = candidates[0]
                
                # Extract content
                if "content" in candidate:
                    content = candidate["content"]
                    parts = content.get("parts", [])
                    
                    text_parts = []
                    thought_parts = []
                    for i, part in enumerate(parts):
                        if "text" in part:
                            part_text = part["text"]
                            if part.get("thought") is True:
                                thought_parts.append(part_text)
                            else:
                                text_parts.append(part_text)
                        elif "functionCall" in part:
                            func_call = part["functionCall"]
                            tool_calls.append({
                                "id": f"call_{i}_{hash(func_call.get('name', '')) % 10000}",
                                "type": "function",
                                "function": {
                                    "name": func_call.get("name", ""),
                                    "arguments": json.dumps(func_call.get("args", {}))
                                }
                            })
                    
                    text = "".join(text_parts)
                    if thought_parts:
                        reasoning_content = "".join(thought_parts)
                
                # Extract finish reason
                finish_reason_map = {
                    "STOP": "stop",
                    "MAX_TOKENS": "length",
                    "SAFETY": "content_filter",
                    "RECITATION": "content_filter",
                    "OTHER": "stop",
                    "MALFORMED_FUNCTION_CALL": "stop",  # Handle malformed function call
                }
                gemini_finish = candidate.get("finishReason", "STOP")
                finish_reason = finish_reason_map.get(gemini_finish, "stop")
                
                # If we got MALFORMED_FUNCTION_CALL, try to parse from finishMessage
                if gemini_finish == "MALFORMED_FUNCTION_CALL":
                    finish_message = candidate.get("finishMessage", "")
                    parsed_call = self._parse_malformed_function_call(finish_message)
                    if parsed_call:
                        tool_calls.append(parsed_call)
                        finish_reason = "tool_calls"
        
        # Create mock OpenAI response
        class MockToolCallFunction:
            def __init__(self, name: str, arguments: str):
                self.name = name
                self.arguments = arguments
        
        class MockToolCall:
            def __init__(self, id: str, type: str, function: MockToolCallFunction):
                self.id = id
                self.type = type
                self.function = function
        
        class MockMessage:
            def __init__(
                self,
                content: str,
                role: str = "assistant",
                tool_calls_data: list = None,
                reasoning_content_value: str | None = None,
            ):
                self.content = content if content else None
                self.role = role
                self.reasoning_content = reasoning_content_value
                if tool_calls_data:
                    self.tool_calls = [
                        MockToolCall(
                            tc["id"],
                            tc["type"],
                            MockToolCallFunction(tc["function"]["name"], tc["function"]["arguments"])
                        )
                        for tc in tool_calls_data
                    ]
                else:
                    self.tool_calls = None
        
        class MockChoice:
            def __init__(self, message: MockMessage, finish_reason: str):
                self.message = message
                self.finish_reason = finish_reason
                self.index = 0
        
        class MockResponse:
            def __init__(
                self,
                text: str,
                finish_reason: str,
                model: str,
                tool_calls: list,
                reasoning_content_value: str | None,
            ):
                self.choices = [
                    MockChoice(
                        MockMessage(
                            text,
                            tool_calls_data=tool_calls,
                            reasoning_content_value=reasoning_content_value,
                        ),
                        finish_reason,
                    )
                ]
                self.model = model
                self.id = f"gemini-{hash(text) % 10000}"
                self.created = 0
                self.object = "chat.completion"
                self.usage = None
            
            def __enter__(self):
                """Support context manager protocol."""
                return self
            
            def __exit__(self, exc_type, exc_val, exc_tb):
                """Support context manager protocol."""
                return False
        
        return MockResponse(text, finish_reason, self.model, tool_calls, reasoning_content)

    def _clean_description(self, text: str, max_length: int) -> str:
        """Normalize whitespace and trim overly long descriptions."""
        if not isinstance(text, str):
            return ""
        normalized = re.sub(r"\s+", " ", text).strip()
        if max_length and len(normalized) > max_length:
            return normalized[: max_length - 3].rstrip() + "..."
        return normalized

    def _sanitize_parameters_schema(self, schema: Any) -> Any:
        """Recursively sanitize parameter schema to keep Gemini-compatible fields."""
        if isinstance(schema, dict):
            sanitized: dict[str, Any] = {}
            unsupported_keys = {
                "additionalProperties",
                "patternProperties",
                "unevaluatedProperties",
                "propertyNames",
                "$schema",
                "$id",
                "$defs",
                "definitions",
                "examples",
                "example",
                "deprecated",
                "readOnly",
                "writeOnly",
            }
            for key, value in schema.items():
                if isinstance(key, str) and key.startswith("$"):
                    continue
                if key in unsupported_keys:
                    continue
                if key == "description" and isinstance(value, str):
                    sanitized[key] = self._clean_description(
                        value,
                        self.max_parameter_description_length,
                    )
                    continue
                sanitized[key] = self._sanitize_parameters_schema(value)
            return sanitized
        if isinstance(schema, list):
            return [self._sanitize_parameters_schema(item) for item in schema]
        return schema

    def _format_tool_response(self, func_name: str | None, content: Any) -> str:
        """Format tool output as text for Gemini user messages."""
        if isinstance(content, str):
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = content
        else:
            parsed = content

        if not isinstance(parsed, (dict, list)):
            parsed = {"result": parsed}

        safe_func = func_name or "tool"
        serialized = json.dumps(parsed, ensure_ascii=False)
        return f"[Tool: {safe_func}] {serialized}"

    def _parse_malformed_function_call(self, finish_message: str) -> dict | None:
        """
        Parse malformed function call from Gemini's finishMessage.
        
        Examples of malformed messages:
            "Malformed function call: call:video_understanding_agent:get_video_metadata{video_path: \"/path/to/video.mp4\"}"
            "Malformed function call: call:video_understanding.get_video_metadata(video_path='/path/to/video.mp4')"
        
        Returns:
            OpenAI-style tool call dict or None if parsing fails
        """
        if not finish_message or "Malformed function call:" not in finish_message:
            return None
        
        try:
            # Extract the function call part after "Malformed function call:"
            call_part = finish_message.split("Malformed function call:", 1)[1].strip()
            
            # Try different patterns
            # Pattern 1: call:agent_name:function_name{args} or call:agent_name.function_name{args}
            # Pattern 2: call:agent_name:function_name(args) or call:agent_name.function_name(args)
            
            func_name = None
            args_dict = {}
            
            # Remove "call:" prefix if present
            if call_part.startswith("call:"):
                call_part = call_part[5:]
            
            # Find function name and args
            # Try to find { or ( for args start
            brace_idx = call_part.find("{")
            paren_idx = call_part.find("(")
            
            if brace_idx == -1 and paren_idx == -1:
                logger.warning(f"⚠️ Cannot find args in malformed call: {finish_message}")
                return None
            
            if brace_idx != -1 and (paren_idx == -1 or brace_idx < paren_idx):
                # Args in braces {key: value}
                func_name = call_part[:brace_idx].strip()
                args_str = call_part[brace_idx:]
                args_dict = self._parse_json_like_args(args_str)
            else:
                # Args in parens (key=value)
                func_name = call_part[:paren_idx].strip()
                args_str = call_part[paren_idx:]
                args_dict = self._parse_python_like_args(args_str)
            
            # Clean up function name (remove agent prefix if any)
            if ":" in func_name:
                func_name = func_name.split(":")[-1]
            if "." in func_name:
                func_name = func_name.split(".")[-1]
            
            if func_name and args_dict is not None:
                logger.info(f"🔧 Parsed malformed function call: {func_name}({args_dict})")
                return {
                    "id": f"call_malformed_{hash(func_name) % 10000}",
                    "type": "function",
                    "function": {
                        "name": func_name,
                        "arguments": json.dumps(args_dict)
                    }
                }
                
        except Exception as e:
            logger.warning(f"⚠️ Failed to parse malformed function call: {e}")
        
        return None
    
    def _parse_json_like_args(self, args_str: str) -> dict | None:
        """Parse JSON-like args: {key: "value", key2: value2}"""
        try:
            # Try direct JSON parse first
            return json.loads(args_str)
        except json.JSONDecodeError:
            pass
        
        try:
            # Try to fix common issues and parse
            # Remove outer braces
            args_str = args_str.strip()
            if args_str.startswith("{") and args_str.endswith("}"):
                args_str = args_str[1:-1]
            
            result = {}
            # Simple key: value parsing
            parts = args_str.split(",")
            for part in parts:
                if ":" in part:
                    key, value = part.split(":", 1)
                    key = key.strip().strip('"').strip("'")
                    value = value.strip().strip('"').strip("'")
                    result[key] = value
            return result
        except Exception:
            return {}
    
    def _parse_python_like_args(self, args_str: str) -> dict | None:
        """Parse Python-like args: (key='value', key2=value2)"""
        try:
            # Remove outer parens
            args_str = args_str.strip()
            if args_str.startswith("(") and args_str.endswith(")"):
                args_str = args_str[1:-1]
            
            result = {}
            # Simple key=value parsing
            # Handle quoted values properly
            current_key = ""
            current_value = ""
            in_quotes = False
            quote_char = None
            collecting_value = False
            
            i = 0
            while i < len(args_str):
                char = args_str[i]
                
                if char in ('"', "'") and not in_quotes:
                    in_quotes = True
                    quote_char = char
                elif char == quote_char and in_quotes:
                    in_quotes = False
                    quote_char = None
                elif char == "=" and not in_quotes and not collecting_value:
                    collecting_value = True
                elif char == "," and not in_quotes:
                    if current_key:
                        result[current_key.strip()] = current_value.strip().strip('"').strip("'")
                    current_key = ""
                    current_value = ""
                    collecting_value = False
                elif collecting_value:
                    current_value += char
                else:
                    current_key += char
                
                i += 1
            
            # Don't forget the last pair
            if current_key:
                result[current_key.strip()] = current_value.strip().strip('"').strip("'")
            
            return result
        except Exception:
            return {}


def create_gemini_client_provider(
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    media_resolution: str = "MEDIA_RESOLUTION_HIGH", # kept for backward compatibility but ignored
    timeout: int = 300,
    allowed_tool_names: Sequence[str] | None = None,
    max_function_description_length: int = 1024,
    max_parameter_description_length: int = 512,
    **client_kwargs: Any,
):
    """
    Factory function to create a custom_llm_client_provider for nexau.
    
    Usage:
        import os
        provider = create_gemini_client_provider(
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
            model=os.getenv("LLM_MODEL"),
            timeout=60
        )
        
        agent = Agent.from_yaml("config.yaml")
        response = agent.run("Hello", custom_llm_client_provider=provider)
    
    Args:
        api_key: Gemini API key
        base_url: Base URL for Gemini API
        model: Model name
        media_resolution: Ignored (deprecated)
        timeout: Request timeout in seconds
    
    Returns:
        A function that returns GeminiClient instances
    """
    def provider(agent_name: str) -> GeminiClient:
        logger.info(f"🔷 Creating Gemini client for agent: {agent_name}")
        return GeminiClient(
            api_key=api_key or "",
            base_url=base_url or "https://generativelanguage.googleapis.com/v1alpha",
            model=model or "gemini-3-flash-preview",
            media_resolution=media_resolution,
            timeout=timeout,
            allowed_tool_names=allowed_tool_names,
            max_function_description_length=max_function_description_length,
            max_parameter_description_length=max_parameter_description_length,
            **client_kwargs,
        )
    
    return provider
