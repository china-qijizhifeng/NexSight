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
Vision Expert Models MCP Server

Provides computer vision capabilities through MCP protocol:
- OCR text extraction using PaddleOCR
- Object detection using Grounding DINO
- Target re-identification using image-embedding similarity on cropped regions
- Depth estimation using Depth Anything V2 (returns heatmap visualization)
- Optical flow estimation using RAFT (returns heatmap visualization)
"""

import asyncio
import base64
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

try:
    import torch
except Exception as exc:  # pragma: no cover - depends on deployment runtime
    torch = None  # type: ignore[assignment]
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import Response
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.types import TextContent, Tool
from PIL import Image
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== Configuration ====================
def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


DEFAULT_PADDLEOCR_DEVICE = "gpu:0"
PADDLEOCR_DEVICE = os.getenv("PADDLEOCR_DEVICE", DEFAULT_PADDLEOCR_DEVICE).strip() or DEFAULT_PADDLEOCR_DEVICE
PADDLEOCR_LANG = os.getenv("PADDLEOCR_LANG", "").strip()
PADDLEOCR_VERSION = os.getenv("PADDLEOCR_VERSION", "").strip()
PADDLEOCR_RETURN_WORD_BOX = os.getenv("PADDLEOCR_RETURN_WORD_BOX", "0").lower() in ("1", "true", "yes")
PADDLEOCR_TEXT_DET_LIMIT_SIDE_LEN = int(os.getenv("PADDLEOCR_TEXT_DET_LIMIT_SIDE_LEN", "2000"))
PADDLEOCR_TEXT_DET_LIMIT_TYPE = os.getenv("PADDLEOCR_TEXT_DET_LIMIT_TYPE", "max").strip() or "max"
PADDLEOCR_ENABLE_NEW_IR = _env_flag("PADDLEOCR_ENABLE_NEW_IR", False)
PADDLEOCR_TEXT_DETECTION_MODEL_NAME = os.getenv("PADDLEOCR_TEXT_DETECTION_MODEL_NAME", "").strip()
VISION_MCP_OCR_DEBUG = _env_flag("VISION_MCP_OCR_DEBUG", False)
GROUNDING_DINO_MODEL_ID = os.getenv("GROUNDING_DINO_MODEL_ID", "IDEA-Research/grounding-dino-base")
DEPTH_ANYTHING_MODEL_ID = os.getenv("DEPTH_ANYTHING_MODEL_ID", "depth-anything/Depth-Anything-V2-Large-hf")
RAFT_MODEL_VARIANT = os.getenv("RAFT_MODEL_VARIANT", "raft_large")
VISION_MCP_ENABLE_TORCH_MODELS = _env_flag("VISION_MCP_ENABLE_TORCH_MODELS", True)
CLIPREID_REPO_DIR = os.getenv("CLIPREID_REPO_DIR", "")
CLIPREID_CONFIG_PATH = os.getenv("CLIPREID_CONFIG_PATH", "")
CLIPREID_WEIGHT_PATH = os.getenv("CLIPREID_WEIGHT_PATH", "")
CLIPREID_DATASET_NAME = os.getenv("CLIPREID_DATASET_NAME", "veri")
CLIPREID_DATA_ROOT = os.getenv("CLIPREID_DATA_ROOT", "")
CLIPREID_DEVICE_ID = os.getenv("CLIPREID_DEVICE_ID", "0")
CLIPREID_CAMERA_NUM = os.getenv("CLIPREID_CAMERA_NUM", "").strip()
CLIPREID_VIEW_NUM = os.getenv("CLIPREID_VIEW_NUM", "").strip()
CLIPREID_VEHICLEID_TEST_SIZE = int(os.getenv("CLIPREID_VEHICLEID_TEST_SIZE", "800"))
REID_CROP_EXPAND_RATIO = float(os.getenv("REID_CROP_EXPAND_RATIO", "0.08"))
REID_SCORE_THRESHOLD_VEHICLE = float(os.getenv("REID_SCORE_THRESHOLD_VEHICLE", "0.70"))
REID_SCORE_THRESHOLD_PERSON = float(os.getenv("REID_SCORE_THRESHOLD_PERSON", "0.66"))
REID_SCORE_THRESHOLD_OBJECT = float(os.getenv("REID_SCORE_THRESHOLD_OBJECT", "0.68"))
VIDEO_OCR_TIMELINE_DEFAULT_FPS = float(os.getenv("VIDEO_OCR_TIMELINE_DEFAULT_FPS", "0.2"))
VIDEO_OCR_TIMELINE_MAX_FPS = 1.0
VIDEO_OCR_CENTER_CROP_RATIO = float(os.getenv("VIDEO_OCR_CENTER_CROP_RATIO", "1.0"))
VIDEO_OCR_RESULTS_DIR = os.getenv("VIDEO_OCR_RESULTS_DIR", "/tmp/nexsight/vision_mcp")

# ==================== Model Manager ====================
class VisionModelManager:
    """Manages loading and inference of vision models"""
    
    def __init__(self):
        if torch is None:
            self.device = "cpu"
            logger.warning("⚠️  Torch is not available; non-OCR vision tools will be disabled: %s", TORCH_IMPORT_ERROR)
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = {}
        logger.info(f"🖥️  Using device: {self.device}")
        
        if torch is not None and torch.cuda.is_available():
            logger.info(f"🎮 GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    @staticmethod
    def _require_torch(feature_name: str) -> None:
        if torch is None:
            raise RuntimeError(f"{feature_name} requires torch, but torch could not be imported: {TORCH_IMPORT_ERROR}")
    
    def load_paddleocr(self):
        """Load PaddleOCR model."""
        try:
            logger.info(
                "📚 Loading PaddleOCR model (device=%s, lang=%s, ocr_version=%s)...",
                PADDLEOCR_DEVICE,
                PADDLEOCR_LANG or "default",
                PADDLEOCR_VERSION or "default",
            )
            self.models['ocr'] = self._create_paddleocr_instance(PADDLEOCR_DEVICE)
            logger.info("✅ PaddleOCR model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load PaddleOCR: {e}")
            raise

    @staticmethod
    def _create_paddleocr_instance(device: str, **common_kwargs: Any):
        """Create a PaddleOCR pipeline for the requested device."""
        from paddleocr import PaddleOCR
        from paddlex.inference import PaddlePredictorOption

        ocr_kwargs: dict[str, Any] = {
            "device": device,
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
            "use_textline_orientation": False,
        }
        if PADDLEOCR_LANG:
            ocr_kwargs["lang"] = PADDLEOCR_LANG
        if PADDLEOCR_VERSION:
            ocr_kwargs["ocr_version"] = PADDLEOCR_VERSION
        if PADDLEOCR_TEXT_DETECTION_MODEL_NAME:
            ocr_kwargs["text_detection_model_name"] = PADDLEOCR_TEXT_DETECTION_MODEL_NAME
        if str(device).lower().startswith("cpu"):
            # Avoid Paddle's current CPU oneDNN path, which can fail with
            # `ConvertPirAttribute2RuntimeAttribute` on some OCR models.
            ocr_kwargs.setdefault("enable_mkldnn", False)
        ocr_kwargs.update(common_kwargs)
        original_set_defaults = PaddlePredictorOption.setdefault_by_model_name

        def _set_defaults(option, model_name):
            original_set_defaults(option, model_name)
            option.enable_new_ir = PADDLEOCR_ENABLE_NEW_IR

        PaddlePredictorOption.setdefault_by_model_name = _set_defaults
        try:
            return PaddleOCR(**ocr_kwargs)
        finally:
            PaddlePredictorOption.setdefault_by_model_name = original_set_defaults
    
    def load_grounding_dino(self):
        """Load Grounding DINO model"""
        try:
            self._require_torch("Grounding DINO")
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            logger.info(f"🦕 Loading Grounding DINO model: {GROUNDING_DINO_MODEL_ID}...")
            self.models['dino_processor'] = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL_ID)
            self.models['dino'] = AutoModelForZeroShotObjectDetection.from_pretrained(
                GROUNDING_DINO_MODEL_ID
            ).to(self.device)
            logger.info("✅ Grounding DINO model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load Grounding DINO: {e}")
            logger.warning("⚠️  Object detection will not be available")
    
    def load_depth_anything(self):
        """Load Depth Anything V2 model"""
        try:
            self._require_torch("Depth Anything")
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            logger.info(f"🌊 Loading Depth Anything model: {DEPTH_ANYTHING_MODEL_ID}...")
            self.models['depth_processor'] = AutoImageProcessor.from_pretrained(DEPTH_ANYTHING_MODEL_ID)
            self.models['depth'] = AutoModelForDepthEstimation.from_pretrained(
                DEPTH_ANYTHING_MODEL_ID
            ).to(self.device)
            logger.info("✅ Depth Anything model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load Depth Anything: {e}")
            logger.warning("⚠️  Depth estimation will not be available")
    
    def load_raft(self):
        """Load RAFT optical flow model"""
        try:
            self._require_torch("RAFT")
            from torchvision.models.optical_flow import raft_large, raft_small, Raft_Large_Weights, Raft_Small_Weights
            model_variant = RAFT_MODEL_VARIANT.lower()
            logger.info(f"🌊 Loading RAFT optical flow model: {model_variant}...")
            
            if model_variant == "raft_small":
                weights = Raft_Small_Weights.DEFAULT
                self.models['raft'] = raft_small(weights=weights, progress=True).to(self.device)
            else:
                weights = Raft_Large_Weights.DEFAULT
                self.models['raft'] = raft_large(weights=weights, progress=True).to(self.device)
            
            self.models['raft'].eval()
            logger.info(f"✅ RAFT model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load RAFT: {e}")
            logger.warning("⚠️  Optical flow will not be available")

    def load_reid(self):
        """Load CLIP-ReID following the official config + checkpoint path."""
        try:
            self._require_torch("ReID")
            from torchvision import transforms as T

            repo_dir = os.path.abspath(CLIPREID_REPO_DIR)
            config_path = os.path.abspath(CLIPREID_CONFIG_PATH) if CLIPREID_CONFIG_PATH else ""
            weight_path = os.path.abspath(CLIPREID_WEIGHT_PATH) if CLIPREID_WEIGHT_PATH else ""

            if not repo_dir or not os.path.isdir(repo_dir):
                raise FileNotFoundError(f"CLIP-ReID repo directory not found: {repo_dir}")
            if not config_path or not os.path.isfile(config_path):
                raise FileNotFoundError(f"CLIP-ReID config file not found: {config_path or CLIPREID_CONFIG_PATH}")
            if not weight_path or not os.path.isfile(weight_path):
                raise FileNotFoundError(f"CLIP-ReID weight file not found: {weight_path or CLIPREID_WEIGHT_PATH}")

            if repo_dir not in sys.path:
                sys.path.insert(0, repo_dir)

            from config import cfg as clipreid_cfg
            from model.make_model_clipreid import make_model

            state_dict = torch.load(weight_path, map_location="cpu")
            cfg = clipreid_cfg.clone()
            cfg.defrost()
            cfg.merge_from_file(config_path)
            if CLIPREID_DATA_ROOT:
                cfg.DATASETS.ROOT_DIR = CLIPREID_DATA_ROOT
            cfg.DATASETS.NAMES = CLIPREID_DATASET_NAME
            cfg.MODEL.DEVICE_ID = CLIPREID_DEVICE_ID
            cfg.TEST.WEIGHT = weight_path
            cfg.freeze()

            num_classes, camera_num, view_num = self._resolve_clipreid_model_dims(
                repo_dir=repo_dir,
                cfg=cfg,
                state_dict=state_dict,
            )

            logger.info(
                "🧭 Loading CLIP-ReID (repo=%s, dataset=%s, config=%s, weight=%s, num_classes=%s, camera_num=%s, view_num=%s)...",
                repo_dir,
                CLIPREID_DATASET_NAME,
                config_path,
                weight_path,
                num_classes,
                camera_num,
                view_num,
            )

            if torch.cuda.is_available():
                try:
                    torch.cuda.set_device(int(CLIPREID_DEVICE_ID))
                except Exception:
                    logger.warning("Failed to set CUDA device to %s; falling back to current device", CLIPREID_DEVICE_ID)

            model = make_model(cfg, num_class=num_classes, camera_num=camera_num, view_num=view_num)
            model.load_param(cfg.TEST.WEIGHT)
            model = model.to(self.device)
            model.eval()
            transform = T.Compose(
                [
                    T.Resize(cfg.INPUT.SIZE_TEST),
                    T.ToTensor(),
                    T.Normalize(mean=list(cfg.INPUT.PIXEL_MEAN), std=list(cfg.INPUT.PIXEL_STD)),
                ]
            )

            self.models['reid'] = model
            self.models['reid_cfg'] = cfg
            self.models['reid_transform'] = transform
            self.models['reid_metadata'] = {
                "num_classes": num_classes,
                "camera_num": camera_num,
                "view_num": view_num,
            }
            self.models.pop('reid_processor', None)
            logger.info("✅ CLIP-ReID model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load ReID model: {e}")
            logger.warning("⚠️  Target re-identification will not be available")
    
    def decode_image(self, image_data: str) -> Image.Image:
        """Decode base64 image data to PIL Image"""
        if ',' in image_data:
            image_data = image_data.split(',', 1)[1]
        img_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(img_bytes))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return image

    @staticmethod
    def _format_duration(seconds: float) -> str:
        """Format seconds into MM:SS.ms or HH:MM:SS.ms."""
        seconds = max(0.0, float(seconds))
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
        return f"{minutes:02d}:{secs:05.2f}"

    @staticmethod
    def _center_crop_frame(frame: np.ndarray, keep_ratio: float = VIDEO_OCR_CENTER_CROP_RATIO) -> np.ndarray:
        """Crop to the centered content region to suppress edge overlays."""
        if frame is None:
            return frame

        h, w = frame.shape[:2]
        if h <= 0 or w <= 0:
            return frame

        keep_ratio = max(0.1, min(1.0, float(keep_ratio)))
        if keep_ratio >= 0.999:
            return frame

        crop_w = max(1, int(round(w * keep_ratio)))
        crop_h = max(1, int(round(h * keep_ratio)))
        x0 = max(0, (w - crop_w) // 2)
        y0 = max(0, (h - crop_h) // 2)
        x1 = min(w, x0 + crop_w)
        y1 = min(h, y0 + crop_h)
        return frame[y0:y1, x0:x1]

    @staticmethod
    def _encode_frame_to_base64(frame: np.ndarray, image_format: str = "PNG") -> str:
        """Encode a BGR numpy frame into a base64 image payload."""
        rgb_frame = frame[:, :, ::-1]
        image = Image.fromarray(rgb_frame)
        buffer = io.BytesIO()
        image.save(buffer, format=image_format)
        return base64.b64encode(buffer.getvalue()).decode()

    @staticmethod
    def _normalize_text_for_match(text: str) -> str:
        """Normalize OCR text for plate-style matching."""
        return "".join(ch for ch in (text or "").upper() if ch.isalnum())

    @staticmethod
    def _coerce_optional_int(value: Any) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            return int(value)
        return int(value)

    @staticmethod
    def _checkpoint_tensor_shape(state_dict: dict[str, Any], key: str) -> tuple[int, ...] | None:
        for candidate_key in (key, f"module.{key}"):
            tensor = state_dict.get(candidate_key)
            if isinstance(tensor, torch.Tensor):
                return tuple(int(v) for v in tensor.shape)
        return None

    def _load_clipreid_dataset_stats(self, repo_dir: str, cfg: Any) -> tuple[int, int, int] | None:
        dataset_name = str(cfg.DATASETS.NAMES)
        root_dir = CLIPREID_DATA_ROOT.strip() if CLIPREID_DATA_ROOT else ""
        root_dir = root_dir.strip()
        if not root_dir:
            return None

        dataset_subdir_map = {
            "veri": "VeRi",
            "VehicleID": "VehicleID_V1.0",
        }
        expected_dir = dataset_subdir_map.get(dataset_name)
        if expected_dir is None:
            return None
        if not os.path.exists(os.path.join(root_dir, expected_dir)):
            raise FileNotFoundError(
                f"CLIP-ReID dataset root does not contain expected {expected_dir}: {root_dir}"
            )

        old_cwd = os.getcwd()
        try:
            os.chdir(repo_dir)
            if dataset_name == "veri":
                from datasets.veri import VeRi

                dataset = VeRi(root=root_dir, verbose=False)
            elif dataset_name == "VehicleID":
                from datasets.vehicleid import VehicleID

                dataset = VehicleID(root=root_dir, verbose=False, test_size=CLIPREID_VEHICLEID_TEST_SIZE)
            else:
                return None
            return int(dataset.num_train_pids), int(dataset.num_train_cams), int(dataset.num_train_vids)
        finally:
            os.chdir(old_cwd)

    def _resolve_clipreid_model_dims(self, repo_dir: str, cfg: Any, state_dict: dict[str, Any]) -> tuple[int, int, int]:
        dataset_stats = self._load_clipreid_dataset_stats(repo_dir, cfg)
        dataset_name = str(cfg.DATASETS.NAMES)

        num_classes: int | None = None
        camera_num: int | None = None
        view_num: int | None = None

        if dataset_stats is not None:
            num_classes, camera_num, view_num = dataset_stats

        prompt_shape = self._checkpoint_tensor_shape(state_dict, "prompt_learner.cls_ctx")
        classifier_shape = self._checkpoint_tensor_shape(state_dict, "classifier.weight")
        if num_classes is None:
            if prompt_shape is not None:
                num_classes = int(prompt_shape[0])
            elif classifier_shape is not None:
                num_classes = int(classifier_shape[0])

        cv_embed_shape = self._checkpoint_tensor_shape(state_dict, "cv_embed")
        cv_embed_rows = int(cv_embed_shape[0]) if cv_embed_shape is not None else None

        override_camera_num = self._coerce_optional_int(CLIPREID_CAMERA_NUM) if CLIPREID_CAMERA_NUM else None
        override_view_num = self._coerce_optional_int(CLIPREID_VIEW_NUM) if CLIPREID_VIEW_NUM else None

        if override_camera_num is not None:
            camera_num = override_camera_num
        if override_view_num is not None:
            view_num = override_view_num

        if not bool(cfg.MODEL.SIE_CAMERA):
            camera_num = 1 if camera_num is None else camera_num
        elif camera_num is None and cv_embed_rows is not None and not bool(cfg.MODEL.SIE_VIEW):
            camera_num = cv_embed_rows

        if not bool(cfg.MODEL.SIE_VIEW):
            view_num = 1 if view_num is None else view_num
        elif view_num is None and cv_embed_rows is not None and not bool(cfg.MODEL.SIE_CAMERA):
            view_num = cv_embed_rows

        if bool(cfg.MODEL.SIE_CAMERA) and bool(cfg.MODEL.SIE_VIEW):
            if camera_num is None or view_num is None:
                if cv_embed_rows is not None and dataset_name == "veri" and cv_embed_rows % 20 == 0:
                    camera_num = 20
                    view_num = cv_embed_rows // 20
                else:
                    raise RuntimeError(
                        "CLIP-ReID with both SIE_CAMERA and SIE_VIEW requires dataset stats or "
                        "explicit CLIPREID_CAMERA_NUM / CLIPREID_VIEW_NUM for official-aligned inference"
                    )

        if num_classes is None:
            raise RuntimeError("Failed to infer CLIP-ReID num_classes from dataset stats or checkpoint")
        if camera_num is None or view_num is None:
            raise RuntimeError("Failed to infer CLIP-ReID camera_num/view_num from dataset stats or checkpoint")

        return int(num_classes), int(camera_num), int(view_num)

    @staticmethod
    def _normalize_bbox(bbox: Any, image_width: int, image_height: int) -> list[int] | None:
        """Normalize a bbox to integer pixel coordinates [x1, y1, x2, y2]."""
        if bbox is None:
            return None

        if isinstance(bbox, str):
            bbox = json.loads(bbox)

        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise ValueError("bbox must be a 4-element array [x1, y1, x2, y2]")

        x1, y1, x2, y2 = [float(v) for v in bbox]

        # Allow normalized [0,1] boxes as a fallback.
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
            x1 *= image_width
            x2 *= image_width
            y1 *= image_height
            y2 *= image_height

        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        x1 = max(0, min(image_width - 1, int(round(x1))))
        y1 = max(0, min(image_height - 1, int(round(y1))))
        x2 = max(x1 + 1, min(image_width, int(round(x2))))
        y2 = max(y1 + 1, min(image_height, int(round(y2))))

        if x2 <= x1 or y2 <= y1:
            raise ValueError("bbox becomes empty after normalization")

        return [x1, y1, x2, y2]

    @staticmethod
    def _expand_bbox(bbox: list[int], image_width: int, image_height: int, expand_ratio: float = REID_CROP_EXPAND_RATIO) -> list[int]:
        """Expand a bbox slightly to preserve appearance context for ReID."""
        x1, y1, x2, y2 = bbox
        box_w = max(1, x2 - x1)
        box_h = max(1, y2 - y1)
        pad_x = int(round(box_w * max(0.0, expand_ratio)))
        pad_y = int(round(box_h * max(0.0, expand_ratio)))
        return [
            max(0, x1 - pad_x),
            max(0, y1 - pad_y),
            min(image_width, x2 + pad_x),
            min(image_height, y2 + pad_y),
        ]

    def _prepare_reid_crop(self, image: Image.Image, bbox: Any = None) -> tuple[Image.Image, list[int] | None]:
        """Crop an image region for ReID. If bbox is absent, use the full image."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        if bbox is None:
            return image, None

        image_width, image_height = image.size
        normalized_bbox = self._normalize_bbox(bbox, image_width, image_height)
        expanded_bbox = self._expand_bbox(normalized_bbox, image_width, image_height)
        crop = image.crop(tuple(expanded_bbox))
        if crop.size[0] <= 1 or crop.size[1] <= 1:
            raise ValueError("cropped region is too small for ReID")
        return crop, expanded_bbox

    def _compute_reid_embedding(
        self,
        image: Image.Image,
        cam_label: int | None = None,
        view_label: int | None = None,
    ) -> np.ndarray:
        """Compute a normalized embedding for a cropped image region."""
        if 'reid' not in self.models or 'reid_cfg' not in self.models or 'reid_transform' not in self.models:
            raise RuntimeError("ReID model not loaded")

        model = self.models['reid']
        cfg = self.models['reid_cfg']
        transform = self.models['reid_transform']
        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0).to(self.device)
        cam_tensor = None
        view_tensor = None
        if bool(cfg.MODEL.SIE_CAMERA):
            cam_value = 0 if cam_label is None else int(cam_label)
            cam_tensor = torch.tensor([cam_value], dtype=torch.int64, device=self.device)
        if bool(cfg.MODEL.SIE_VIEW):
            view_value = 0 if view_label is None else int(view_label)
            view_tensor = torch.tensor([view_value], dtype=torch.int64, device=self.device)

        with torch.no_grad():
            features = model(tensor, cam_label=cam_tensor, view_label=view_tensor)
            if isinstance(features, (list, tuple)):
                if not features:
                    raise RuntimeError("CLIP-ReID model returned empty features")
                features = features[0]
            if not isinstance(features, torch.Tensor):
                raise RuntimeError("CLIP-ReID model did not return a tensor feature")
            if features.dim() == 1:
                features = features.unsqueeze(0)

        return features[0].detach().float().cpu().numpy()

    @staticmethod
    def _normalize_reid_feature(feature: np.ndarray) -> np.ndarray:
        """Apply the same L2 normalization used by the official evaluator."""
        norm = float(np.linalg.norm(feature))
        if norm <= 1e-12:
            return feature.astype(np.float32, copy=False)
        return (feature / norm).astype(np.float32, copy=False)

    def _compute_reid_distance(self, feature_a: np.ndarray, feature_b: np.ndarray) -> float:
        """Match the official CLIP-ReID evaluator: optional feat norm + Euclidean distance."""
        if 'reid_cfg' not in self.models:
            raise RuntimeError("ReID config not loaded")

        cfg = self.models['reid_cfg']
        feat_a = np.asarray(feature_a, dtype=np.float32)
        feat_b = np.asarray(feature_b, dtype=np.float32)
        if str(getattr(cfg.TEST, "FEAT_NORM", "yes")).lower() == "yes":
            feat_a = self._normalize_reid_feature(feat_a)
            feat_b = self._normalize_reid_feature(feat_b)
        return float(np.linalg.norm(feat_a - feat_b))

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        """Convert normalized Euclidean distance back to cosine similarity for compatibility."""
        similarity = 1.0 - ((float(distance) ** 2) / 2.0)
        return float(np.clip(similarity, -1.0, 1.0))

    @classmethod
    def _similarity_threshold_to_distance(cls, similarity_threshold: float) -> float:
        """Map the legacy cosine-style threshold to official normalized Euclidean distance."""
        clamped_similarity = float(np.clip(similarity_threshold, -1.0, 1.0))
        return float(np.sqrt(max(0.0, 2.0 - 2.0 * clamped_similarity)))

    @staticmethod
    def _resolve_reid_threshold(object_type: str, score_threshold: float | None) -> float:
        """Pick a heuristic legacy similarity threshold for same-identity verification."""
        if score_threshold is not None:
            return float(score_threshold)

        normalized_type = (object_type or "object").strip().lower()
        if normalized_type == "vehicle":
            return REID_SCORE_THRESHOLD_VEHICLE
        if normalized_type == "person":
            return REID_SCORE_THRESHOLD_PERSON
        return REID_SCORE_THRESHOLD_OBJECT

    @staticmethod
    def _describe_reid_similarity(similarity: float, threshold: float) -> str:
        """Convert similarity into a coarse confidence label."""
        if similarity >= threshold + 0.08:
            return "strong_match"
        if similarity >= threshold:
            return "likely_match"
        if similarity >= threshold - 0.05:
            return "borderline"
        return "unlikely_match"

    @staticmethod
    def _build_ocr_predict_kwargs() -> dict[str, Any]:
        """Build OCR predict kwargs shared by single-image and batched OCR."""
        return {
            # PaddleX's packaged OCR.yaml defaults to `limit_side_len=64` with
            # `limit_type=min`, which heavily downsamples large scene images.
            # Use saner defaults for real-world images unless explicitly
            # overridden by environment variables.
            "text_det_limit_side_len": PADDLEOCR_TEXT_DET_LIMIT_SIDE_LEN,
            "text_det_limit_type": PADDLEOCR_TEXT_DET_LIMIT_TYPE,
            "return_word_box": PADDLEOCR_RETURN_WORD_BOX,
        }

    @staticmethod
    def _normalize_ocr_polygon(raw_polygon: Any) -> list[list[float]] | None:
        """Normalize OCR polygon-like payloads into [[x, y], ...]."""
        if raw_polygon is None:
            return None
        if isinstance(raw_polygon, np.ndarray):
            raw_polygon = raw_polygon.tolist()

        if not isinstance(raw_polygon, (list, tuple)) or not raw_polygon:
            return None

        normalized: list[list[float]] = []
        for point in raw_polygon:
            if isinstance(point, np.ndarray):
                point = point.tolist()
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                try:
                    x = float(point[0])
                    y = float(point[1])
                except Exception:
                    return None
                normalized.append([round(x, 2), round(y, 2)])

        return normalized or None

    @classmethod
    def _polygon_to_bbox(cls, polygon: Any) -> list[float] | None:
        """Convert polygon points into [x1, y1, x2, y2]."""
        normalized_polygon = cls._normalize_ocr_polygon(polygon)
        if not normalized_polygon:
            return None

        xs = [point[0] for point in normalized_polygon]
        ys = [point[1] for point in normalized_polygon]
        return [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]

    @staticmethod
    def _strip_polygon_from_timeline_texts(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove polygon fields from OCR timeline entries returned to the agent."""
        sanitized_entries: list[dict[str, Any]] = []
        for entry in entries or []:
            sanitized_entry = dict(entry)

            texts = entry.get("texts")
            if isinstance(texts, list):
                sanitized_entry["texts"] = [
                    {key: value for key, value in text_item.items() if key != "polygon"}
                    for text_item in texts
                    if isinstance(text_item, dict)
                ]

            matched_texts = entry.get("matched_texts")
            if isinstance(matched_texts, list):
                sanitized_entry["matched_texts"] = [
                    {key: value for key, value in text_item.items() if key != "polygon"}
                    for text_item in matched_texts
                    if isinstance(text_item, dict)
                ]

            sanitized_entries.append(sanitized_entry)

        return sanitized_entries

    @staticmethod
    def _match_text_window(
        visible_texts: list[dict[str, Any]],
        hint_normalized: str,
        *,
        max_window_items: int = 4,
    ) -> list[dict[str, Any]]:
        """Keep direct and adjacent-box matches for text split across OCR lines."""
        if not hint_normalized:
            return []
        normalized = [str(item.get("normalized_text") or "") for item in visible_texts]
        selected_indices = {
            index for index, value in enumerate(normalized) if value and hint_normalized in value
        }
        for start in range(len(normalized)):
            combined = ""
            for end in range(start, min(len(normalized), start + max_window_items)):
                combined += normalized[end]
                if hint_normalized in combined:
                    selected_indices.update(range(start, end + 1))
                    break
        return [visible_texts[index] for index in sorted(selected_indices)]

    @staticmethod
    def _compact_timeline_matches(
        entries: list[dict[str, Any]],
        *,
        cluster_gap_seconds: float = 30.0,
        max_entries: int = 16,
    ) -> list[dict[str, Any]]:
        """Return high-information representatives while full matches remain on disk."""
        if not entries:
            return []
        ordered = sorted(entries, key=lambda item: float(item.get("timestamp", 0.0)))
        clusters: list[list[dict[str, Any]]] = []
        for entry in ordered:
            timestamp = float(entry.get("timestamp", 0.0))
            if not clusters or timestamp - float(clusters[-1][-1].get("timestamp", 0.0)) > cluster_gap_seconds:
                clusters.append([entry])
            else:
                clusters[-1].append(entry)

        def information_score(entry: dict[str, Any]) -> tuple[float, int]:
            area = 0.0
            text_chars = 0
            for item in entry.get("matched_texts") or []:
                text_chars += len(str(item.get("normalized_text") or ""))
                bbox = item.get("bbox")
                if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                    try:
                        area += max(0.0, float(bbox[2]) - float(bbox[0])) * max(
                            0.0,
                            float(bbox[3]) - float(bbox[1]),
                        )
                    except (TypeError, ValueError):
                        pass
            return area, text_chars

        representatives = [max(cluster, key=information_score) for cluster in clusters]
        return representatives[:max_entries]
    
    # ==================== OCR ====================
    @staticmethod
    def _result_to_dict(result_obj: Any) -> dict[str, Any]:
        """Best-effort conversion for PaddleOCR result object to dict.

        Prefer PaddleOCR/PaddleX's serialized output first. Also normalize
        wrapper payloads used by the official web demo (`ocrResults`,
        `prunedResult` + `markdown.text`) so the downstream extractor can read
        a single shape.
        """

        def _normalize_wrapped_dict(value: Any) -> dict[str, Any]:
            if not isinstance(value, dict):
                return {}

            inner = value.get("res")
            if isinstance(inner, dict):
                return _normalize_wrapped_dict(inner)
            if isinstance(inner, str):
                try:
                    parsed_inner = json.loads(inner)
                except Exception:
                    parsed_inner = None
                if isinstance(parsed_inner, dict):
                    return _normalize_wrapped_dict(parsed_inner)

            pruned = value.get("prunedResult")
            if isinstance(pruned, dict):
                normalized = dict(pruned)
                markdown_value = value.get("markdown")
                markdown_text: str | None = None
                if isinstance(markdown_value, dict):
                    text_value = markdown_value.get("text")
                    if isinstance(text_value, str) and text_value.strip():
                        markdown_text = text_value
                elif isinstance(markdown_value, str) and markdown_value.strip():
                    markdown_text = markdown_value
                if markdown_text and not normalized.get("markdown_texts"):
                    normalized["markdown_texts"] = markdown_text
                return normalized

            ocr_results = value.get("ocrResults")
            if isinstance(ocr_results, list):
                for item in ocr_results:
                    normalized = _normalize_wrapped_dict(item)
                    if normalized:
                        return normalized

            return value

        def _unwrap(value: Any) -> dict[str, Any]:
            if isinstance(value, list):
                for item in value:
                    normalized = _unwrap(item)
                    if normalized:
                        return normalized
                return {}
            return _normalize_wrapped_dict(value)

        json_value = getattr(result_obj, "json", None)
        if callable(json_value):
            try:
                value = json_value()
            except Exception:
                value = None
            unwrapped = _unwrap(value)
            if unwrapped:
                return unwrapped
        else:
            unwrapped = _unwrap(json_value)
            if unwrapped:
                return unwrapped

        unwrapped = _unwrap(result_obj)
        if unwrapped:
            return unwrapped

        for attr in ("res", "result", "data"):
            value = getattr(result_obj, attr, None)
            unwrapped = _unwrap(value)
            if unwrapped:
                return unwrapped

        to_dict = getattr(result_obj, "to_dict", None)
        if callable(to_dict):
            value = to_dict()
            unwrapped = _unwrap(value)
            if unwrapped:
                return unwrapped

        model_dump = getattr(result_obj, "model_dump", None)
        if callable(model_dump):
            value = model_dump()
            unwrapped = _unwrap(value)
            if unwrapped:
                return unwrapped

        return {}

    def _extract_standard_paddleocr_texts(self, result_payload: Any) -> list[dict[str, Any]]:
        """Extract text regions from a standard PaddleOCR result dict."""
        if isinstance(result_payload, dict):
            rec_texts = result_payload.get("rec_texts")
            if isinstance(rec_texts, np.ndarray):
                rec_texts = rec_texts.tolist()
            if isinstance(rec_texts, (list, tuple)):
                rec_scores = result_payload.get("rec_scores")
                rec_polys = result_payload.get("rec_polys")

                if isinstance(rec_scores, np.ndarray):
                    rec_scores = rec_scores.tolist()
                elif isinstance(rec_scores, tuple):
                    rec_scores = list(rec_scores)

                if isinstance(rec_polys, np.ndarray):
                    rec_polys = rec_polys.tolist()
                elif isinstance(rec_polys, tuple):
                    rec_polys = list(rec_polys)

                texts: list[dict[str, Any]] = []
                for index, raw_text in enumerate(rec_texts):
                    if isinstance(raw_text, (list, tuple)) and raw_text:
                        raw_text = raw_text[0]
                    text = str(raw_text or "").strip()
                    if not text:
                        continue

                    confidence = None
                    if isinstance(rec_scores, (list, tuple)) and index < len(rec_scores):
                        raw_confidence = rec_scores[index]
                        if isinstance(raw_confidence, np.generic):
                            raw_confidence = raw_confidence.item()
                        if isinstance(raw_confidence, (list, tuple)) and len(raw_confidence) == 1:
                            raw_confidence = raw_confidence[0]
                        if isinstance(raw_confidence, (int, float)):
                            confidence = float(raw_confidence)

                    polygon = None
                    bbox = None
                    if isinstance(rec_polys, (list, tuple)) and index < len(rec_polys):
                        polygon = self._normalize_ocr_polygon(rec_polys[index])
                        bbox = self._polygon_to_bbox(polygon)

                    texts.append(
                        {
                            "text": text,
                            "confidence": confidence,
                            "polygon": polygon,
                            "bbox": bbox,
                        }
                    )

                return texts

        return []

    def _extract_ocr_texts_from_result(self, result_payload: Any) -> list[dict[str, Any]]:
        """Extract OCR text regions from PaddleOCR results.

        Prefer the standard PaddleOCR shape first (`rec_texts` / `rec_scores` /
        `rec_polys`). Fall back to the older VL-oriented parser so existing
        cached payloads and wrapper objects remain readable.
        """
        standard_texts = self._extract_standard_paddleocr_texts(result_payload)
        if standard_texts:
            return standard_texts

        texts: list[dict[str, Any]] = []
        candidates: list[Any] = []
        fallback_markdown: list[str] = []
        payloads: list[Any] = [result_payload]
        seen_payload_ids: set[int] = set()

        while payloads:
            payload = payloads.pop(0)
            if payload is None:
                continue

            payload_id = id(payload)
            if payload_id in seen_payload_ids:
                continue
            seen_payload_ids.add(payload_id)

            if isinstance(payload, list):
                payloads.extend(payload)
                continue

            if isinstance(payload, dict):
                nested_standard_texts = self._extract_standard_paddleocr_texts(payload)
                if nested_standard_texts:
                    return nested_standard_texts

                for wrapper_key in ("res", "prunedResult", "ocrResults"):
                    wrapper = payload.get(wrapper_key)
                    if isinstance(wrapper, (dict, list)):
                        payloads.append(wrapper)

                markdown_value = payload.get("markdown")
                markdown_text = None
                if isinstance(markdown_value, dict):
                    text_value = markdown_value.get("text")
                    if isinstance(text_value, str):
                        markdown_text = text_value
                elif isinstance(markdown_value, str):
                    markdown_text = markdown_value

                markdown_texts = payload.get("markdown_texts")
                if isinstance(markdown_texts, str) and markdown_texts.strip():
                    fallback_markdown.append(markdown_texts)
                elif isinstance(markdown_text, str) and markdown_text.strip():
                    fallback_markdown.append(markdown_text)

                for key in ("parsing_res_list", "layout_parsing_res", "ocr_res", "overall_ocr_res", "texts"):
                    value = payload.get(key)
                    if isinstance(value, list):
                        candidates.extend(value)
                continue

            for attr in ("json", "res", "result", "data"):
                value = getattr(payload, attr, None)
                if callable(value):
                    try:
                        value = value()
                    except Exception:
                        value = None
                if isinstance(value, (dict, list)):
                    payloads.append(value)

            markdown_value = getattr(payload, "markdown", None)
            if isinstance(markdown_value, dict):
                text_value = markdown_value.get("markdown_texts") or markdown_value.get("text")
                if isinstance(text_value, str) and text_value.strip():
                    fallback_markdown.append(text_value)

        for item in candidates:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    texts.append({"text": text, "confidence": None})
                continue

            if isinstance(item, dict):
                text = (
                    item.get("block_content")
                    or item.get("text")
                    or item.get("rec_text")
                    or item.get("content")
                    or ""
                )
                confidence = item.get("confidence")
                if confidence is None:
                    confidence = item.get("score")
                if confidence is None:
                    confidence = item.get("rec_score")
                polygon = (
                    item.get("polygon")
                    or item.get("poly")
                    or item.get("points")
                    or item.get("rec_poly")
                    or item.get("text_region")
                )
                bbox = item.get("bbox")
            else:
                # Fallback for older VL-style block objects if the caller passes
                # the un-serialized result object.
                text = (
                    getattr(item, "content", None)
                    or getattr(item, "text", None)
                    or getattr(item, "rec_text", None)
                    or ""
                )
                confidence = getattr(item, "confidence", None)
                if confidence is None:
                    confidence = getattr(item, "score", None)
                if confidence is None:
                    confidence = getattr(item, "rec_score", None)
                polygon = (
                    getattr(item, "polygon", None)
                    or getattr(item, "poly", None)
                    or getattr(item, "points", None)
                    or getattr(item, "rec_poly", None)
                    or getattr(item, "text_region", None)
                )
                bbox = getattr(item, "bbox", None)

            text = str(text).strip()
            if not text:
                continue

            normalized_polygon = self._normalize_ocr_polygon(polygon)
            normalized_bbox = None
            if isinstance(bbox, np.ndarray):
                bbox = bbox.tolist()
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                try:
                    normalized_bbox = [round(float(v), 2) for v in bbox]
                except Exception:
                    normalized_bbox = None
            if normalized_bbox is None:
                normalized_bbox = self._polygon_to_bbox(normalized_polygon)

            texts.append(
                {
                    "text": text,
                    "confidence": float(confidence) if isinstance(confidence, (int, float)) else None,
                    "polygon": normalized_polygon,
                    "bbox": normalized_bbox,
                }
            )

        # Fallback: keep useful text-only output if structured OCR list is absent
        if not texts:
            for markdown_text in fallback_markdown:
                for line in markdown_text.splitlines():
                    line = line.strip()
                    if line:
                        texts.append({"text": line, "confidence": None})

        return texts

    def _parse_ocr_texts(self, *payloads: Any) -> list[dict[str, Any]]:
        """Try multiple OCR payload shapes and return the first non-empty parse."""
        fallback_texts: list[dict[str, Any]] = []
        for payload in payloads:
            if payload is None:
                continue
            parsed_texts = self._extract_ocr_texts_from_result(payload)
            if parsed_texts:
                return parsed_texts
            if not fallback_texts:
                fallback_texts = parsed_texts
        return fallback_texts

    @staticmethod
    def _materialize_ocr_results(results: Any) -> list[Any]:
        """Convert PaddleOCR iterables into a concrete list once."""
        if results is None:
            return []
        if isinstance(results, list):
            return results
        return list(results)

    def _build_ocr_response_from_results(self, results: Any) -> dict[str, Any]:
        """Normalize PaddleOCR outputs into the MCP OCR response shape."""
        results = self._materialize_ocr_results(results)

        first_result = results[0] if results else {}
        result_dict = self._result_to_dict(first_result)

        for payload in (first_result, result_dict):
            if isinstance(payload, dict):
                error_message = payload.get("error")
                if isinstance(error_message, str) and error_message.strip():
                    logger.error("❌ OCR pipeline returned an error payload: %s", error_message)
                    return {"success": False, "error": error_message}

        texts = self._parse_ocr_texts(result_dict, first_result)
        debug = None
        if not texts:
            result_keys = list(result_dict.keys()) if isinstance(result_dict, dict) else []
            if VISION_MCP_OCR_DEBUG:
                raw_json = getattr(first_result, "json", None)
                if callable(raw_json):
                    try:
                        raw_json = raw_json()
                    except Exception as exc:
                        raw_json = {"json_error": str(exc)}
                debug = {
                    "result_keys": result_keys,
                    "result_preview": repr(result_dict)[:4000],
                    "raw_result_type": type(first_result).__name__,
                    "raw_json_preview": repr(raw_json)[:4000],
                }
            logger.warning(
                "⚠️ OCR returned no parsed text. result_dict keys=%s, raw_result_type=%s",
                result_keys,
                type(first_result).__name__,
            )

        logger.info(f"✅ OCR completed: found {len(texts)} text regions")
        response = {
            "success": True,
            "texts": texts,
            "count": len(texts),
            "summary": f"Found {len(texts)} text regions",
            "engine": "PaddleOCR",
        }
        if debug is not None:
            response["debug"] = debug
        return response

    async def run_ocr(self, image_data: str) -> dict[str, Any]:
        """Run OCR on image"""
        try:
            if 'ocr' not in self.models:
                return {"success": False, "error": "OCR model not loaded"}
            
            image = self.decode_image(image_data)
            image_np = np.array(image)
            if image_np.ndim == 3 and image_np.shape[2] == 3:
                # PaddleOCR's OCR pipeline builds `ReadImage(format="BGR")`, and
                # for numpy.ndarray inputs that reader returns the array as-is.
                # Convert PIL's RGB array into a contiguous BGR buffer before
                # predict(); a plain [:, :, ::-1] view has negative strides.
                image_np = np.ascontiguousarray(image_np[:, :, ::-1])
            else:
                image_np = np.ascontiguousarray(image_np)
            logger.info("🔍 Running OCR...")
            predict_kwargs = self._build_ocr_predict_kwargs()

            results = self.models['ocr'].predict(image_np, **predict_kwargs)
            results = self._materialize_ocr_results(results)
            return self._build_ocr_response_from_results(results)
        except Exception as e:
            logger.error(f"❌ OCR error: {e}")
            return {"success": False, "error": str(e)}

    def run_ocr_path(self, image_path: str) -> dict[str, Any]:
        """Run OCR on an image file path."""
        try:
            if 'ocr' not in self.models:
                return {"success": False, "error": "OCR model not loaded"}

            normalized_image_path = os.path.normpath(os.path.abspath(image_path))
            if not os.path.exists(normalized_image_path):
                return {"success": False, "error": f"Image file not found: {normalized_image_path}"}
            if not os.path.isfile(normalized_image_path):
                return {"success": False, "error": f"Path is not a file: {normalized_image_path}"}

            logger.info("🔍 Running OCR on path: %s", normalized_image_path)
            predict_kwargs = self._build_ocr_predict_kwargs()
            results = self.models['ocr'].predict(normalized_image_path, **predict_kwargs)
            results = self._materialize_ocr_results(results)
            return self._build_ocr_response_from_results(results)
        except Exception as e:
            logger.error(f"❌ OCR path error: {e}")
            return {"success": False, "error": str(e)}

    def run_video_ocr_timeline(
        self,
        video_path: str,
        sampling_fps: float = VIDEO_OCR_TIMELINE_DEFAULT_FPS,
        plate_hint: str | None = None,
        batch_size: int = 1,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Run OCR across an entire video and return a compact timeline summary."""
        try:
            if 'ocr' not in self.models:
                return {"success": False, "error": "OCR model not loaded"}

            try:
                import cv2
            except ImportError:
                return {"success": False, "error": "OpenCV is required for video OCR timeline scanning"}

            normalized_video_path = os.path.normpath(os.path.abspath(video_path))
            if not os.path.exists(normalized_video_path):
                return {"success": False, "error": f"Video file not found: {normalized_video_path}"}
            if not os.path.isfile(normalized_video_path):
                return {"success": False, "error": f"Path is not a file: {normalized_video_path}"}

            try:
                sampling_fps = float(sampling_fps)
            except Exception:
                sampling_fps = VIDEO_OCR_TIMELINE_DEFAULT_FPS
            sampling_fps = max(0.01, min(VIDEO_OCR_TIMELINE_MAX_FPS, sampling_fps))
            try:
                batch_size = int(batch_size)
            except Exception:
                batch_size = 1
            if batch_size <= 0:
                batch_size = 1

            plate_hint_normalized = self._normalize_text_for_match(plate_hint or "")
            video_name = Path(normalized_video_path).stem
            safe_video_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in video_name) or "video"

            if output_path is None:
                results_dir = Path(VIDEO_OCR_RESULTS_DIR)
                results_dir.mkdir(parents=True, exist_ok=True)
                output_path_obj = results_dir / f"ocr_timeline_{safe_video_name}.json"
            else:
                output_path_obj = Path(output_path)
                output_path_obj.parent.mkdir(parents=True, exist_ok=True)

            cap = cv2.VideoCapture(normalized_video_path)
            if not cap.isOpened():
                return {"success": False, "error": f"Failed to open video file: {normalized_video_path}"}

            try:
                video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_frames <= 0:
                    return {"success": False, "error": "Video has no frames"}
                if video_fps <= 0:
                    return {"success": False, "error": f"Invalid video FPS: {video_fps}"}

                duration = total_frames / video_fps

                sample_times: list[float] = []
                step = 1.0 / sampling_fps
                current_time = 0.0
                while current_time <= duration + 1e-6:
                    sample_times.append(current_time)
                    current_time += step
                if not sample_times:
                    sample_times = [0.0]

                frame_indices: list[int] = []
                last_frame_idx: int | None = None
                for sample_time in sample_times:
                    frame_idx = int(round(sample_time * video_fps))
                    frame_idx = max(0, min(total_frames - 1, frame_idx))
                    if last_frame_idx is None or frame_idx != last_frame_idx:
                        frame_indices.append(frame_idx)
                        last_frame_idx = frame_idx

                def _read_frame_at(target_idx: int) -> tuple[np.ndarray | None, int | None]:
                    target_idx = max(0, min(total_frames - 1, int(target_idx)))
                    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                    # Sequential decoding is efficient for nearby samples, but
                    # disastrous for sparse long-video scans: it would decode
                    # every intervening frame even when OCR only needs a few
                    # hundred samples. Seek when the gap exceeds roughly two
                    # seconds, then sequentially bridge only the small decoder
                    # offset left by the backend/keyframe boundary.
                    seek_threshold_frames = max(120, int(round(video_fps * 2.0)))
                    if pos > target_idx or target_idx - pos > seek_threshold_frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                    while pos < target_idx:
                        ok, _ = cap.read()
                        if not ok:
                            return None, None
                        pos += 1

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        return None, None

                    actual_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    if actual_frame_pos < 0:
                        actual_frame_pos = target_idx
                    return frame, actual_frame_pos

                def _run_batched_ocr(items: list[dict[str, Any]]) -> list[list[dict[str, Any]]] | None:
                    if not items:
                        return []
                    predict_kwargs = self._build_ocr_predict_kwargs()
                    batch_inputs = [np.ascontiguousarray(item["frame"]) for item in items]
                    results = self.models['ocr'].predict(batch_inputs, **predict_kwargs)
                    if results is None:
                        results = []
                    if not isinstance(results, list):
                        results = list(results)

                    parsed_results: list[list[dict[str, Any]]] = []
                    for index in range(len(items)):
                        raw_result = results[index] if index < len(results) else {}
                        result_dict = self._result_to_dict(raw_result)
                        parsed_results.append(self._parse_ocr_texts(result_dict, raw_result))
                    return parsed_results

                frames_with_text = 0
                frames_with_errors = 0
                frame_results: list[dict[str, Any]] = []
                plate_matches: list[dict[str, Any]] = []
                text_summary_map: dict[str, dict[str, Any]] = {}
                pending_batch: list[dict[str, Any]] = []

                def _consume_batch(items: list[dict[str, Any]]) -> None:
                    nonlocal frames_with_text, frames_with_errors
                    if not items:
                        return
                    try:
                        batched_texts = _run_batched_ocr(items)
                    except Exception as exc:
                        logger.error("❌ Batched video OCR failed on %s frames: %s", len(items), exc)
                        frames_with_errors += len(items)
                        return

                    if batched_texts is None:
                        frames_with_errors += len(items)
                        return

                    for batch_item, texts in zip(items, batched_texts):
                        visible_texts: list[dict[str, Any]] = []
                        normalized_texts_seen: set[str] = set()
                        timestamp = batch_item["actual_frame_pos"] / video_fps

                        for item in texts:
                            text_value = str(item.get("text") or "").strip()
                            if not text_value:
                                continue
                            normalized_text = self._normalize_text_for_match(text_value)
                            visible_texts.append(
                                {
                                    "text": text_value,
                                    "normalized_text": normalized_text,
                                    "confidence": item.get("confidence"),
                                    "bbox": item.get("bbox"),
                                    "polygon": item.get("polygon"),
                                }
                            )

                            if not normalized_text or normalized_text in normalized_texts_seen:
                                continue
                            normalized_texts_seen.add(normalized_text)

                            existing = text_summary_map.get(normalized_text)
                            if existing is None:
                                text_summary_map[normalized_text] = {
                                    "normalized_text": normalized_text,
                                    "examples": [text_value],
                                    "first_timestamp": round(timestamp, 2),
                                    "first_timestamp_formatted": self._format_duration(timestamp),
                                    "last_timestamp": round(timestamp, 2),
                                    "last_timestamp_formatted": self._format_duration(timestamp),
                                    "count": 1,
                                }
                            else:
                                if text_value not in existing["examples"] and len(existing["examples"]) < 3:
                                    existing["examples"].append(text_value)
                                existing["last_timestamp"] = round(timestamp, 2)
                                existing["last_timestamp_formatted"] = self._format_duration(timestamp)
                                existing["count"] += 1

                        if not visible_texts:
                            continue

                        frames_with_text += 1
                        frame_entry = {
                            "timestamp": round(timestamp, 2),
                            "timestamp_formatted": self._format_duration(timestamp),
                            "frame_index": batch_item["actual_frame_pos"],
                            "requested_frame_index": batch_item["requested_frame_idx"],
                            "texts": visible_texts,
                        }
                        frame_results.append(frame_entry)

                        if plate_hint_normalized:
                            matched_texts = self._match_text_window(
                                visible_texts,
                                plate_hint_normalized,
                            )
                            if matched_texts:
                                plate_matches.append(
                                    {
                                        "timestamp": frame_entry["timestamp"],
                                        "timestamp_formatted": frame_entry["timestamp_formatted"],
                                        "frame_index": batch_item["actual_frame_pos"],
                                        "matched_texts": matched_texts,
                                    }
                                )

                for requested_frame_idx in frame_indices:
                    frame, actual_frame_pos = _read_frame_at(requested_frame_idx)
                    if frame is None or actual_frame_pos is None:
                        frames_with_errors += 1
                        continue

                    pending_batch.append(
                        {
                            "frame": frame,
                            "actual_frame_pos": actual_frame_pos,
                            "requested_frame_idx": requested_frame_idx,
                        }
                    )

                    if len(pending_batch) >= batch_size:
                        _consume_batch(pending_batch)
                        pending_batch = []

                if pending_batch:
                    _consume_batch(pending_batch)

                text_summary = sorted(
                    text_summary_map.values(),
                    key=lambda item: (-int(item["count"]), float(item["first_timestamp"])),
                )
                agent_plate_matches = self._compact_timeline_matches(
                    self._strip_polygon_from_timeline_texts(plate_matches)
                )
                agent_frame_results = self._strip_polygon_from_timeline_texts(frame_results)

                if not frame_results and frames_with_errors >= len(frame_indices):
                    failure_result = {
                        "success": False,
                        "error": "Video OCR failed on every sampled frame",
                        "video_path": normalized_video_path,
                        "video_duration": round(duration, 2),
                        "video_duration_formatted": self._format_duration(duration),
                        "video_fps": round(video_fps, 3),
                        "sampling_fps": sampling_fps,
                        "sampling_fps_note": "Suggested escalation path: 0.2 -> 0.5 -> 1.0",
                        "batch_size": batch_size,
                        "frames_scanned": len(frame_indices),
                        "frames_with_text": frames_with_text,
                        "frames_with_ocr_errors": frames_with_errors,
                        "center_crop_ratio": 1.0,
                        "plate_hint": plate_hint or "",
                        "plate_hint_normalized": plate_hint_normalized,
                        "plate_matches": agent_plate_matches,
                        "text_summary": text_summary,
                        "frame_results": agent_frame_results,
                    }
                    try:
                        with output_path_obj.open("w", encoding="utf-8") as f:
                            json.dump(failure_result, f, ensure_ascii=False, indent=2)
                    except Exception as exc:
                        logger.warning("Failed to persist video OCR timeline to %s: %s", output_path_obj, exc)
                        failure_result["output_path_error"] = str(exc)
                    failure_result["output_path"] = str(output_path_obj)
                    if plate_hint_normalized:
                        return {
                            "success": False,
                            "error": "Video OCR failed on every sampled frame",
                            "video_path": normalized_video_path,
                            "sampling_fps": sampling_fps,
                            "sampling_fps_note": "Suggested escalation path: 0.2 -> 0.5 -> 1.0",
                            "plate_hint": plate_hint or "",
                            "plate_match_count": len(agent_plate_matches),
                            "plate_matches": agent_plate_matches,
                            "output_path": str(output_path_obj),
                        }
                    return failure_result

                full_result = {
                    "success": True,
                    "video_path": normalized_video_path,
                    "video_duration": round(duration, 2),
                    "video_duration_formatted": self._format_duration(duration),
                    "video_fps": round(video_fps, 3),
                    "sampling_fps": sampling_fps,
                    "sampling_fps_note": "Suggested escalation path: 0.2 -> 0.5 -> 1.0",
                    "batch_size": batch_size,
                    "frames_scanned": len(frame_indices),
                    "frames_with_text": frames_with_text,
                    "frames_with_ocr_errors": frames_with_errors,
                    "center_crop_ratio": 1.0,
                    "plate_hint": plate_hint or "",
                    "plate_hint_normalized": plate_hint_normalized,
                    "plate_matches": plate_matches,
                    "text_summary": text_summary,
                    "frame_results": frame_results,
                }

                try:
                    with output_path_obj.open("w", encoding="utf-8") as f:
                        json.dump(full_result, f, ensure_ascii=False, indent=2)
                except Exception as exc:
                    logger.warning("Failed to persist video OCR timeline to %s: %s", output_path_obj, exc)
                    full_result["output_path_error"] = str(exc)

                summary_parts = [
                    f"Scanned {len(frame_indices)} frames at {sampling_fps:.2f} FPS",
                    f"found OCR text in {frames_with_text} frames",
                ]
                if plate_hint_normalized:
                    summary_parts.append(
                        f"plate hint '{plate_hint}' matched {len(plate_matches)} frames"
                    )

                if plate_hint_normalized:
                    return {
                        "success": True,
                        "video_path": normalized_video_path,
                        "sampling_fps": sampling_fps,
                        "sampling_fps_note": "Suggested escalation path: 0.2 -> 0.5 -> 1.0",
                        "plate_hint": plate_hint or "",
                        "plate_match_count": len(agent_plate_matches),
                        "plate_matches": agent_plate_matches,
                        "output_path": str(output_path_obj),
                        "summary": ", ".join(summary_parts) + ".",
                    }

                return {
                    "success": True,
                    "video_path": normalized_video_path,
                    "video_duration": round(duration, 2),
                    "video_duration_formatted": self._format_duration(duration),
                    "sampling_fps": sampling_fps,
                    "sampling_fps_note": "Suggested escalation path: 0.2 -> 0.5 -> 1.0",
                    "batch_size": batch_size,
                    "frames_scanned": len(frame_indices),
                    "frames_with_text": frames_with_text,
                    "frames_with_ocr_errors": frames_with_errors,
                    "center_crop_ratio": 1.0,
                    "plate_hint": plate_hint or "",
                    "plate_matches": agent_plate_matches,
                    "top_texts": text_summary[:20],
                    "timeline_preview": agent_frame_results[:20],
                    "output_path": str(output_path_obj),
                    "summary": ", ".join(summary_parts) + ".",
                }
            finally:
                cap.release()
        except Exception as e:
            logger.error(f"❌ Video OCR timeline error: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    # ==================== ReID ====================
    async def run_reid_match(
        self,
        image_1: Image.Image,
        image_2: Image.Image,
        source_image_path_1: str,
        source_image_path_2: str,
        bbox_1: Any = None,
        bbox_2: Any = None,
        cam_label_1: Any = None,
        view_label_1: Any = None,
        cam_label_2: Any = None,
        view_label_2: Any = None,
        object_type: str = "object",
        score_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Compare two image regions and decide whether they likely show the same target."""
        try:
            if 'reid' not in self.models or 'reid_cfg' not in self.models or 'reid_transform' not in self.models:
                return {"success": False, "error": "ReID model not loaded"}

            crop_1, used_bbox_1 = self._prepare_reid_crop(image_1, bbox_1)
            crop_2, used_bbox_2 = self._prepare_reid_crop(image_2, bbox_2)
            normalized_cam_label_1 = self._coerce_optional_int(cam_label_1)
            normalized_view_label_1 = self._coerce_optional_int(view_label_1)
            normalized_cam_label_2 = self._coerce_optional_int(cam_label_2)
            normalized_view_label_2 = self._coerce_optional_int(view_label_2)
            embedding_1 = self._compute_reid_embedding(
                crop_1,
                cam_label=normalized_cam_label_1,
                view_label=normalized_view_label_1,
            )
            embedding_2 = self._compute_reid_embedding(
                crop_2,
                cam_label=normalized_cam_label_2,
                view_label=normalized_view_label_2,
            )
            distance = self._compute_reid_distance(embedding_1, embedding_2)
            similarity = self._distance_to_similarity(distance)
            similarity_threshold = self._resolve_reid_threshold(object_type, score_threshold)
            distance_threshold = self._similarity_threshold_to_distance(similarity_threshold)
            match_level = self._describe_reid_similarity(similarity, similarity_threshold)

            return {
                "success": True,
                "object_type": object_type,
                "distance": round(distance, 4),
                "similarity": round(similarity, 4),
                "distance_threshold": round(distance_threshold, 4),
                "score_threshold": round(similarity_threshold, 4),
                "same_identity_likely": distance <= distance_threshold,
                "match_level": match_level,
                "query": {
                    "image_path": source_image_path_1,
                    "bbox": used_bbox_1,
                    "cam_label": normalized_cam_label_1,
                    "view_label": normalized_view_label_1,
                    "crop_resolution": f"{crop_1.size[0]}x{crop_1.size[1]}",
                },
                "reference": {
                    "image_path": source_image_path_2,
                    "bbox": used_bbox_2,
                    "cam_label": normalized_cam_label_2,
                    "view_label": normalized_view_label_2,
                    "crop_resolution": f"{crop_2.size[0]}x{crop_2.size[1]}",
                },
                "summary": (
                    f"ReID distance={distance:.4f}, similarity={similarity:.4f}, "
                    f"distance_threshold={distance_threshold:.4f}, "
                    f"decision={match_level}."
                ),
            }
        except Exception as e:
            logger.error(f"❌ ReID match error: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    async def run_reid_search(
        self,
        query_image: Image.Image,
        query_image_path: str,
        candidates: list[dict[str, Any]],
        query_bbox: Any = None,
        query_cam_label: Any = None,
        query_view_label: Any = None,
        object_type: str = "object",
        topk: int = 5,
        score_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Rank multiple candidate regions against a reference target crop."""
        try:
            if 'reid' not in self.models or 'reid_cfg' not in self.models or 'reid_transform' not in self.models:
                return {"success": False, "error": "ReID model not loaded"}

            if not candidates:
                return {"success": False, "error": "At least one candidate is required"}

            topk = max(1, min(int(topk), 50))
            similarity_threshold = self._resolve_reid_threshold(object_type, score_threshold)
            distance_threshold = self._similarity_threshold_to_distance(similarity_threshold)

            query_crop, used_query_bbox = self._prepare_reid_crop(query_image, query_bbox)
            normalized_query_cam_label = self._coerce_optional_int(query_cam_label)
            normalized_query_view_label = self._coerce_optional_int(query_view_label)
            query_embedding = self._compute_reid_embedding(
                query_crop,
                cam_label=normalized_query_cam_label,
                view_label=normalized_query_view_label,
            )

            ranked_candidates: list[dict[str, Any]] = []
            candidate_errors: list[dict[str, Any]] = []

            for index, candidate in enumerate(candidates):
                try:
                    candidate_image = candidate["image"]
                    candidate_crop, used_candidate_bbox = self._prepare_reid_crop(candidate_image, candidate.get("bbox"))
                    normalized_candidate_cam_label = self._coerce_optional_int(candidate.get("cam_label"))
                    normalized_candidate_view_label = self._coerce_optional_int(candidate.get("view_label"))
                    candidate_embedding = self._compute_reid_embedding(
                        candidate_crop,
                        cam_label=normalized_candidate_cam_label,
                        view_label=normalized_candidate_view_label,
                    )
                    distance = self._compute_reid_distance(query_embedding, candidate_embedding)
                    similarity = self._distance_to_similarity(distance)
                    ranked_candidates.append(
                        {
                            "rank_candidate_index": index,
                            "candidate_id": candidate.get("candidate_id") or f"candidate_{index}",
                            "image_path": candidate["image_path"],
                            "bbox": used_candidate_bbox,
                            "cam_label": normalized_candidate_cam_label,
                            "view_label": normalized_candidate_view_label,
                            "timestamp": candidate.get("timestamp"),
                            "note": candidate.get("note"),
                            "crop_resolution": f"{candidate_crop.size[0]}x{candidate_crop.size[1]}",
                            "distance": round(distance, 4),
                            "similarity": round(similarity, 4),
                            "same_identity_likely": distance <= distance_threshold,
                            "match_level": self._describe_reid_similarity(similarity, similarity_threshold),
                        }
                    )
                except Exception as exc:
                    candidate_errors.append(
                        {
                            "rank_candidate_index": index,
                            "candidate_id": candidate.get("candidate_id") or f"candidate_{index}",
                            "image_path": candidate.get("image_path"),
                            "error": str(exc),
                        }
                    )

            ranked_candidates.sort(key=lambda item: item["distance"])
            top_matches = ranked_candidates[:topk]
            best_match = top_matches[0] if top_matches else None

            return {
                "success": True,
                "object_type": object_type,
                "distance_threshold": round(distance_threshold, 4),
                "score_threshold": round(similarity_threshold, 4),
                "query": {
                    "image_path": query_image_path,
                    "bbox": used_query_bbox,
                    "cam_label": normalized_query_cam_label,
                    "view_label": normalized_query_view_label,
                    "crop_resolution": f"{query_crop.size[0]}x{query_crop.size[1]}",
                },
                "candidate_count": len(candidates),
                "valid_candidate_count": len(ranked_candidates),
                "candidate_error_count": len(candidate_errors),
                "best_match": best_match,
                "top_matches": top_matches,
                "candidate_errors": candidate_errors,
                "summary": (
                    f"Ranked {len(ranked_candidates)} valid candidates against the query target "
                    f"with distance_threshold={distance_threshold:.4f}."
                ),
            }
        except Exception as e:
            logger.error(f"❌ ReID search error: {e}", exc_info=True)
            return {"success": False, "error": str(e)}

    # ==================== Object Detection ====================
    async def run_object_detection(
        self,
        image_data: str,
        text_prompt: str = "object",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25
    ) -> dict[str, Any]:
        """Run object detection with Grounding DINO"""
        try:
            if 'dino' not in self.models or 'dino_processor' not in self.models:
                return {"success": False, "error": "Grounding DINO model not loaded"}
            
            image = self.decode_image(image_data)
            
            if "." in text_prompt:
                text_labels = [[label.strip() for label in text_prompt.split(".")]]
            else:
                text_labels = [[text_prompt]]
            
            logger.info(f"🎯 Running object detection with prompt: {text_labels}")
            
            inputs = self.models['dino_processor'](
                images=image,
                text=text_labels,
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.models['dino'](**inputs)
            
            results = self.models['dino_processor'].post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[image.size[::-1]]
            )
            
            result = results[0]
            detections = []
            for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
                detections.append({
                    "label": label,
                    "confidence": round(score.item(), 3),
                    "bbox": [round(x, 2) for x in box.tolist()],
                })
            
            logger.info(f"✅ Detection completed: found {len(detections)} objects")
            return {
                "success": True,
                "detections": detections,
                "count": len(detections),
                "prompt": text_prompt,
                "summary": f"Found {len(detections)} objects: {', '.join([d['label'] for d in detections[:5]])}"
            }
        except Exception as e:
            logger.error(f"❌ Detection error: {e}")
            return {"success": False, "error": str(e)}

    async def run_video_object_detection_timeline(
        self,
        video_path: str,
        text_prompt: str,
        start_time: float | None = None,
        end_time: float | None = None,
        sampling_fps: float = 0.1,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
        output_path: str | None = None,
    ) -> dict[str, Any]:
        """Run object detection over sampled video frames within a time window."""
        try:
            if 'dino' not in self.models or 'dino_processor' not in self.models:
                return {"success": False, "error": "Grounding DINO model not loaded"}

            try:
                import cv2
            except ImportError:
                return {"success": False, "error": "OpenCV is required for video object detection timeline scanning"}

            normalized_video_path = os.path.normpath(os.path.abspath(video_path))
            if not os.path.exists(normalized_video_path):
                return {"success": False, "error": f"Video file not found: {normalized_video_path}"}
            if not os.path.isfile(normalized_video_path):
                return {"success": False, "error": f"Path is not a file: {normalized_video_path}"}

            try:
                sampling_fps = float(sampling_fps)
            except Exception:
                sampling_fps = 0.1
            if sampling_fps <= 0:
                return {"success": False, "error": "sampling_fps must be in the range (0, 1]"}
            sampling_fps = min(sampling_fps, 1.0)

            box_threshold = float(box_threshold)
            text_threshold = float(text_threshold)

            video_name = Path(normalized_video_path).stem
            safe_video_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in video_name) or "video"
            safe_prompt = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text_prompt.strip())[:80] or "object"

            if output_path is None:
                results_dir = Path(VIDEO_OCR_RESULTS_DIR)
                results_dir.mkdir(parents=True, exist_ok=True)
                output_path_obj = results_dir / f"detect_timeline_{safe_video_name}_{safe_prompt}.json"
            else:
                output_path_obj = Path(output_path)
                output_path_obj.parent.mkdir(parents=True, exist_ok=True)

            cap = cv2.VideoCapture(normalized_video_path)
            if not cap.isOpened():
                return {"success": False, "error": f"Failed to open video file: {normalized_video_path}"}

            try:
                video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_frames <= 0:
                    return {"success": False, "error": "Video has no frames"}
                if video_fps <= 0:
                    return {"success": False, "error": f"Invalid video FPS: {video_fps}"}

                duration = total_frames / video_fps

                start_time = 0.0 if start_time is None else max(0.0, float(start_time))
                end_time = duration if end_time is None else min(duration, max(0.0, float(end_time)))
                if end_time < start_time:
                    return {"success": False, "error": f"end_time ({end_time}) must be >= start_time ({start_time})"}

                sample_times: list[float] = []
                step = 1.0 / sampling_fps
                current_time = start_time
                while current_time <= end_time + 1e-6:
                    sample_times.append(current_time)
                    current_time += step
                if not sample_times:
                    sample_times = [start_time]

                frame_indices: list[int] = []
                last_frame_idx: int | None = None
                for sample_time in sample_times:
                    frame_idx = int(round(sample_time * video_fps))
                    frame_idx = max(0, min(total_frames - 1, frame_idx))
                    if last_frame_idx is None or frame_idx != last_frame_idx:
                        frame_indices.append(frame_idx)
                        last_frame_idx = frame_idx

                def _read_frame_at(target_idx: int) -> tuple[np.ndarray | None, int | None]:
                    target_idx = max(0, min(total_frames - 1, int(target_idx)))
                    pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                    if pos > target_idx:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
                        pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

                    while pos < target_idx:
                        ok, _ = cap.read()
                        if not ok:
                            return None, None
                        pos += 1

                    ok, frame = cap.read()
                    if not ok or frame is None:
                        return None, None

                    actual_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                    if actual_frame_pos < 0:
                        actual_frame_pos = target_idx
                    return frame, actual_frame_pos

                frames_with_detections = 0
                frames_with_errors = 0
                total_detections = 0
                max_detections_in_frame = 0
                frame_results: list[dict[str, Any]] = []
                detection_summary_map: dict[str, dict[str, Any]] = {}

                for requested_frame_idx in frame_indices:
                    frame, actual_frame_pos = _read_frame_at(requested_frame_idx)
                    if frame is None or actual_frame_pos is None:
                        frames_with_errors += 1
                        continue

                    frame_b64 = self._encode_frame_to_base64(frame)
                    detection_result = await self.run_object_detection(
                        frame_b64,
                        text_prompt=text_prompt,
                        box_threshold=box_threshold,
                        text_threshold=text_threshold,
                    )
                    if not detection_result.get("success"):
                        frames_with_errors += 1
                        continue

                    detections = detection_result.get("detections") or []
                    if not detections:
                        continue

                    timestamp = actual_frame_pos / video_fps
                    frames_with_detections += 1
                    total_detections += len(detections)
                    max_detections_in_frame = max(max_detections_in_frame, len(detections))

                    frame_results.append(
                        {
                            "timestamp": round(timestamp, 2),
                            "timestamp_formatted": self._format_duration(timestamp),
                            "frame_index": actual_frame_pos,
                            "requested_frame_index": requested_frame_idx,
                            "detection_count": len(detections),
                            "detections": detections,
                        }
                    )

                    labels_seen: set[str] = set()
                    for detection in detections:
                        label = str(detection.get("label") or "").strip() or "object"
                        confidence = detection.get("confidence")
                        summary_entry = detection_summary_map.get(label)
                        if summary_entry is None:
                            detection_summary_map[label] = {
                                "label": label,
                                "first_timestamp": round(timestamp, 2),
                                "first_timestamp_formatted": self._format_duration(timestamp),
                                "last_timestamp": round(timestamp, 2),
                                "last_timestamp_formatted": self._format_duration(timestamp),
                                "frame_count": 1 if label not in labels_seen else 0,
                                "detection_count": 1,
                                "max_confidence": confidence,
                            }
                        else:
                            summary_entry["last_timestamp"] = round(timestamp, 2)
                            summary_entry["last_timestamp_formatted"] = self._format_duration(timestamp)
                            if label not in labels_seen:
                                summary_entry["frame_count"] += 1
                            summary_entry["detection_count"] += 1
                            if confidence is not None and (
                                summary_entry.get("max_confidence") is None
                                or float(confidence) > float(summary_entry["max_confidence"])
                            ):
                                summary_entry["max_confidence"] = confidence
                        labels_seen.add(label)

                detection_summary = sorted(
                    detection_summary_map.values(),
                    key=lambda item: (-int(item["detection_count"]), float(item["first_timestamp"])),
                )

                full_result = {
                    "success": True,
                    "video_path": normalized_video_path,
                    "video_duration": round(duration, 2),
                    "video_duration_formatted": self._format_duration(duration),
                    "video_fps": round(video_fps, 3),
                    "start_time": round(start_time, 2),
                    "start_time_formatted": self._format_duration(start_time),
                    "end_time": round(end_time, 2),
                    "end_time_formatted": self._format_duration(end_time),
                    "sampling_fps": sampling_fps,
                    "sampling_fps_note": "Suggested escalation path: 0.1 -> 0.2 -> 0.5 -> 1.0",
                    "prompt": text_prompt,
                    "box_threshold": box_threshold,
                    "text_threshold": text_threshold,
                    "frames_scanned": len(frame_indices),
                    "frames_with_detections": frames_with_detections,
                    "frames_with_errors": frames_with_errors,
                    "total_detections": total_detections,
                    "max_detections_in_frame": max_detections_in_frame,
                    "detection_summary": detection_summary,
                    "frame_results": frame_results,
                }

                try:
                    with output_path_obj.open("w", encoding="utf-8") as f:
                        json.dump(full_result, f, ensure_ascii=False, indent=2)
                except Exception as exc:
                    logger.warning("Failed to persist detection timeline to %s: %s", output_path_obj, exc)
                    full_result["output_path_error"] = str(exc)

                summary_parts = [
                    f"Scanned {len(frame_indices)} frames from {self._format_duration(start_time)} to {self._format_duration(end_time)}",
                    f"found detections in {frames_with_detections} frames",
                    f"total detections={total_detections}",
                ]
                def _compact_frame_entry(frame_entry: dict[str, Any]) -> dict[str, Any]:
                    return {
                        "timestamp": frame_entry["timestamp"],
                        "timestamp_formatted": self._format_duration(float(frame_entry["timestamp"])),
                        "detection_count": frame_entry["detection_count"],
                        "bboxes": [
                            detection.get("bbox")
                            for detection in frame_entry.get("detections", [])
                            if detection.get("bbox") is not None
                        ],
                    }

                def _build_detection_segments(frame_entries: list[dict[str, Any]], sample_step: float) -> list[dict[str, Any]]:
                    if not frame_entries:
                        return []

                    segments: list[list[dict[str, Any]]] = []
                    current_segment: list[dict[str, Any]] = [frame_entries[0]]
                    max_gap = max(sample_step * 1.5, 1e-6)

                    for frame_entry in frame_entries[1:]:
                        previous_entry = current_segment[-1]
                        gap = float(frame_entry["timestamp"]) - float(previous_entry["timestamp"])
                        if gap <= max_gap:
                            current_segment.append(frame_entry)
                        else:
                            segments.append(current_segment)
                            current_segment = [frame_entry]

                    if current_segment:
                        segments.append(current_segment)

                    compact_segments: list[dict[str, Any]] = []
                    for segment_entries in segments:
                        first_entry = segment_entries[0]
                        last_entry = segment_entries[-1]
                        densest_entry = max(
                            segment_entries,
                            key=lambda item: (
                                int(item.get("detection_count", 0)),
                                -float(item.get("timestamp", 0.0)),
                            ),
                        )

                        keyframes: list[dict[str, Any]] = []
                        seen_timestamps: set[float] = set()
                        for candidate in (first_entry, densest_entry, last_entry):
                            candidate_ts = float(candidate["timestamp"])
                            if candidate_ts in seen_timestamps:
                                continue
                            keyframes.append(_compact_frame_entry(candidate))
                            seen_timestamps.add(candidate_ts)

                        segment_detection_total = sum(int(item.get("detection_count", 0)) for item in segment_entries)
                        compact_segments.append(
                            {
                                "start_time": first_entry["timestamp"],
                                "start_time_formatted": self._format_duration(float(first_entry["timestamp"])),
                                "end_time": last_entry["timestamp"],
                                "end_time_formatted": self._format_duration(float(last_entry["timestamp"])),
                                "sampled_detection_frames": len(segment_entries),
                                "total_detections_in_segment": segment_detection_total,
                                "max_detection_count": max(int(item.get("detection_count", 0)) for item in segment_entries),
                                "keyframes": keyframes,
                            }
                        )

                    return compact_segments

                detection_segments = _build_detection_segments(frame_results, step)
                if detection_segments:
                    summary_parts.append(f"merged into {len(detection_segments)} detection segments")

                return {
                    "success": True,
                    "video_path": normalized_video_path,
                    "start_time": round(start_time, 2),
                    "end_time": round(end_time, 2),
                    "sampling_fps": sampling_fps,
                    "sampling_fps_note": "Suggested escalation path: 0.1 -> 0.2 -> 0.5 -> 1.0",
                    "frames_scanned": len(frame_indices),
                    "frames_with_detections": frames_with_detections,
                    "frames_with_errors": frames_with_errors,
                    "total_detections": total_detections,
                    "detection_segment_count": len(detection_segments),
                    "detection_segments": detection_segments,
                    "output_path": str(output_path_obj),
                    "summary": ", ".join(summary_parts) + ".",
                }
            finally:
                cap.release()
        except Exception as e:
            logger.error(f"❌ Video object detection timeline error: {e}", exc_info=True)
            return {"success": False, "error": str(e)}
    
    # ==================== Depth Estimation (Heatmap Only) ====================
    def _create_depth_visualization_with_legend(self, depth_normalized: np.ndarray) -> Image.Image:
        """Create depth heatmap with colorbar legend"""
        import cv2
        from PIL import ImageDraw, ImageFont
        
        h, w = depth_normalized.shape
        depth_uint8 = (depth_normalized * 255).astype(np.uint8)
        depth_colored = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_TURBO)
        depth_colored_rgb = cv2.cvtColor(depth_colored, cv2.COLOR_BGR2RGB)
        
        # Layout
        colorbar_width = max(25, min(35, w // 25))
        colorbar_height = int(h * 0.5)
        margin_left, margin_right, margin_top = 15, 42, 15
        colorbar_x = w + margin_left
        colorbar_y_start = margin_top
        colorbar_y_end = colorbar_y_start + colorbar_height
        total_width = w + margin_left + colorbar_width + margin_right
        
        canvas = np.ones((h, total_width, 3), dtype=np.uint8) * 255
        canvas[:, :w, :] = depth_colored_rgb
        
        # Colorbar gradient
        gradient = np.linspace(255, 0, colorbar_height).astype(np.uint8)
        gradient = np.tile(gradient.reshape(-1, 1), (1, colorbar_width))
        gradient_colored = cv2.applyColorMap(gradient, cv2.COLORMAP_TURBO)
        gradient_colored_rgb = cv2.cvtColor(gradient_colored, cv2.COLOR_BGR2RGB)
        canvas[colorbar_y_start:colorbar_y_end, colorbar_x:colorbar_x + colorbar_width, :] = gradient_colored_rgb
        cv2.rectangle(canvas, (colorbar_x, colorbar_y_start), (colorbar_x + colorbar_width, colorbar_y_end), (0, 0, 0), 1)
        
        # Labels
        canvas_pil = Image.fromarray(canvas)
        draw = ImageDraw.Draw(canvas_pil)
        font_size = max(11, min(14, h // 35))
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except:
            font = ImageFont.load_default()
        
        label_x = colorbar_x + colorbar_width + 8
        draw.text((label_x, colorbar_y_start - font_size // 2), "Near", fill=(0, 0, 0), font=font)
        draw.text((label_x, colorbar_y_end - font_size // 2), "Far", fill=(0, 0, 0), font=font)
        
        title_x = colorbar_x + (colorbar_width - 30) // 2
        draw.text((title_x, colorbar_y_end + 8), "Depth", fill=(60, 60, 60), font=font)
        
        return canvas_pil

    async def run_depth_estimation(self, image_data: str, output_path: str = None) -> dict[str, Any]:
        """Run depth estimation, return heatmap path"""
        try:
            if 'depth' not in self.models:
                return {"success": False, "error": "Depth model not loaded"}
            
            image = self.decode_image(image_data)
            original_size = image.size
            logger.info(f"🌊 Running depth estimation on image {original_size}...")
            
            inputs = self.models['depth_processor'](images=image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                outputs = self.models['depth'](**inputs)
                predicted_depth = outputs.predicted_depth
            
            depth_map = torch.nn.functional.interpolate(
                predicted_depth.unsqueeze(1),
                size=(original_size[1], original_size[0]),
                mode="bicubic",
                align_corners=False
            ).squeeze()
            
            depth_np = depth_map.cpu().numpy()
            depth_normalized = (depth_np - depth_np.min()) / (depth_np.max() - depth_np.min() + 1e-8)
            
            if not output_path:
                import time
                results_dir = Path(VIDEO_OCR_RESULTS_DIR).expanduser().resolve()
                results_dir.mkdir(parents=True, exist_ok=True)
                output_path = str(results_dir / f"depth_{int(time.time() * 1000)}.png")
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            viz_image = self._create_depth_visualization_with_legend(depth_normalized)
            viz_image.save(output_path)
            
            logger.info(f"✅ Depth heatmap saved to: {output_path}")
            return {
                "success": True,
                "depth_heatmap_path": output_path,
                "interpretation": "Red/Orange = Near, Yellow/Green = Mid, Blue/Cyan = Far."
            }
        except Exception as e:
            logger.error(f"❌ Depth estimation error: {e}")
            return {"success": False, "error": str(e)}
    
    # ==================== Optical Flow (Heatmap Only) ====================
    def _make_colorwheel(self):
        """Generate Middlebury color wheel"""
        RY, YG, GC, CB, BM, MR = 15, 6, 4, 11, 13, 6
        ncols = RY + YG + GC + CB + BM + MR
        colorwheel = np.zeros((ncols, 3))
        col = 0
        colorwheel[0:RY, 0] = 255
        colorwheel[0:RY, 1] = np.floor(255 * np.arange(0, RY) / RY)
        col += RY
        colorwheel[col:col+YG, 0] = 255 - np.floor(255 * np.arange(0, YG) / YG)
        colorwheel[col:col+YG, 1] = 255
        col += YG
        colorwheel[col:col+GC, 1] = 255
        colorwheel[col:col+GC, 2] = np.floor(255 * np.arange(0, GC) / GC)
        col += GC
        colorwheel[col:col+CB, 1] = 255 - np.floor(255 * np.arange(0, CB) / CB)
        colorwheel[col:col+CB, 2] = 255
        col += CB
        colorwheel[col:col+BM, 2] = 255
        colorwheel[col:col+BM, 0] = np.floor(255 * np.arange(0, BM) / BM)
        col += BM
        colorwheel[col:col+MR, 2] = 255 - np.floor(255 * np.arange(0, MR) / MR)
        colorwheel[col:col+MR, 0] = 255
        return colorwheel
    
    def _flow_to_color(self, u: np.ndarray, v: np.ndarray, max_flow: float = None) -> np.ndarray:
        """Convert optical flow to RGB using Middlebury color coding"""
        h, w = u.shape
        flow_image = np.zeros((h, w, 3), dtype=np.uint8)
        colorwheel = self._make_colorwheel()
        ncols = colorwheel.shape[0]
        
        rad = np.sqrt(u**2 + v**2)
        if max_flow is None:
            max_flow = np.max(rad)
        if max_flow < 1e-5:
            max_flow = 1.0
        
        eps = np.finfo(float).eps
        u_norm = u / (max_flow + eps)
        v_norm = v / (max_flow + eps)
        rad_norm = np.sqrt(u_norm**2 + v_norm**2)
        
        a = np.arctan2(-v_norm, -u_norm) / np.pi
        fk = (a + 1) / 2 * (ncols - 1)
        k0 = np.floor(fk).astype(np.int32)
        k1 = k0 + 1
        k1[k1 == ncols] = 0
        f = fk - k0
        
        for i in range(3):
            tmp = colorwheel[:, i]
            col0 = tmp[k0] / 255.0
            col1 = tmp[k1] / 255.0
            col = (1 - f) * col0 + f * col1
            idx = (rad_norm <= 1)
            col[idx] = 1 - rad_norm[idx] * (1 - col[idx])
            col[~idx] = col[~idx] * 0.75
            flow_image[:, :, i] = np.floor(255 * col).astype(np.uint8)
        
        return flow_image
    
    def _create_flow_visualization_with_legend(self, flow: np.ndarray, max_magnitude: float) -> Image.Image:
        """Create optical flow visualization with legend"""
        import cv2
        from PIL import ImageDraw, ImageFont
        
        u, v = flow[0], flow[1]
        h, w = u.shape
        
        if max_magnitude < 1e-5:
            max_magnitude = 1.0
        
        flow_rgb = self._flow_to_color(u, v, max_magnitude)
        
        # Layout
        wheel_radius = max(45, min(65, h // 7))
        margin_left, margin_top, margin_right = 30, 15, 20
        legend_width = wheel_radius * 2 + 30
        total_width = w + margin_left + legend_width + margin_right
        
        canvas = np.ones((h, total_width, 3), dtype=np.uint8) * 255
        canvas[:, :w, :] = flow_rgb
        
        # Draw color wheel
        wheel_center_x = w + margin_left + legend_width // 2
        wheel_center_y = margin_top + wheel_radius
        colorwheel = self._make_colorwheel()
        ncols = colorwheel.shape[0]
        
        for y_off in range(-wheel_radius, wheel_radius + 1):
            for x_off in range(-wheel_radius, wheel_radius + 1):
                dist = np.sqrt(x_off**2 + y_off**2)
                if dist <= wheel_radius:
                    px = wheel_center_x + x_off
                    py = wheel_center_y + y_off
                    if 0 <= py < h and 0 <= px < total_width:
                        wheel_angle = np.arctan2(-y_off, -x_off) / np.pi
                        rad_ratio = dist / wheel_radius
                        fk = (wheel_angle + 1) / 2 * (ncols - 1)
                        k0 = int(np.floor(fk)) % ncols
                        k1 = (k0 + 1) % ncols
                        f = fk - np.floor(fk)
                        col = (1 - f) * colorwheel[k0] + f * colorwheel[k1]
                        col = col / 255.0
                        col = 1 - rad_ratio * (1 - col)
                        canvas[py, px, :] = (col * 255).astype(np.uint8)
        
        cv2.circle(canvas, (wheel_center_x, wheel_center_y), wheel_radius, (0, 0, 0), 1)
        
        # Scale bar
        scale_bar_width = wheel_radius * 2 - 20
        scale_bar_height = max(60, min(80, h // 8))
        scale_bar_x = wheel_center_x - scale_bar_width // 2
        scale_bar_y_start = wheel_center_y + wheel_radius + 50
        scale_bar_y_end = min(scale_bar_y_start + scale_bar_height, h - 25)
        
        if scale_bar_y_end - scale_bar_y_start > 10:
            for x in range(scale_bar_x, scale_bar_x + scale_bar_width):
                ratio = (x - scale_bar_x) / scale_bar_width
                gray = int(255 * (1 - ratio))  # 白(255)→黑(0)
                canvas[scale_bar_y_start:scale_bar_y_end, x, :] = [gray, gray, gray]
            cv2.rectangle(canvas, (scale_bar_x, scale_bar_y_start), (scale_bar_x + scale_bar_width, scale_bar_y_end), (0, 0, 0), 1)
        
        # Labels
        canvas_pil = Image.fromarray(canvas)
        draw = ImageDraw.Draw(canvas_pil)
        font_size = max(11, min(14, h // 35))
        
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
        except:
            font = ImageFont.load_default()
        
        # Direction arrows
        arrow_offset = wheel_radius + 12
        draw.text((wheel_center_x + arrow_offset - 4, wheel_center_y - font_size // 2), "→", fill=(0, 0, 0), font=font)
        draw.text((wheel_center_x - arrow_offset - font_size + 2, wheel_center_y - font_size // 2), "←", fill=(0, 0, 0), font=font)
        draw.text((wheel_center_x - font_size // 2, wheel_center_y - arrow_offset - font_size + 9), "↑", fill=(0, 0, 0), font=font)
        draw.text((wheel_center_x - font_size // 2, wheel_center_y + arrow_offset - 10), "↓", fill=(0, 0, 0), font=font)
        
        # Titles
        draw.text((wheel_center_x - 25, wheel_center_y + wheel_radius + 15), "Direction", fill=(50, 50, 50), font=font)
        
        if scale_bar_y_end - scale_bar_y_start > 10:
            draw.text((scale_bar_x - 5, scale_bar_y_start - font_size - 2), "0", fill=(0, 0, 0), font=font)
            draw.text((scale_bar_x + scale_bar_width - 20, scale_bar_y_start - font_size - 2), f"{max_magnitude:.1f}", fill=(0, 0, 0), font=font)
            draw.text((scale_bar_x + scale_bar_width // 2 - 25, scale_bar_y_end + 2), "px/frame", fill=(50, 50, 50), font=font)
        
        return canvas_pil

    async def run_optical_flow(self, image1_data: str, image2_data: str, output_path: str = None) -> dict[str, Any]:
        """Run optical flow estimation, return heatmap path"""
        try:
            if 'raft' not in self.models:
                return {"success": False, "error": "RAFT model not loaded"}
            
            image1 = self.decode_image(image1_data)
            image2 = self.decode_image(image2_data)
            original_size = image1.size
            
            logger.info(f"🌊 Running optical flow estimation, image size: {original_size}")
            
            img1_np = np.array(image1)
            img2_np = np.array(image2)
            img1_tensor = torch.from_numpy(img1_np).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
            img2_tensor = torch.from_numpy(img2_np).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
            
            # Scale to [0, 255] for RAFT
            img1_scaled = img1_tensor * 255.0
            img2_scaled = img2_tensor * 255.0
            
            # Pad to divisible by 8
            _, _, h, w = img1_scaled.shape
            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            if pad_h > 0 or pad_w > 0:
                img1_scaled = torch.nn.functional.pad(img1_scaled, (0, pad_w, 0, pad_h), mode='replicate')
                img2_scaled = torch.nn.functional.pad(img2_scaled, (0, pad_w, 0, pad_h), mode='replicate')
            
            with torch.no_grad():
                flow_predictions = self.models['raft'](img1_scaled, img2_scaled)
            flow = flow_predictions[-1]
            
            if pad_h > 0 or pad_w > 0:
                flow = flow[:, :, :h, :w]
            
            flow_np = flow.squeeze(0).cpu().numpy()
            magnitude = np.sqrt(flow_np[0]**2 + flow_np[1]**2)
            max_magnitude = float(magnitude.max())
            
            if not output_path:
                import time
                results_dir = Path(VIDEO_OCR_RESULTS_DIR).expanduser().resolve()
                results_dir.mkdir(parents=True, exist_ok=True)
                output_path = str(results_dir / f"flow_{int(time.time() * 1000)}.png")
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            viz_image = self._create_flow_visualization_with_legend(flow_np, max_magnitude)
            viz_image.save(output_path)
            
            logger.info(f"✅ Flow visualization saved to: {output_path}")
            return {
                "success": True,
                "flow_visualization_path": output_path,
                "interpretation": "Color = direction (Red=Right, Green=Up, Cyan=Left, Purple=Down), Brightness = speed."
            }
        except Exception as e:
            logger.error(f"❌ Optical flow error: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {"success": False, "error": str(e)}

# Global model manager
model_manager = VisionModelManager()

# ==================== MCP Server ====================
mcp_server = Server("vision-expert-models")
OCR_INFERENCE_LOCK = asyncio.Lock()

@mcp_server.list_tools()
async def list_tools() -> list[Tool]:
    """List currently available vision tools."""
    tools = [
        Tool(
            name="run_ocr_model",
            description=(
                "Extract text from images using PaddleOCR. "
                "Use this as a single-frame close-reading tool after the agent has localized a candidate frame. "
                "Returns text content with confidence scores and the source_image_path."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "Image file path"}
                },
                "required": ["image_path"]
            }
        ),
        Tool(
            name="run_video_ocr_timeline",
            description=(
                "Run OCR over an entire video timeline with agent-chosen sampling_fps in the range (0, 1]. "
                "Use this as a coarse video-wide sweep tool for plate tracking and first-appearance localization tasks. "
                "When the task targets a known plate or target text, usually pass plate_hint so the tool can return matched frames directly. "
                "Start with 0.2 FPS, then increase only if needed, typically 0.2 -> 0.5 -> 1.0. "
                "Returns a compact summary and writes the full OCR timeline JSON to shared storage."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {"type": "string", "description": "Shared video file path"},
                    "sampling_fps": {
                        "type": "number",
                        "description": "Sampling FPS for the coarse OCR sweep. Start at 0.2 and only increase if needed. Valid range: (0, 1].",
                        "default": 0.2
                    },
                    "plate_hint": {"type": "string", "description": "Usually provide this when a target plate / target text is known. Matched frames will be highlighted and returned to the agent."},
                    "batch_size": {"type": "integer", "description": "Number of frames to submit per OCR predict() call", "default": 1},
                    "output_path": {"type": "string", "description": "Optional JSON output path for full OCR timeline"}
                },
                "required": ["video_path"]
            }
        ),
        Tool(
            name="run_object_detect_model",
            description=(
                "Detect objects in images using Grounding DINO. "
                "Open-vocabulary detector - describe objects in natural language. "
                "Returns bounding boxes, labels, and confidence scores."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "Image file path"},
                    "text_prompt": {"type": "string", "description": "Objects to detect (e.g., 'person . car')", "default": "object"},
                    "box_threshold": {"type": "number", "description": "Detection threshold (0-1)", "default": 0.35},
                    "text_threshold": {"type": "number", "description": "Text matching threshold (0-1)", "default": 0.25}
                },
                "required": ["image_path"]
            }
        ),
        Tool(
            name="run_video_object_detect_timeline",
            description=(
                "Run object detection over sampled frames in a chosen video time range. "
                "Use this as a coarse video-wide sweep to find a specific target category before detailed watching or ReID verification. "
                "Start with 0.1 FPS, increase only if needed, and do not exceed 1.0 FPS. "
                "Returns compact detection segments with representative keyframes and bounding boxes, "
                "and writes the full frame-by-frame timeline JSON to shared storage."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "video_path": {"type": "string", "description": "Shared video file path"},
                    "text_prompt": {"type": "string", "description": "Objects to detect with Grounding DINO, e.g. 'car . truck . bus'"},
                    "start_time": {"type": "number", "description": "Optional start time in seconds", "default": 0.0},
                    "end_time": {"type": "number", "description": "Optional end time in seconds; defaults to video end"},
                    "sampling_fps": {"type": "number", "description": "Sampling FPS for the sweep. Start at 0.1, increase only if needed, valid range: (0, 1].", "default": 0.1},
                    "box_threshold": {"type": "number", "description": "Detection threshold (0-1)", "default": 0.35},
                    "text_threshold": {"type": "number", "description": "Text matching threshold (0-1)", "default": 0.25},
                    "output_path": {"type": "string", "description": "Optional JSON output path for the full detection timeline"}
                },
                "required": ["video_path", "text_prompt"]
            }
        ),
        Tool(
            name="run_reid_match_model",
            description=(
                "Compare two image regions and estimate whether they depict the same target identity. "
                "Use this for track re-association, double-count prevention, and second-pass verification after detection."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path_1": {"type": "string", "description": "First image path"},
                    "bbox_1": {
                        "type": "array",
                        "description": "Optional bbox for the target in image 1: [x1, y1, x2, y2]",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4
                    },
                    "cam_label_1": {"type": "integer", "description": "Optional camera label for image 1, matching CLIP-ReID official inference semantics."},
                    "view_label_1": {"type": "integer", "description": "Optional viewpoint label for image 1, matching CLIP-ReID official inference semantics."},
                    "image_path_2": {"type": "string", "description": "Second image path"},
                    "bbox_2": {
                        "type": "array",
                        "description": "Optional bbox for the target in image 2: [x1, y1, x2, y2]",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4
                    },
                    "cam_label_2": {"type": "integer", "description": "Optional camera label for image 2, matching CLIP-ReID official inference semantics."},
                    "view_label_2": {"type": "integer", "description": "Optional viewpoint label for image 2, matching CLIP-ReID official inference semantics."},
                    "object_type": {
                        "type": "string",
                        "description": "Target category chosen from the actual task, such as 'vehicle', 'person', or 'object'.",
                        "default": "object"
                    },
                    "score_threshold": {
                        "type": "number",
                        "description": "Optional heuristic same-identity threshold on cosine similarity."
                    }
                },
                "required": ["image_path_1", "image_path_2"]
            }
        ),
        Tool(
            name="run_reid_search_model",
            description=(
                "Rank multiple candidate regions against a reference target for target re-identification. "
                "Use this to choose the most likely continuation of a target across frames or tracks."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query_image_path": {"type": "string", "description": "Reference target image path"},
                    "query_bbox": {
                        "type": "array",
                        "description": "Optional bbox for the reference target: [x1, y1, x2, y2]",
                        "items": {"type": "number"},
                        "minItems": 4,
                        "maxItems": 4
                    },
                    "query_cam_label": {"type": "integer", "description": "Optional camera label for the query image."},
                    "query_view_label": {"type": "integer", "description": "Optional viewpoint label for the query image."},
                    "candidates": {
                        "type": "array",
                        "description": "Candidate regions to rank against the query target",
                        "items": {
                            "type": "object",
                            "properties": {
                                "image_path": {"type": "string", "description": "Candidate image path"},
                                "bbox": {
                                    "type": "array",
                                    "description": "Optional bbox for the candidate region: [x1, y1, x2, y2]",
                                    "items": {"type": "number"},
                                    "minItems": 4,
                                    "maxItems": 4
                                },
                                "cam_label": {"type": "integer", "description": "Optional camera label for the candidate image."},
                                "view_label": {"type": "integer", "description": "Optional viewpoint label for the candidate image."},
                                "candidate_id": {"type": "string", "description": "Optional stable id for the candidate"},
                                "timestamp": {"type": "number", "description": "Optional candidate timestamp in seconds"},
                                "note": {"type": "string", "description": "Optional note about the candidate"}
                            },
                            "required": ["image_path"]
                        }
                    },
                    "object_type": {
                        "type": "string",
                        "description": "Target category chosen from the actual task, such as 'vehicle', 'person', or 'object'.",
                        "default": "object"
                    },
                    "topk": {"type": "integer", "description": "How many top matches to return", "default": 5},
                    "score_threshold": {
                        "type": "number",
                        "description": "Optional heuristic same-identity threshold on cosine similarity."
                    }
                },
                "required": ["query_image_path", "candidates"]
            }
        ),
        Tool(
            name="run_depth_estimation_model",
            description=(
                "Estimate depth using Depth Anything V2. "
                "Returns path to depth heatmap image. "
                "Heatmap: Red/Orange = Near, Blue/Cyan = Far."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {"type": "string", "description": "Image file path"},
                    "output_path": {"type": "string", "description": "Optional: output path for heatmap"}
                },
                "required": ["image_path"]
            }
        ),
        Tool(
            name="run_optical_flow_model",
            description=(
                "Estimate optical flow between two consecutive frames using RAFT. "
                "Returns path to flow visualization image. "
                "Colors show motion direction, brightness shows speed."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path_1": {"type": "string", "description": "First frame path"},
                    "image_path_2": {"type": "string", "description": "Second frame path"},
                    "output_path": {"type": "string", "description": "Optional: output path for visualization"}
                },
                "required": ["image_path_1", "image_path_2"]
            }
        )
    ]

    loaded_models = set(model_manager.models.keys())
    available_tool_models = {
        "run_ocr_model": {"ocr"},
        "run_video_ocr_timeline": {"ocr"},
        "run_object_detect_model": {"dino", "dino_processor"},
        "run_video_object_detect_timeline": {"dino", "dino_processor"},
        "run_reid_match_model": {"reid", "reid_transform"},
        "run_reid_search_model": {"reid", "reid_transform"},
        "run_depth_estimation_model": {"depth", "depth_processor"},
        "run_optical_flow_model": {"raft"},
    }
    available_tools = [
        tool
        for tool in tools
        if available_tool_models.get(tool.name, set()).issubset(loaded_models)
    ]
    logger.info("Exposing MCP tools: %s", [tool.name for tool in available_tools])
    return available_tools

@mcp_server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Execute vision tool"""
    try:
        logger.info(f"🔧 Tool called: {name}")
        
        def _normalize_local_path(path: str) -> str:
            if not os.path.isabs(path):
                path = os.path.abspath(path)
            return os.path.normpath(path)

        def _read_image_as_base64(path: str) -> str:
            path = _normalize_local_path(path)
            
            if not os.path.exists(path):
                raise FileNotFoundError(f"Image file not found: {path}")
            if not os.path.isfile(path):
                raise ValueError(f"Path is not a file: {path}")
            
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode()

        def _read_image_as_pil(path: str) -> Image.Image:
            path = _normalize_local_path(path)

            if not os.path.exists(path):
                raise FileNotFoundError(f"Image file not found: {path}")
            if not os.path.isfile(path):
                raise ValueError(f"Path is not a file: {path}")

            with Image.open(path) as img:
                return img.convert("RGB")

        if name == "run_ocr_model":
            source_image_path = _normalize_local_path(arguments["image_path"])
            async with OCR_INFERENCE_LOCK:
                result = await asyncio.to_thread(model_manager.run_ocr_path, source_image_path)
            if isinstance(result, dict):
                result["source_image_path"] = source_image_path
        
        elif name == "run_video_ocr_timeline":
            async with OCR_INFERENCE_LOCK:
                result = await asyncio.to_thread(
                    model_manager.run_video_ocr_timeline,
                    arguments["video_path"],
                    sampling_fps=arguments.get("sampling_fps", VIDEO_OCR_TIMELINE_DEFAULT_FPS),
                    plate_hint=arguments.get("plate_hint"),
                    batch_size=arguments.get("batch_size", 1),
                    output_path=arguments.get("output_path"),
                )
        
        elif name == "run_object_detect_model":
            image_b64 = _read_image_as_base64(arguments["image_path"])
            result = await model_manager.run_object_detection(
                image_b64,
                arguments.get("text_prompt", "object"),
                arguments.get("box_threshold", 0.35),
                arguments.get("text_threshold", 0.25)
            )

        elif name == "run_video_object_detect_timeline":
            result = await model_manager.run_video_object_detection_timeline(
                arguments["video_path"],
                text_prompt=arguments["text_prompt"],
                start_time=arguments.get("start_time"),
                end_time=arguments.get("end_time"),
                sampling_fps=arguments.get("sampling_fps", 0.1),
                box_threshold=arguments.get("box_threshold", 0.35),
                text_threshold=arguments.get("text_threshold", 0.25),
                output_path=arguments.get("output_path"),
            )

        elif name == "run_reid_match_model":
            source_image_path_1 = _normalize_local_path(arguments["image_path_1"])
            source_image_path_2 = _normalize_local_path(arguments["image_path_2"])
            image_1 = _read_image_as_pil(source_image_path_1)
            image_2 = _read_image_as_pil(source_image_path_2)
            result = await model_manager.run_reid_match(
                image_1,
                image_2,
                source_image_path_1=source_image_path_1,
                source_image_path_2=source_image_path_2,
                bbox_1=arguments.get("bbox_1"),
                bbox_2=arguments.get("bbox_2"),
                cam_label_1=arguments.get("cam_label_1"),
                view_label_1=arguments.get("view_label_1"),
                cam_label_2=arguments.get("cam_label_2"),
                view_label_2=arguments.get("view_label_2"),
                object_type=arguments.get("object_type", "object"),
                score_threshold=arguments.get("score_threshold"),
            )

        elif name == "run_reid_search_model":
            query_image_path = _normalize_local_path(arguments["query_image_path"])
            query_image = _read_image_as_pil(query_image_path)
            raw_candidates = arguments.get("candidates") or []
            candidates: list[dict[str, Any]] = []
            for candidate in raw_candidates:
                candidate_image_path = _normalize_local_path(candidate["image_path"])
                candidates.append(
                    {
                        "image_path": candidate_image_path,
                        "image": _read_image_as_pil(candidate_image_path),
                        "bbox": candidate.get("bbox"),
                        "cam_label": candidate.get("cam_label"),
                        "view_label": candidate.get("view_label"),
                        "candidate_id": candidate.get("candidate_id"),
                        "timestamp": candidate.get("timestamp"),
                        "note": candidate.get("note"),
                    }
                )
            result = await model_manager.run_reid_search(
                query_image=query_image,
                query_image_path=query_image_path,
                candidates=candidates,
                query_bbox=arguments.get("query_bbox"),
                query_cam_label=arguments.get("query_cam_label"),
                query_view_label=arguments.get("query_view_label"),
                object_type=arguments.get("object_type", "object"),
                topk=arguments.get("topk", 5),
                score_threshold=arguments.get("score_threshold"),
            )
        
        elif name == "run_depth_estimation_model":
            image_b64 = _read_image_as_base64(arguments["image_path"])
            result = await model_manager.run_depth_estimation(
                image_b64,
                output_path=arguments.get("output_path")
            )
        
        elif name == "run_optical_flow_model":
            image1_b64 = _read_image_as_base64(arguments["image_path_1"])
            image2_b64 = _read_image_as_base64(arguments["image_path_2"])
            result = await model_manager.run_optical_flow(
                image1_b64,
                image2_b64,
                output_path=arguments.get("output_path")
            )
        
        else:
            result = {"success": False, "error": f"Unknown tool: {name}"}
        
        return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))]
    
    except FileNotFoundError as e:
        return [TextContent(type="text", text=json.dumps({"success": False, "error": str(e)}))]
    except Exception as e:
        logger.error(f"❌ Error: {e}", exc_info=True)
        return [TextContent(type="text", text=json.dumps({"success": False, "error": str(e)}))]

# ==================== FastAPI App ====================
app = FastAPI(title="Vision Expert Models MCP Server", version="1.0.0")
sse_transport = SseServerTransport("/messages/")
app.mount("/messages/", sse_transport.handle_post_message)
app.mount("/messages", sse_transport.handle_post_message)

@app.on_event("startup")
async def startup():
    logger.info("=" * 60)
    logger.info("🚀 Starting Vision Expert Models MCP Server")
    logger.info("=" * 60)

    model_loaders = [(model_manager.load_paddleocr, "PaddleOCR")]
    torch_model_loaders = [
        (model_manager.load_grounding_dino, "Grounding DINO"),
        (model_manager.load_reid, "ReID"),
        (model_manager.load_depth_anything, "Depth Anything"),
        (model_manager.load_raft, "RAFT"),
    ]
    if not VISION_MCP_ENABLE_TORCH_MODELS:
        logger.info("Torch-backed vision tools are disabled by VISION_MCP_ENABLE_TORCH_MODELS=0")
    elif torch is None:
        logger.warning("Skipping torch-backed vision tools because torch is not available: %s", TORCH_IMPORT_ERROR)
    else:
        model_loaders.extend(torch_model_loaders)

    for loader, name in model_loaders:
        try:
            loader()
        except Exception as e:
            logger.error(f"Failed to load {name}: {e}")
    
    logger.info("=" * 60)
    logger.info("✅ Server ready on http://0.0.0.0:8000")
    logger.info("=" * 60)

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "models_loaded": list(model_manager.models.keys()),
        "device": PADDLEOCR_DEVICE,
        "ocr_device": PADDLEOCR_DEVICE,
        "torch_device": model_manager.device,
        "ocr_detection_model": PADDLEOCR_TEXT_DETECTION_MODEL_NAME or "default",
        "ocr_new_ir": PADDLEOCR_ENABLE_NEW_IR,
        "ocr_debug": VISION_MCP_OCR_DEBUG,
    }

@app.get("/sse")
async def handle_sse(request: Request):
    async with sse_transport.connect_sse(request.scope, request.receive, request._send) as streams:
        await mcp_server.run(streams[0], streams[1], mcp_server.create_initialization_options())
    return Response()

if __name__ == "__main__":
    import uvicorn
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
