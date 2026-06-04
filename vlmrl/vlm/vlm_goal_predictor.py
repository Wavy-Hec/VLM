"""
VLM Goal Predictor for Go2 Robot
Processes environment frames and predicts navigation goals (heading, velocity)
Uses Qwen/Qwen3.5-9B
"""
import json
import re
from collections import deque

import numpy as np
import torch
from PIL import Image
from typing import Dict, List, Optional, Tuple, Any

SCENE_UNDERSTANDING_PROMPT = (
    "You are guiding a robot toward the {target}.\n\n"
    "Determine:\n"
    "1. Is the {target} visible in the image?\n"
    "2. If the {target} is visible, is there any other object between the robot and the {target} that blocks the direct path to it?\n\n"
    "Important:\n"
    "- Objects on the floor can block the path.\n"
    "- Do not ignore low obstacles on the floor.\n"
    "- A blocking object is any object the robot would likely collide with if it moved directly toward the {target}.\n\n"
    "Return exactly one JSON object.\n"
    "Do not output any explanation or extra text.\n"
    "Example valid outputs:\n"
    '{{"target_visible": true, "object_blocking": true}}\n'
    '{{"target_visible": true, "object_blocking": false}}\n'
    '{{"target_visible": false, "object_blocking": false}}\n'
)


STEERING_PROMPT_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "The direct path to the {target} is clear.\n\n"
    "Calculate a normalized heading change in [-1, 1] to steer toward the center of the {target}.\n\n"
    "Definition:\n"
    "- negative = turn left\n"
    "- positive = turn right\n"
    "- 0 = go straight\n"
    "- magnitude = how strong the turn should be\n\n"
    "Return only JSON:\n"
    '{{"heading_change": heading change value between -1 and 1}}'
)

# Alternative steering prompt: 5-way discrete commands.
# Enabled in TwoPassVLMPredictor via discrete_heading=True (path clear).
STEERING_PROMPT_DISCRETE_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "The direct path to the {target} is clear.\n\n"
    "Calculate a discrete heading change to steer toward the center of the {target}.\n\n"
    "Definition:\n"
    '- "left" = turn left\n'
    '- "slight_left" = turn slightly left\n'
    '- "straight" = go straight\n'
    '- "slight_right" = turn slightly right\n'
    '- "right" = turn right\n\n'
    "Return only JSON:\n"
    '{{"heading_change": "left" | "slight_left" | "straight" | "slight_right" | "right"}}'
)
# heading_raw magnitudes for discrete steering commands (full and slight turns)
STEERING_DISCRETE_MAGNITUDE = 0.5
STEERING_DISCRETE_SLIGHT_MAGNITUDE = 0.15

AVOIDANCE_PROMPT_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "The direct path to the {target} is blocked.\n\n"
    "Calculate a normalized heading change in [-1, 1] to steer toward the center of the {target}.\n\n"
    "Definition:\n"
    "- negative = turn left\n"
    "- positive = turn right\n"
    "- 0 = go straight\n"
    "- magnitude = how strong the turn should be\n\n"
    "Return only JSON:\n"
    '{{"heading_change": heading change value between -1 and 1}}'
)

# AVOIDANCE_PROMPT_TEMPLATE = (
#     "You are guiding a robot toward the {target}.\n\n"
#     "The direct path to the {target} is blocked.\n\n"
#     "Choose the safer direction to go around the blocking object and output a normalized "
#     "heading change in [-1, 1].\n\n"
#     "Rules:\n"
#     "- Choose the safer side to avoid the blocking object.\n"
#     "- Use the smallest heading change that is likely to safely go around the obstacle.\n"
#     "- Do not use a large turn unless a small turn would likely fail.\n"
#     "Definition:\n"
#     "- negative = turn left\n"
#     "- positive = turn right\n"
#     "- larger magnitude = stronger turn\n\n"
#     "Return only JSON:\n"
#     '{{ "heading_change": heading change value between -1 and 1}}'
# )

# Alternative avoidance prompt: discrete left/right/straight commands.
# Enabled in TwoPassVLMPredictor via discrete_heading=True (path blocked).
AVOIDANCE_PROMPT_DISCRETE_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "The direct path to the {target} is blocked.\n\n"
    "Calculate a discrete heading change to steer toward the center of the {target}.\n\n"
    "Definition:\n"
    '- "left" = turn left\n'
    '- "slight_left" = turn slightly left\n'
    '- "straight" = go straight\n'
    '- "slight_right" = turn slightly right\n'
    '- "right" = turn right\n\n'
    "Return only JSON:\n"
    '{{"heading_change": "left" | "slight_left" | "straight" | "slight_right" | "right"}}'
)
# heading_raw magnitudes for discrete avoidance commands (full and slight turns)
AVOIDANCE_DISCRETE_MAGNITUDE = 0.5
AVOIDANCE_DISCRETE_SLIGHT_MAGNITUDE = 0.15

STOP_PROMPT_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "The {target} is visible and the path is clear.\n\n"
    "Locate the {target} in the image and output its bounding box as "
    "[x1, y1, x2, y2] in a 0–1000 coordinate grid (top-left origin).\n\n"
    "Return only JSON:\n"
    '{{"bbox_2d": [x1, y1, x2, y2]}}'
)
STOP_BOTTOM_THRESHOLD = 0.80  # stop when bbox bottom >= this fraction of image height

# Alternative stop prompt: ask the model directly whether to stop.
# Enabled in TwoPassVLMPredictor via direct_stop=True.
STOP_PROMPT_DIRECT_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "The {target} is visible and the path is clear.\n\n"
    "Decide whether the robot should stop now.\n\n"
    "Definition:\n"
    "- true = the robot is within about 1 meter of the {target} and should stop\n"
    "- false = the robot is more than about 1 meter from the {target} and should keep moving\n\n"
    "Return only JSON:\n"
    '{{"stop": true or false}}'
)

SINGLE_PASS_PROMPT_TEMPLATE = (
    "You are guiding a robot toward the {target}.\n\n"
    "Determine:\n"
    "1. Is the {target} visible in the image?\n"
    "2. If the {target} is visible, is there any other object between the robot and the {target} that blocks the direct path to it?\n"
    "3. A normalized heading change in [-1, 1] to steer toward the center of the {target}\n"
    "4. The 2D bounding box of the {target} as [x1, y1, x2, y2] in a 0-1000 coordinate grid (top-left origin)\n\n"
     "Important:\n"
    "- Objects on the floor can block the path.\n"
    "- Do not ignore low obstacles on the floor.\n"
    "- A blocking object is any object the robot would likely collide with if it moved directly toward the {target}.\n\n"
    "Heading definition:\n"
    "- negative = turn left\n"
    "- positive = turn right\n"
    "- 0 = go straight\n"
    "- magnitude = how strong the turn should be\n\n"
    "Important:\n"
    "- If the target is not visible, set target_visible to false.\n"
    "- If the target is not visible, set object_blocking to false.\n"
    "- If the target is not visible, still return valid JSON and set bbox_2d to [0, 0, 0, 0].\n\n"
    "Return only JSON:\n"
    '{{"target_visible": true or false, "object_blocking": true or false, "heading_change": heading change value between -1 and 1, "bbox_2d": [x1, y1, x2, y2]}}'
)

# ---------------------------------------------------------------------------
# History-aware prompts: shown alongside N past frames + current frame (last).
# Used by HistoryVLMPredictor (two-pass) and SinglePassHistoryVLMPredictor.
# All decisions are about the CURRENT frame; history is provided only as
# temporal context (e.g., remember which side the target was last seen on).
# ---------------------------------------------------------------------------
SCENE_UNDERSTANDING_PROMPT_HISTORY = (
    "You are guiding a robot toward the {target}.\n\n"
    "You will see {n_history} past frame(s) followed by the current frame (the last image).\n"
    "Use the history to track the {target}'s recent position relative to the robot, "
    "but answer based on the CURRENT frame (the last image).\n\n"
    "Determine for the current frame:\n"
    "1. Is the {target} visible in the current frame?\n"
    "2. If the {target} is visible, is there any other object between the robot and the {target} that blocks the direct path to it?\n\n"
    "Important:\n"
    "- Objects on the floor can block the path.\n"
    "- Do not ignore low obstacles on the floor.\n"
    "- A blocking object is any object the robot would likely collide with if it moved directly toward the {target}.\n\n"
    "Return exactly one JSON object.\n"
    "Do not output any explanation or extra text.\n"
    "Example valid outputs:\n"
    '{{"target_visible": true, "object_blocking": true}}\n'
    '{{"target_visible": true, "object_blocking": false}}\n'
    '{{"target_visible": false, "object_blocking": false}}\n'
)

STOP_PROMPT_HISTORY = (
    "You are guiding a robot toward the {target}.\n\n"
    "You will see {n_history} past frame(s) followed by the current frame (the last image).\n"
    "The {target} is visible in the current frame and the path is clear.\n\n"
    "Use the history to gauge how the robot has been approaching the {target}, "
    "but locate the {target} in the CURRENT frame (the last image).\n"
    "Output its bounding box as [x1, y1, x2, y2] in a 0-1000 coordinate grid (top-left origin).\n\n"
    "Return only JSON:\n"
    '{{"bbox_2d": [x1, y1, x2, y2]}}'
)

STOP_PROMPT_DIRECT_HISTORY = (
    "You are guiding a robot toward the {target}.\n\n"
    "You will see {n_history} past frame(s) followed by the current frame (the last image).\n"
    "The {target} is visible in the current frame and the path is clear.\n\n"
    "Use the history to estimate how close the robot has been getting to the {target} "
    "and decide whether the robot should stop now.\n\n"
    "Definition:\n"
    "- true = the robot is within about 1 meter of the {target} and should stop\n"
    "- false = the robot is more than about 1 meter from the {target} and should keep moving\n\n"
    "Return only JSON:\n"
    '{{"stop": true or false}}'
)

SINGLE_PASS_PROMPT_HISTORY = (
    "You are guiding a robot toward the {target}.\n\n"
    "You will see {n_history} past frame(s) followed by the current frame (the last image).\n"
    "Use the history to track the {target}'s recent position and the robot's progress, "
    "but answer based on the CURRENT frame (the last image).\n\n"
    "Determine for the current frame:\n"
    "1. Is the {target} visible?\n"
    "2. If the {target} is visible, is there any other object between the robot and the {target} that blocks the direct path to it?\n"
    "3. A normalized heading change in [-1, 1] to steer toward the center of the {target}\n"
    "4. The 2D bounding box of the {target} as [x1, y1, x2, y2] in a 0-1000 coordinate grid (top-left origin)\n\n"
    "Important:\n"
    "- Objects on the floor can block the path.\n"
    "- Do not ignore low obstacles on the floor.\n"
    "- A blocking object is any object the robot would likely collide with if it moved directly toward the {target}.\n\n"
    "Heading definition:\n"
    "- negative = turn left\n"
    "- positive = turn right\n"
    "- 0 = go straight\n"
    "- magnitude = how strong the turn should be\n\n"
    "Important:\n"
    "- If the target is not visible in the current frame, set target_visible to false.\n"
    "- If the target is not visible, set object_blocking to false.\n"
    "- If the target is not visible, still return valid JSON and set bbox_2d to [0, 0, 0, 0].\n\n"
    "Return only JSON:\n"
    '{{"target_visible": true or false, "object_blocking": true or false, "heading_change": heading change value between -1 and 1, "bbox_2d": [x1, y1, x2, y2]}}'
)

class VLMGoalPredictor:
    """
    Base class for VLM-based goal prediction.
    Processes visual observations and outputs navigation goals.
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cuda"):
        """
        Initialize the VLM goal predictor.
        
        Args:
            model_path: Path to pretrained VLM model
            device: Device to run inference on ('cuda' or 'cpu')
        """
        self.model_path = model_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = None
        self.processor = None
        
        if model_path is not None:
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """
        Load the VLM model.
        
        Args:
            model_path: Path to the model checkpoint
        """
        # TODO: Implement model loading logic
        # This will depend on which VLM you're using (OpenVLA, etc.)
        print(f"Loading VLM model from {model_path}...")
        print("TODO: Implement model loading")
        self.model = None
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for VLM input.
        
        Args:
            frame: Raw frame from environment (H, W, C)
            
        Returns:
            Preprocessed frame ready for model input
        """
        # Convert to PIL Image for easier processing
        if isinstance(frame, np.ndarray):
            image = Image.fromarray(frame)
        else:
            image = frame
        
        # TODO: Add model-specific preprocessing
        # - Resize to model input size
        # - Normalize
        # - Convert to tensor
        
        return np.array(image)
    
    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None) -> Dict[str, float]:
        """
        Predict navigation goal from visual observation.
        
        Args:
            frame: Environment frame (H, W, C)
            prompt: Optional text prompt to guide prediction
            
        Returns:
            Dictionary with goal parameters:
                - 'vel_x': Forward/backward velocity (-1 to 1)
                - 'vel_y': Left/right velocity (-1 to 1)  
                - 'heading': Heading change in radians (-π to π)
        """
        # Preprocess frame
        processed_frame = self.preprocess_frame(frame)

        
        # TODO: Implement VLM inference
        # This should:
        # 1. Pass frame (and optional prompt) to VLM
        # 2. Parse VLM output to extract navigation goals
        # 3. Convert to goal format
        
        # Placeholder: Return default forward motion
        goal = {
            'vel_x': 1.0,  # Move forward
            'vel_y': 0.0,  # No lateral movement
            'heading': 0.0  # No heading change
        }
        
        return goal
    
    def predict_heading_from_frame(self, frame: np.ndarray, prompt: Optional[str] = None) -> float:
        """
        Predict only heading from visual observation.
        Simplified version that just returns heading change.
        
        Args:
            frame: Environment frame (H, W, C)
            prompt: Optional text prompt
            
        Returns:
            Heading change in radians (-π to π)
        """
        goal = self.predict_goal(frame, prompt)
        return goal['heading']


class DummyVLMPredictor(VLMGoalPredictor):
    """
    Dummy predictor for testing without actual VLM.
    Returns predefined goals or simple heuristics.
    """
    
    def __init__(self, default_heading: float = 0.0):
        """
        Initialize dummy predictor.
        
        Args:
            default_heading: Default heading to return
        """
        super().__init__(model_path=None, device="cpu")
        self.default_heading = default_heading
        self.call_count = 0
    
    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None, current_heading: Optional[float] = None, step: int = 0) -> Dict[str, float]:
        """
        Predict goal (dummy implementation).
        """
        self.call_count += 1
        
        # Simple heuristic: oscillate heading every 100 frames
        # This creates a simple navigation pattern for testing
        if self.call_count % 200 < 100:
            heading = 0.1  # Turn slightly right
        else:
            heading = -0.1  # Turn slightly left
        
        goal = {
            'vel_x': 1.0,
            'vel_y': 0.0,
            'heading': heading,
            'stop': False,
        }

        return goal


class HuggingFaceVLMPredictor(VLMGoalPredictor):
    """
    Qwen3-VL-8B-Instruct goal predictor.
    Hard-coded to use Qwen/Qwen3-VL-8B-Instruct.

    Optionally loads a LoRA adapter via ``lora_adapter_path``.
    When a LoRA adapter is loaded, the predictor uses the multi-object
    detection prompt (DETECTION_PROMPT) and exposes all detected objects
    via ``self.last_detections`` after each ``predict_goal()`` call.

"""

    def __init__(self, model_path: str = None, device: str = "cuda",
                 model_type: str = "auto", trust_remote_code: bool = True,
                 lora_adapter_path: Optional[str] = None):
        """
        Initialize Qwen3-VL-8B-Instruct predictor.

        Args:
            model_path: Ignored (always uses Qwen/Qwen3-VL-8B-Instruct)
            device: Device to run inference on ('cuda' or 'cpu')
            model_type: Ignored (kept for compatibility)
            trust_remote_code: Whether to trust remote code
            lora_adapter_path: Optional path to a LoRA adapter directory.
                If provided, the adapter is merged into the base model at
                load time via PeftModel.from_pretrained() + merge_and_unload().
        """
        self.model_type = model_type
        self.trust_remote_code = trust_remote_code
        self.lora_adapter_path = lora_adapter_path
        self.last_detections: List[dict] = []
        self.previous_goal_heading = None  # Track previous heading for u=0 case
        self.target_object = "red disk marker"
        self.vlm_time_total = 0.0   # cumulative VLM inference wall time (seconds)
        self.vlm_call_count = 0     # number of predict_goal calls
        super().__init__(model_path or "Qwen/Qwen3-VL-8B-Instruct", device)

    def load_model(self, model_path: str):
        """
        Load Qwen3-VL-8B-Instruct model and processor.

        Args:
            model_path: Ignored, using hard-coded Qwen/Qwen3-VL-8B-Instruct
        """
        # Hard-coded model path
        model_path = "Qwen/Qwen3-VL-8B-Instruct"
        self.model_path = model_path

        print(f"Loading Qwen3-VL-8B-Instruct model: {model_path}")

        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText

            # Load processor
            print("Loading processor...")
            self.processor = AutoProcessor.from_pretrained(
                model_path,
                trust_remote_code=self.trust_remote_code

            )

            # Load model
            print(f"Loading model onto {self.device}...")
            is_cuda = self.device == "cuda" or self.device.startswith("cuda:")
            self.model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                trust_remote_code=self.trust_remote_code,
                torch_dtype=torch.bfloat16 if is_cuda else torch.float32,
                device_map={"": self.device} if is_cuda else "cpu"
            )

            self.model.eval()
            print(f"Model loaded successfully!")

            # Optionally merge LoRA adapter
            if self.lora_adapter_path is not None:
                try:
                    from peft import PeftModel
                    print(f"Loading LoRA adapter from: {self.lora_adapter_path}")
                    self.model = PeftModel.from_pretrained(self.model, self.lora_adapter_path)
                    self.model = self.model.merge_and_unload()
                    self.model.eval()
                    print("LoRA adapter merged successfully.")
                except ImportError:
                    raise ImportError(
                        "peft is required for LoRA inference. Install with: pip install peft"
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to load LoRA adapter from {self.lora_adapter_path}: {e}"
                    )

        except ImportError as e:
            print(f"ERROR: Required library not found. Install with: pip install transformers qwen-vl-utils")
            print(f"Error details: {e}")
            raise
        except Exception as e:
            print(f"ERROR loading model: {e}")
            raise
    
    def preprocess_frame(self, frame: np.ndarray) -> Image.Image:
        """
        Preprocess frame for HF model input.
        
        Args:
            frame: Raw frame from environment (H, W, C)
            
        Returns:
            PIL Image ready for processor
        """
        if isinstance(frame, np.ndarray):
            print(f"Input frame shape: {frame.shape}, dtype: {frame.dtype}")
            image = Image.fromarray(frame)
        else:
            image = frame
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        print(f"Preprocessed image size: {image.size}, mode: {image.mode}")
        return image
    
    def query_model(self, image: Image.Image, prompt: str) -> str:
        """
        Query Qwen3-VL with an image and text prompt.
        
        Args:
            image: PIL Image
            prompt: Text prompt
            
        Returns:
            Model's text response
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        from qwen_vl_utils import process_vision_info
        
        # Prepare messages in Qwen3-VL format
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        
        # Prepare inputs
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, 
            enable_thinking=False
        )
        image_inputs, video_inputs = process_vision_info(messages)
        
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        
        # Move to device
        if self.device == "cuda" or self.device.startswith("cuda:"):
            inputs = inputs.to(self.device)
        
        # Generate response
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=32768,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                repetition_penalty=1.0,
            )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        think_match = re.search(r'(.*?)</think>\n?', response, flags=re.DOTALL)
        if think_match:
            print(f"[VLM Thinking]: {think_match.group(1).strip()}")
            response = response[think_match.end():].strip()

        return response

    def query_model_multi_image(self, images: List[Image.Image], prompt: str) -> str:
        """Query Qwen3-VL with multiple images followed by a text prompt.

        Images are passed in order; downstream history-aware prompts assume the
        last image is the current frame and any preceding images are history.
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        from qwen_vl_utils import process_vision_info

        content = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        if self.device == "cuda" or self.device.startswith("cuda:"):
            inputs = inputs.to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                min_p=0.0,
                repetition_penalty=1.0,
            )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        response = self.processor.batch_decode(
            generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        think_match = re.search(r'(.*?)</think>\n?', response, flags=re.DOTALL)
        if think_match:
            print(f"[VLM Thinking]: {think_match.group(1).strip()}")
            response = response[think_match.end():].strip()

        return response

    def _parse_scene_response(self, response: str) -> Optional[dict]:
        """Parse target visibility and blocking state from a response."""
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict):
                return {
                    "target_visible": bool(result.get("target_visible", False)),
                    "object_blocking": bool(result.get("object_blocking", False)),
                }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        vis_match = re.search(r'"target_visible"\s*:\s*(true|false)', response, re.IGNORECASE)
        blk_match = re.search(r'"object_blocking"\s*:\s*(true|false)', response, re.IGNORECASE)
        if vis_match and blk_match:
            return {
                "target_visible": (vis_match.group(1).lower() == "true"),
                "object_blocking": (blk_match.group(1).lower() == "true"),
            }

        return None

    def _parse_heading_response(self, response: str) -> Optional[float]:
        """Parse a continuous heading_change from a response."""
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict) and "heading_change" in result:
                return float(np.clip(float(result["heading_change"]), -1.0, 1.0))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        heading_match = re.search(r'"heading_change"\s*:\s*(-?[0-9]*\.?[0-9]+)', response)
        if heading_match:
            return float(np.clip(float(heading_match.group(1)), -1.0, 1.0))

        return None

    def _parse_stop_response(self, response: str) -> Optional[Tuple[int, int, int, int]]:
        """Parse a bbox_2d tuple from a response."""
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict):
                bbox = result.get("bbox_2d")
                if isinstance(bbox, list) and len(bbox) == 4:
                    return tuple(int(v) for v in bbox)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        bbox_match = re.search(
            r'"bbox_2d"\s*:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]',
            response,
            re.DOTALL,
        )
        if bbox_match:
            return tuple(int(bbox_match.group(i)) for i in range(1, 5))

        return None
    
    def _parse_single_pass_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse a single-pass response into scene, heading, and bbox fields."""
        scene = self._parse_scene_response(response)
        heading = self._parse_heading_response(response)
        bbox = self._parse_stop_response(response)

        if scene is None or heading is None or bbox is None:
            print(f"WARNING: _parse_single_pass_response failed to parse: {response[:200]}")
            return None

        return {
            "target_visible": scene["target_visible"],
            "object_blocking": scene["object_blocking"],
            "heading_change": heading,
            "bbox_2d": bbox,
        }

    def parse_response_to_goal(self, response: str, current_heading: float = 0.0) -> Dict[str, float]:
        """
        Parse VLM response into navigation goals.

        Expects JSON format: {"target_visible": bool, "object_blocking": bool, "heading_change": float, "bbox_2d": [x1, y1, x2, y2]}.
        Coordinates are in [0, 1000] (normalized to model image grid).

        Args:
            response: Text response from VLM
            current_heading: Current robot heading in radians

        Returns:
            Goal dictionary with vel_x, vel_y, heading (absolute), relative_heading, stop
        """
        import re

        goal = {
            'vel_x': 1.0,
            'vel_y': 0.0,
            'heading': current_heading,
            'relative_heading': 0.0,
            'stop': False,
        }

        parsed = self._parse_single_pass_response(response)
        if parsed is None:
            print("Target not detected in single-pass output — stopping")

            goal['vel_x'] = 0.0
            goal['vel_y'] = 0.0
            goal['stop'] = True
            return goal

        if not parsed["target_visible"]:
            print("Target not visible in single-pass output — stopping")
            goal['vel_x'] = 0.0
            goal['vel_y'] = 0.0
            goal['stop'] = True
            return goal

        heading_raw = parsed["heading_change"]
        object_blocking = parsed["object_blocking"]
        x1, y1, x2, y2 = parsed["bbox_2d"]
        print(f"Detected bbox: ({x1},{y1}),({x2},{y2})")

        # Compute bbox area fraction to decide stop
        bottom_fraction = y2 / 1000.0
        print(f"Bbox bottom fraction: {bottom_fraction:.4f} (threshold={STOP_BOTTOM_THRESHOLD})")

        if bottom_fraction >= STOP_BOTTOM_THRESHOLD:
            print("Target is near (large bbox) — signaling STOP")
            goal['vel_x'] = 0.0
            goal['vel_y'] = 0.0
            goal['relative_heading'] = 0.0
            goal['heading'] = current_heading
            goal['stop'] = True
            return goal

        # Target is visible but far: steer using the model-provided heading change.
        if abs(heading_raw) < 0.1:
            heading_raw = 0.0

        relative_heading_radians = -heading_raw * 45.0 * np.pi / 180.0
        absolute_heading = current_heading + relative_heading_radians
        vel_x = 1.0
        if object_blocking:
            vel_x = 1.0 - 0.65 * abs(heading_raw)
            print(f"[Blocking] Scaling vel_x: 1.0 - 0.65 * {abs(heading_raw):.3f} = {vel_x:.3f}")

        goal['relative_heading'] = relative_heading_radians
        goal['vel_x'] = vel_x
        goal['stop'] = False

        if heading_raw == 0.0 and self.previous_goal_heading is not None:
            goal['heading'] = self.previous_goal_heading
        else:
            goal['heading'] = absolute_heading

        return goal

    def parse_detections_response(self, response: str) -> List[dict]:
        """
        Parse a JSON array of detections from the finetuned model's response.

        Expects format: [{"bbox": [x1, y1, x2, y2], "label": "..."}, ...]

        Returns:
            List of validated detection dicts. Returns [] on any parse failure.
        """
        detections = None

        # Try direct parse first
        try:
            detections = json.loads(response.strip())
        except json.JSONDecodeError:
            # Try to extract a JSON array substring via regex
            match = re.search(r"\[.*\]", response, re.DOTALL)
            if match:
                try:
                    detections = json.loads(match.group())
                except json.JSONDecodeError:
                    pass

        if detections is None or not isinstance(detections, list):
            print(
                f"WARNING: Failed to parse detection response: {response[:200]}"
            )
            return []

        # Validate each item
        validated = []
        for item in detections:
            if not isinstance(item, dict):
                print(f"WARNING: Detection item is not a dict: {item}")
                continue
            bbox = item.get("bbox")
            label = item.get("label")
            if not isinstance(bbox, list) or len(bbox) != 4:
                print(f"WARNING: Malformed bbox in detection: {item}")
                continue
            if not isinstance(label, str):
                print(f"WARNING: Missing or non-string label in detection: {item}")
                continue
            validated.append({"bbox": [int(v) for v in bbox], "label": label})

        return validated

    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None, current_heading: float = 0.0) -> Dict[str, float]:
        """
        Predict navigation goal from visual observation using Qwen3-VL.

        When ``lora_adapter_path`` is set, uses the multi-object DETECTION_PROMPT,
        parses ALL detected objects, stores them in ``self.last_detections``, and
        steers toward the first detected object using the standard u-based formula.

        When no LoRA adapter is loaded, uses the existing red-disk detection logic
        (unchanged from the original implementation).

        Args:
            frame: Environment frame (H, W, C)
            prompt: Text prompt to guide prediction
            current_heading: Current robot heading in radians (yaw angle)

        Returns:
            Dictionary with goal parameters (including absolute and relative heading)
        """
        import time

        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        t0 = time.time()
        try:
            # Preprocess frame
            image = self.preprocess_frame(frame)

            # LoRA path: multi-object detection
            if self.lora_adapter_path is not None:
                if prompt is None:
                    from vlmrl.vlm.finetune.dataset import DETECTION_PROMPT
                    prompt = DETECTION_PROMPT

                response = self.query_model(image, prompt)
                print("*" * 50)
                print(f"VLM Response (LoRA): {response}")

                # Parse all detections; store on self for downstream consumers
                self.last_detections = self.parse_detections_response(response)
                print(f"Detections parsed: {len(self.last_detections)} object(s)")

                if not self.last_detections:
                    print("No objects detected — stopping")
                    goal = {
                        "vel_x": 0.0,
                        "vel_y": 0.0,
                        "heading": current_heading,
                        "relative_heading": 0.0,
                        "stop": True,
                    }
                else:
                    # Steer toward the first detected object's bbox center
                    first_bbox = self.last_detections[0]["bbox"]  # [x1, y1, x2, y2]
                    x1, y1, x2, y2 = first_bbox
                    cx = (x1 + x2) / 2.0
                    u = np.clip((cx - 500.0) / 500.0, -1.0, 1.0)
                    relative_heading_radians = -u * 45.0 * np.pi / 180.0
                    absolute_heading = current_heading + relative_heading_radians
                    goal = {
                        "vel_x": 1.0,
                        "vel_y": 0.0,
                        "heading": absolute_heading,
                        "relative_heading": relative_heading_radians,
                        "stop": False,
                    }
                    print(f"Steering toward '{self.last_detections[0]['label']}' bbox={first_bbox} u={u:.3f}")

                print(f"Parsed Goal: {goal}")
                print("*" * 50)

                if "heading" in goal:
                    self.previous_goal_heading = goal["heading"]

                return goal

            # Original path: sampled single-pass prediction (no LoRA)
            if prompt is None:
                prompt = SINGLE_PASS_PROMPT_TEMPLATE.format(target=self.target_object)

            sample_count = 3
            parsed_samples = []
            responses = []
            for i in range(sample_count):
                response = self.query_model(image, prompt)
                parsed = self._parse_single_pass_response(response)
                responses.append(response)
                print(f"[Single Pass Sample {i+1}] Response: {response}")
                print(f"[Single Pass Sample {i+1}] Parsed: {parsed}")
                if parsed is not None:
                    parsed_samples.append(parsed)

            print("*" * 50)
            print(f"Prompt: {prompt}")
            print(f"Parsed samples: {len(parsed_samples)}/{sample_count}")

            if not parsed_samples:
                goal = {
                    'vel_x': 0.0,
                    'vel_y': 0.0,
                    'heading': current_heading,
                    'relative_heading': 0.0,
                    'stop': True,
                }
                print("All single-pass samples failed to parse — stopping")
            else:
                visible_votes = [sample["target_visible"] for sample in parsed_samples]
                blocking_votes = [sample["object_blocking"] for sample in parsed_samples]
                target_visible = sum(visible_votes) > len(visible_votes) / 2
                object_blocking = sum(blocking_votes) > len(blocking_votes) / 2
                print(f"Single-pass visible votes: {visible_votes}")
                print(f"Single-pass blocking votes: {blocking_votes}")
                if not target_visible:
                    goal = {
                        'vel_x': 0.0,
                        'vel_y': 0.0,
                        'heading': current_heading,
                        'relative_heading': 0.0,
                        'stop': True,
                    }
                    print("Single-pass majority vote: target not visible — stopping")
                    print(f"Parsed Goal: {goal}")
                    print("*" * 50)
                    if "heading" in goal:
                        self.previous_goal_heading = goal["heading"]
                    return goal

                aggregated_heading = float(np.median([sample["heading_change"] for sample in parsed_samples]))
                stop_votes = [
                    (sample["bbox_2d"][3] / 1000.0) >= STOP_BOTTOM_THRESHOLD
                    for sample in parsed_samples
                ]
                should_stop = sum(stop_votes) > len(stop_votes) / 2
                aggregated = {
                    "target_visible": target_visible,
                    "object_blocking": object_blocking,
                    "heading_change": aggregated_heading,
                    "bbox_2d": parsed_samples[0]["bbox_2d"],
                }
                print(f"Aggregated single-pass output: {aggregated}")
                print(f"Single-pass stop votes: {stop_votes}")
                goal = self.parse_response_to_goal(json.dumps(aggregated), current_heading=current_heading)
                if should_stop:
                    goal = {
                        'vel_x': 0.0,
                        'vel_y': 0.0,
                        'heading': current_heading,
                        'relative_heading': 0.0,
                        'stop': True,
                    }

            print(f"Parsed Goal: {goal}")
            print("*" * 50)

            # Store current goal heading for next prediction
            if "heading" in goal:
                self.previous_goal_heading = goal["heading"]

            return goal
        finally:
            self.vlm_time_total += time.time() - t0
            self.vlm_call_count += 1


class TwoPassVLMPredictor(HuggingFaceVLMPredictor):
    """
    Two-pass VLM predictor for goal-directed navigation.

    Pass 1: Localize the target object via bounding box detection.
    Pass 2: Predict a heading with obstruction awareness.

    Inherits model loading, frame preprocessing, and query_model from
    HuggingFaceVLMPredictor. Does not support LoRA adapters.
    """

    # Assumed deceleration (m/s^2) used to estimate stopping distance
    _DECEL_MPS2 = 0.25

    def __init__(self, target_object: str = "red disk marker",
                 model_path: str = None, device: str = "cuda",
                 model_type: str = "auto", trust_remote_code: bool = True,
                 discrete_heading: bool = False, direct_stop: bool = False):
        """
        Args:
            discrete_heading: If True, use discrete "left"/"right"/"straight" prompts
                for both steering (path clear) and avoidance (path blocked) instead of
                continuous heading_change values.
            direct_stop: If True, use STOP_PROMPT_DIRECT_TEMPLATE which asks the model
                directly for a stop: true/false decision instead of requesting a bbox
                and applying a heuristic threshold.
        """
        # Explicitly pass lora_adapter_path=None to disable LoRA in parent
        super().__init__(
            model_path=model_path,
            device=device,
            model_type=model_type,
            trust_remote_code=trust_remote_code,
            lora_adapter_path=None,
        )
        self.target_object = target_object
        self.discrete_heading = discrete_heading
        self.direct_stop = direct_stop
        self.vlm_time_total = 0.0   # cumulative VLM inference wall time (seconds)
        self.vlm_call_count = 0     # number of predict_goal calls

    def _parse_scene_response(self, response: str) -> Optional[dict]:
        """Parse a Pass 1 scene understanding response.

        Returns a dict with keys:
            target_visible (bool),
            object_blocking (bool)
        or None on failure.
        """
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict):
                return {
                    "target_visible": bool(result.get("target_visible", False)),
                    "object_blocking": bool(result.get("object_blocking", False)),
                }
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Regex fallback
        vis_match = re.search(r'"target_visible"\s*:\s*(true|false)', response, re.IGNORECASE)
        blk_match = re.search(r'"object_blocking"\s*:\s*(true|false)', response, re.IGNORECASE)
        if vis_match and blk_match:
            return {
                "target_visible": (vis_match.group(1).lower() == "true"),
                "object_blocking": (blk_match.group(1).lower() == "true")
            }

        print(f"WARNING: _parse_scene_response failed to parse: {response[:200]}")
        return None

    def _parse_heading_response(self, response: str) -> Optional[float]:
        """Parse a Pass 2 response into (heading_change_float, avoid_direction_str) or (None, "left")."""
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict) and "heading_change" in result:
                heading = float(np.clip(float(result["heading_change"]), -1.0, 1.0))
                return heading
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Regex fallback
        h_match = re.search(r'"heading_change"\s*:\s*(-?[0-9]*\.?[0-9]+)', response)
        if h_match:
            heading = float(np.clip(float(h_match.group(1)), -1.0, 1.0))
            return heading

        print(f"WARNING: _parse_heading_response failed to parse: {response[:200]}")
        return  None

    def _parse_stop_response(self, response: str) -> Optional[Tuple[int, int, int, int]]:
        """Parse a Pass 3 stop response into a bbox tuple (x1, y1, x2, y2) or None.

        Returns the bounding box if successfully parsed, None on failure.
        """
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict):
                bbox = result.get("bbox_2d")
                if isinstance(bbox, list) and len(bbox) == 4:
                    return tuple(int(v) for v in bbox)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Regex fallback
        match = re.search(r'"bbox_2d"\s*:\s*\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]', response)
        if match:
            return tuple(int(match.group(i)) for i in range(1, 5))

        print(f"WARNING: _parse_stop_response failed to parse bbox: {response[:200]}")
        return None

    def _parse_5way_discrete_response(self, response: str,
                                       full_magnitude: float,
                                       slight_magnitude: float) -> Optional[float]:
        """Parse a 5-way discrete heading response into a heading_raw float.

        Expects JSON: {"heading_change": "left" | "slight_left" | "straight" | "slight_right" | "right"}

        Maps:
            "left"         -> -full_magnitude
            "slight_left"  -> -slight_magnitude
            "straight"     ->  0.0
            "slight_right" ->  slight_magnitude
            "right"        ->  full_magnitude

        Returns the heading_raw float, or None on parse failure.
        """
        _VALID = ("left", "slight_left", "straight", "slight_right", "right")
        value = None
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict):
                value = str(result.get("heading_change", "")).strip().lower()
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        if value not in _VALID:
            # Match longer tokens first to avoid "left" matching inside "slight_left"
            match = re.search(
                r'"heading_change"\s*:\s*"(slight_left|slight_right|left|right|straight)"',
                response, re.IGNORECASE,
            )
            if match:
                value = match.group(1).lower()

        if value not in _VALID:
            print(f"WARNING: _parse_5way_discrete_response failed to parse: {response[:200]}")
            return None

        mapping = {
            "left":          -full_magnitude,
            "slight_left":   -slight_magnitude,
            "straight":       0.0,
            "slight_right":   slight_magnitude,
            "right":          full_magnitude,
        }
        return mapping[value]

    def _parse_stop_direct_response(self, response: str) -> Optional[bool]:
        """Parse a direct stop response into a boolean.

        Expects JSON: {"stop": true | false}

        Returns True/False, or None on parse failure.
        """
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict) and "stop" in result:
                return bool(result["stop"])
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        # Regex fallback
        match = re.search(r'"stop"\s*:\s*(true|false)', response, re.IGNORECASE)
        if match:
            return match.group(1).lower() == "true"

        print(f"WARNING: _parse_stop_direct_response failed to parse: {response[:200]}")
        return None

    # --- Per-pass query hooks ---------------------------------------------
    # These wrap query_model for each pass. Subclasses (e.g. HistoryVLMPredictor)
    # override the hooks for individual passes to inject image history without
    # duplicating the predict_goal control flow.
    def _query_pass1(self, image: Image.Image, prompt: str) -> str:
        return self.query_model(image, prompt)

    def _query_pass2(self, image: Image.Image, prompt: str) -> str:
        return self.query_model(image, prompt)

    def _query_pass3(self, image: Image.Image, prompt: str) -> str:
        return self.query_model(image, prompt)

    def _format_pass1_prompt(self) -> str:
        return SCENE_UNDERSTANDING_PROMPT.format(target=self.target_object)

    def _format_pass3_bbox_prompt(self) -> str:
        return STOP_PROMPT_TEMPLATE.format(target=self.target_object)

    def _format_pass3_direct_prompt(self) -> str:
        return STOP_PROMPT_DIRECT_TEMPLATE.format(target=self.target_object)

    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None,
                     current_heading: float = 0.0) -> Dict[str, Any]:
        """
        Run the three-pass VLM pipeline and return a goal dict with keys:
        vel_x, vel_y, heading, relative_heading, stop, obstructed.

        Pass 1: Scene understanding (target visible? path blocked?)
        Pass 2: Heading prediction (steer or avoid)
        Pass 3: Stop check via bbox area fraction — only runs when path is NOT blocked.

        Args:
            frame: Egocentric camera frame (H, W, C).
            prompt: Unused (kept for interface compatibility).
            current_heading: Current robot yaw in radians.
        """
        import time

        _N_SAMPLES = 3
        image = self.preprocess_frame(frame)

        # ---- Pass 1: Scene Understanding (3 samples, majority vote) ----
        t0 = time.time()
        pass1_prompt = self._format_pass1_prompt()
        pass1_scenes = []
        for i in range(_N_SAMPLES):
            resp = self._query_pass1(image, pass1_prompt)
            parsed = self._parse_scene_response(resp)
            print(f"[Pass 1 Sample {i+1}] Response: {resp}")
            print(f"[Pass 1 Sample {i+1}] Parsed: {parsed}")
            if parsed is not None:
                pass1_scenes.append(parsed)
        t1 = time.time()
        self.vlm_time_total += t1 - t0
        self.vlm_call_count += 1
        print("*" * 50)
        print(f"[Pass 1] Wall time: {t1 - t0:.2f}s  ({len(pass1_scenes)}/{_N_SAMPLES} parsed)")

        if not pass1_scenes:
            print("[Pass 1] All samples failed to parse — stopping")
            goal = {
                "vel_x": 0.0, "vel_y": 0.0,
                "heading": current_heading, "relative_heading": 0.0,
                "stop": True, "obstructed": False,
            }
            print(f"[Final Goal]: {goal}")
            print("*" * 50)
            self.previous_goal_heading = current_heading
            return goal

        # Majority vote on boolean fields
        target_visible = sum(s["target_visible"] for s in pass1_scenes) > len(pass1_scenes) / 2
        object_blocking = sum(s["object_blocking"] for s in pass1_scenes) > len(pass1_scenes) / 2
        scene = {"target_visible": target_visible, "object_blocking": object_blocking}
        print(f"[Pass 1 Aggregated]: {scene}")

        if not scene["target_visible"]:
            print("[Pass 1] Target not visible (majority) — stopping")
            goal = {
                "vel_x": 0.0, "vel_y": 0.0,
                "heading": current_heading, "relative_heading": 0.0,
                "stop": True, "obstructed": False,
            }
            print(f"[Final Goal]: {goal}")
            print("*" * 50)
            self.previous_goal_heading = current_heading
            return goal

        # ---- Pass 2: Heading Prediction (3 samples, median) ----
        if not scene["object_blocking"]:
            pass2_prompt = (
                STEERING_PROMPT_DISCRETE_TEMPLATE if self.discrete_heading
                else STEERING_PROMPT_TEMPLATE
            ).format(target=self.target_object)
        else:
            pass2_prompt = (
                AVOIDANCE_PROMPT_DISCRETE_TEMPLATE if self.discrete_heading
                else AVOIDANCE_PROMPT_TEMPLATE
            ).format(target=self.target_object)
        t2 = time.time()
        pass2_headings = []
        for i in range(_N_SAMPLES):
            resp = self._query_pass2(image, pass2_prompt)
            if self.discrete_heading and scene["object_blocking"]:
                parsed = self._parse_5way_discrete_response(
                    resp, AVOIDANCE_DISCRETE_MAGNITUDE, AVOIDANCE_DISCRETE_SLIGHT_MAGNITUDE)
            elif self.discrete_heading:
                parsed = self._parse_5way_discrete_response(
                    resp, STEERING_DISCRETE_MAGNITUDE, STEERING_DISCRETE_SLIGHT_MAGNITUDE)
            else:
                parsed = self._parse_heading_response(resp)
            print(f"[Pass 2 Sample {i+1}] Response: {resp}")
            print(f"[Pass 2 Sample {i+1}] Parsed: {parsed}")
            if parsed is not None:
                pass2_headings.append(parsed)
        t3 = time.time()
        self.vlm_time_total += t3 - t2
        print(f"[Pass 2] Wall time: {t3 - t2:.2f}s  ({len(pass2_headings)}/{_N_SAMPLES} parsed)")

        if not pass2_headings:
            print("[Pass 2] All samples failed to parse — defaulting heading_raw=0.0")
            heading_raw = 0.0
        else:
            heading_raw = float(np.median(pass2_headings))
        print(f"[Pass 2 Aggregated heading_raw]: {heading_raw}")

        # Dead-zone
        if abs(heading_raw) < 0.1:
            heading_raw = 0.0

        relative_heading_radians = -heading_raw * 45.0 * np.pi / 180.0
        absolute_heading = current_heading + relative_heading_radians

        if heading_raw == 0.0 and self.previous_goal_heading is not None:
            absolute_heading = self.previous_goal_heading

        if scene["object_blocking"]:
            vel_x = 1.0 - 0.65 * abs(heading_raw)
            print(f"[Blocking] Scaling vel_x: 1.0 - 0.65 * {abs(heading_raw):.3f} = {vel_x:.3f}")
        else:
            vel_x = 1.0

        # ---- Pass 3: Stop Check — unblocked path only ----
        # Mode A (default): ask for bbox, apply bottom-fraction threshold.
        # Mode B (direct_stop=True): ask directly for stop: true/false.
        should_stop = False
        if not scene["object_blocking"]:
            t4 = time.time()
            pass3_stops = []
            if self.direct_stop:
                pass3_prompt = self._format_pass3_direct_prompt()
                for i in range(_N_SAMPLES):
                    resp = self._query_pass3(image, pass3_prompt)
                    print(f"[Pass 3 Sample {i+1}] Response: {resp}")
                    stop_flag = self._parse_stop_direct_response(resp)
                    print(f"[Pass 3 Sample {i+1}] Stop: {stop_flag}")
                    if stop_flag is not None:
                        pass3_stops.append(stop_flag)
                    else:
                        print(f"[Pass 3 Sample {i+1}] Parse failed — treating as not stop")
                        pass3_stops.append(False)
            else:
                pass3_prompt = self._format_pass3_bbox_prompt()
                for i in range(_N_SAMPLES):
                    resp = self._query_pass3(image, pass3_prompt)
                    print(f"[Pass 3 Sample {i+1}] Response: {resp}")
                    stop_bbox = self._parse_stop_response(resp)
                    print(f"[Pass 3 Sample {i+1}] Bbox: {stop_bbox}")
                    if stop_bbox is not None:
                        _x1, _y1, _x2, y2 = stop_bbox
                        bottom_fraction = y2 / 1000.0
                        print(f"[Pass 3 Sample {i+1}] Bbox bottom fraction: {bottom_fraction:.4f} (threshold={STOP_BOTTOM_THRESHOLD})")
                        pass3_stops.append(bottom_fraction >= STOP_BOTTOM_THRESHOLD)
                    else:
                        print(f"[Pass 3 Sample {i+1}] No bbox parsed — treating as not stop")
                        pass3_stops.append(False)
            t5 = time.time()
            self.vlm_time_total += t5 - t4
            print(f"[Pass 3] Wall time: {t5 - t4:.2f}s  ({len(pass3_stops)}/{_N_SAMPLES} parsed)")
            print(f"[Pass 3 Stop votes]: {pass3_stops}")
            should_stop = sum(pass3_stops) > len(pass3_stops) / 2
        else:
            print("[Pass 3] Skipped (path blocked — avoidance active)")

        print(f"[Pass 3 Stop]: {should_stop}")

        if should_stop:
            print("[Pass 3] Target near — zeroing velocity, holding heading")
            goal = {
                "vel_x": 0.0, "vel_y": 0.0,
                "heading": current_heading,
                "relative_heading": 0.0,
                "stop": True,
            }
            print(f"[Final Goal]: {goal}")
            print("*" * 50)
            self.previous_goal_heading = current_heading
            return goal

        goal = {
            "vel_x": vel_x, "vel_y": 0.0,
            "heading": absolute_heading,
            "relative_heading": relative_heading_radians,
            "stop": False,
        }
        print(f"[Final Goal]: {goal}")
        print("*" * 50)
        self.previous_goal_heading = absolute_heading
        return goal


# ---------------------------------------------------------------------------
# Search-mode prompt: shown to the VLM with the current frame + N past frames
# when the target is NOT visible in the current frame. Asks for a discrete
# rotation command so the robot can actively explore instead of stopping.
# ---------------------------------------------------------------------------
SEARCH_PROMPT_TEMPLATE = (
    "You are guiding a robot that is searching for the {target}.\n\n"
    "The {target} is NOT currently visible in the most recent frame.\n"
    "You will see up to {n_history} past frames followed by the current frame (last image).\n"
    "Use the history to reason about which direction the robot should rotate "
    "to bring the {target} into view. If the {target} appeared in an earlier "
    "frame on one side, prefer rotating toward that side.\n\n"
    "Choose one discrete rotation command:\n"
    '- "left" = rotate left (strong)\n'
    '- "slight_left" = rotate slightly left\n'
    '- "straight" = keep moving forward to see more of the scene\n'
    '- "slight_right" = rotate slightly right\n'
    '- "right" = rotate right (strong)\n\n'
    "Return only JSON:\n"
    '{{"action": "left" | "slight_left" | "straight" | "slight_right" | "right"}}'
)

SEARCH_FULL_MAGNITUDE = 0.3        # 0.3 * 45deg = 13.5deg per VLM call
SEARCH_SLIGHT_MAGNITUDE = 0.1      # 0.1 * 45deg = 4.5deg per VLM call
SEARCH_VEL_X = 0.3                 # small forward velocity during rotation
SEARCH_MAX_CUM_ROTATION_RAD = np.pi  # cap net commanded rotation since search started


class SearchVLMPredictor(TwoPassVLMPredictor):
    """
    VLM predictor with frame-history-driven search behavior.

    Extends TwoPassVLMPredictor. When Pass 1 says the target is visible, behaves
    identically to TwoPassVLMPredictor (Pass 2 heading + Pass 3 stop check).

    When Pass 1 says the target is NOT visible, instead of stopping this predictor:
      1. Appends the current frame to a rolling history buffer (deque, maxlen=history_size).
      2. Issues a multi-image "search" query to Qwen3-VL with up to N past frames +
         the current frame, asking for a discrete rotation command.
      3. Emits a goal that rotates the robot (and gently moves it forward) so the
         underlying locomotion policy can execute the rotation.

    A search budget (``max_search_steps``) caps the number of consecutive search
    calls before giving up and returning a stop goal, preventing infinite spin.
    """

    def __init__(self, target_object: str = "red disk marker",
                 model_path: str = None, device: str = "cuda",
                 model_type: str = "auto", trust_remote_code: bool = True,
                 discrete_heading: bool = False, direct_stop: bool = False,
                 history_size: int = 4, max_search_steps: int = 30):
        super().__init__(
            target_object=target_object,
            model_path=model_path,
            device=device,
            model_type=model_type,
            trust_remote_code=trust_remote_code,
            discrete_heading=discrete_heading,
            direct_stop=direct_stop,
        )
        self.history_size = history_size
        self.max_search_steps = max_search_steps
        self.history: deque = deque(maxlen=history_size)
        self.consecutive_search_steps = 0
        # Anchor for cumulative-rotation tracking — set on the first search
        # call after a target-visible transition; prevents heading commands
        # from compounding faster than the robot can physically rotate.
        self.search_start_heading: Optional[float] = None
        self.search_cumulative_rotation: float = 0.0

    def reset_history(self) -> None:
        """Clear frame history and search state (call between episodes)."""
        self.history.clear()
        self.consecutive_search_steps = 0
        self.search_start_heading = None
        self.search_cumulative_rotation = 0.0

    def _parse_search_action(self, response: str) -> Optional[str]:
        """Parse the 5-way discrete action from a search response."""
        _VALID = ("left", "slight_left", "straight", "slight_right", "right")
        value = None
        try:
            result = json.loads(response.strip())
            if isinstance(result, dict):
                value = str(result.get("action", "")).strip().lower()
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        if value not in _VALID:
            match = re.search(
                r'"action"\s*:\s*"(slight_left|slight_right|left|right|straight)"',
                response, re.IGNORECASE,
            )
            if match:
                value = match.group(1).lower()

        if value not in _VALID:
            print(f"WARNING: _parse_search_action failed to parse: {response[:200]}")
            return None
        return value

    def _search_step(self, current_image: Image.Image,
                     current_heading: float) -> Dict[str, Any]:
        """Run the search pass and return a goal dict that rotates the robot.

        Commanded heading = ``search_start_heading + cumulative_rotation``,
        with ``cumulative_rotation`` capped at ±SEARCH_MAX_CUM_ROTATION_RAD.
        Anchoring to a fixed start heading prevents commands from piling up
        faster than the robot can physically rotate.
        """
        self.history.append(current_image)
        self.consecutive_search_steps += 1

        # Anchor on the first call of this search episode
        if self.search_start_heading is None:
            self.search_start_heading = current_heading
            self.search_cumulative_rotation = 0.0
            print(f"[Search] Anchored search_start_heading={current_heading:.3f} rad "
                  f"({np.degrees(current_heading):.1f} deg)")

        if self.consecutive_search_steps > self.max_search_steps:
            print(f"[Search] Budget exhausted ({self.consecutive_search_steps} steps) — stopping")
            return {
                "vel_x": 0.0, "vel_y": 0.0,
                "heading": current_heading,
                "relative_heading": 0.0,
                "stop": True,
            }

        # Show history (older -> newer), then current frame last
        images = list(self.history)
        prompt = SEARCH_PROMPT_TEMPLATE.format(
            target=self.target_object, n_history=len(images) - 1,
        )
        response = self.query_model_multi_image(images, prompt)
        print(f"[Search Response]: {response}")
        action = self._parse_search_action(response)

        mapping = {
            "left":         -SEARCH_FULL_MAGNITUDE,
            "slight_left":  -SEARCH_SLIGHT_MAGNITUDE,
            "straight":      0.0,
            "slight_right":  SEARCH_SLIGHT_MAGNITUDE,
            "right":         SEARCH_FULL_MAGNITUDE,
        }
        heading_raw = mapping.get(action, 0.0) if action is not None else 0.0

        step_delta = -heading_raw * 45.0 * np.pi / 180.0
        proposed_cum = self.search_cumulative_rotation + step_delta

        if abs(proposed_cum) > SEARCH_MAX_CUM_ROTATION_RAD:
            # Hold at the cap instead of compounding further
            proposed_cum = np.sign(proposed_cum) * SEARCH_MAX_CUM_ROTATION_RAD
            print(f"[Search] Rotation cap hit: holding cumulative at "
                  f"{np.degrees(proposed_cum):.1f} deg")

        self.search_cumulative_rotation = proposed_cum
        absolute_heading = self.search_start_heading + self.search_cumulative_rotation
        relative_heading_radians = absolute_heading - current_heading

        print(f"[Search] action={action} step_delta={np.degrees(step_delta):.1f}deg "
              f"cumulative={np.degrees(self.search_cumulative_rotation):.1f}deg "
              f"commanded={np.degrees(absolute_heading):.1f}deg "
              f"(search_step {self.consecutive_search_steps}/{self.max_search_steps})")

        return {
            "vel_x": SEARCH_VEL_X,
            "vel_y": 0.0,
            "heading": absolute_heading,
            "relative_heading": relative_heading_radians,
            "stop": False,
        }

    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None,
                     current_heading: float = 0.0) -> Dict[str, Any]:
        """
        Scene-understanding-first pipeline with search fallback.

        Runs Pass 1 (scene understanding). If target is visible, delegates to
        TwoPassVLMPredictor.predict_goal for Pass 2/3. Otherwise invokes the
        multi-image search pass.
        """
        import time

        _N_SAMPLES = 3
        image = self.preprocess_frame(frame)

        # ---- Pass 1 only (scene understanding, majority vote) ----
        t0 = time.time()
        pass1_prompt = SCENE_UNDERSTANDING_PROMPT.format(target=self.target_object)
        pass1_scenes = []
        for i in range(_N_SAMPLES):
            resp = self.query_model(image, pass1_prompt)
            parsed = self._parse_scene_response(resp)
            print(f"[Pass 1 Sample {i+1}] Response: {resp}")
            print(f"[Pass 1 Sample {i+1}] Parsed: {parsed}")
            if parsed is not None:
                pass1_scenes.append(parsed)
        t1 = time.time()
        self.vlm_time_total += t1 - t0
        self.vlm_call_count += 1
        print("*" * 50)
        print(f"[Pass 1] Wall time: {t1 - t0:.2f}s  ({len(pass1_scenes)}/{_N_SAMPLES} parsed)")

        target_visible = False
        if pass1_scenes:
            target_visible = sum(s["target_visible"] for s in pass1_scenes) > len(pass1_scenes) / 2

        if not target_visible:
            print("[Search Mode] Target not visible — invoking search pass")
            t2 = time.time()
            goal = self._search_step(image, current_heading)
            self.vlm_time_total += time.time() - t2
            print(f"[Final Goal]: {goal}")
            print("*" * 50)
            self.previous_goal_heading = goal["heading"]
            return goal

        # Target IS visible: reset search state and run normal two-pass pipeline.
        print("[Search Mode] Target visible — resetting search state, running two-pass")
        self.consecutive_search_steps = 0
        self.search_start_heading = None
        self.search_cumulative_rotation = 0.0
        self.history.clear()
        return super().predict_goal(frame, prompt=prompt, current_heading=current_heading)


# ---------------------------------------------------------------------------
# Structured-memory search (task_spec.md §4 — the contribution).
#
# Unlike SearchVLMPredictor (which remembers raw pixels in a frame deque), this
# predictor keeps an explicit, text-rendered belief built from proprioception:
#   - explored_headings : discretized yaw bins already faced (coverage)
#   - last_seen_bearing : world yaw at the most recent target sighting (or None)
#   - visited_regions   : coarse (x, y) occupancy grid (coverage / anti-revisit)
#   - landmark_log      : non-target objects seen (reserved; unused in the MVP)
# The store is rendered into ONE single-image prompt fired only when the target
# is not visible, replacing the stop branch. The belief is *revisable*: when the
# robot re-faces last_seen_bearing and the target is still absent, that
# observation CONTRADICTS the belief, so last_seen_bearing is invalidated (the
# EVAL_SPEC.md headline). memoryless=True renders the store empty (the
# `memoryless-explore` blind-sweep baseline); invalidation=False ablates revision.
# ---------------------------------------------------------------------------
SEARCH_STRUCTURED_PROMPT_TEMPLATE = (
    "You are guiding a robot that is searching for the {target}, "
    "which is NOT currently visible.\n\n"
    "Search memory so far:\n"
    "- Directions already explored: {explored_headings}\n"
    "- The {target} was last seen toward: {last_seen_bearing}\n"
    "- Landmarks observed: {landmark_log}\n\n"
    "Recommend a normalized heading change in [-1, 1] to move toward the most "
    "promising unexplored direction, or back toward where the {target} was last "
    "seen.\n\n"
    "Definition:\n"
    "- negative = turn left\n"
    "- positive = turn right\n"
    "- 0 = go straight\n"
    "- magnitude = how strong the turn should be\n\n"
    "Return only JSON:\n"
    '{{"heading_change": heading change value between -1 and 1}}'
)

STRUCTURED_HEADING_BIN_DEG = 30.0          # width of an explored-heading bin
STRUCTURED_INVALIDATION_TOL_DEG = 25.0     # re-faced within this of last_seen => contradiction
STRUCTURED_VISIT_CELL_M = 1.0              # visited_regions grid cell size (m)
STRUCTURED_SEARCH_VEL_X = SEARCH_VEL_X     # gentle forward creep while searching


class SearchStructuredVLMPredictor(TwoPassVLMPredictor):
    """
    VLM predictor with an explicit, revisable structured-memory search.

    Extends TwoPassVLMPredictor. When Pass 1 says the target is visible it behaves
    exactly like TwoPassVLMPredictor (Pass 2 heading + Pass 3 stop) and records the
    sighting heading in ``last_seen_bearing``.

    When Pass 1 says the target is NOT visible, instead of stopping it fires a
    single-image "structured search" prompt whose text contains the belief store
    (headings explored, last-seen bearing, landmarks), parses the same
    ``heading_change ∈ [-1, 1]`` contract as the steering pass (3-sample median,
    0.1 dead zone, Δyaw = -h·45°), and rotates/creeps to explore.

    Revision (the contribution): before each not-visible search step, if the robot
    has rotated back to within ``STRUCTURED_INVALIDATION_TOL_DEG`` of
    ``last_seen_bearing`` and the target is still absent, the belief is contradicted
    and ``last_seen_bearing`` is cleared (that heading is marked explored instead).
    ``invalidation=False`` disables this for the ablation; ``memoryless=True``
    renders the store empty for the blind-sweep baseline.
    """

    def __init__(self, target_object: str = "red disk marker",
                 model_path: str = None, device: str = "cuda",
                 model_type: str = "auto", trust_remote_code: bool = True,
                 discrete_heading: bool = False, direct_stop: bool = False,
                 max_search_steps: int = 30, memoryless: bool = False,
                 invalidation: bool = True):
        super().__init__(
            target_object=target_object, model_path=model_path,
            device=device, model_type=model_type,
            trust_remote_code=trust_remote_code,
            discrete_heading=discrete_heading, direct_stop=direct_stop,
        )
        self.max_search_steps = max_search_steps
        self.memoryless = memoryless
        self.invalidation = invalidation
        # Set externally by the eval driver each episode; init here so a
        # standalone predictor (no driver) never hits an AttributeError.
        self.previous_goal_heading: Optional[float] = None
        # --- structured store ---
        self.explored_bins: set = set()                     # int yaw-bin indices faced
        self.last_seen_bearing: Optional[float] = None      # world yaw at last sighting
        self.visited_regions: Dict[Tuple[int, int], int] = {}
        self.landmark_log: List[str] = []
        self.consecutive_search_steps = 0

    def reset_history(self) -> None:
        """Clear the structured store + search budget (call between episodes).

        Named ``reset_history`` so the eval driver's generic
        ``hasattr(pred, 'reset_history')`` reset hook picks it up.
        """
        self.explored_bins.clear()
        self.last_seen_bearing = None
        self.visited_regions.clear()
        self.landmark_log.clear()
        self.consecutive_search_steps = 0

    # --- store helpers ----------------------------------------------------
    @staticmethod
    def _wrap_to_pi(angle: float) -> float:
        return float((angle + np.pi) % (2 * np.pi) - np.pi)

    def _bin_index(self, heading: float) -> int:
        bin_rad = np.radians(STRUCTURED_HEADING_BIN_DEG)
        return int(round(self._wrap_to_pi(heading) / bin_rad))

    def _mark_heading_explored(self, heading: float) -> None:
        self.explored_bins.add(self._bin_index(heading))

    def _mark_region_visited(self, current_xy: Optional[Tuple[float, float]]) -> None:
        if current_xy is None:
            return
        cx = int(np.floor(current_xy[0] / STRUCTURED_VISIT_CELL_M))
        cy = int(np.floor(current_xy[1] / STRUCTURED_VISIT_CELL_M))
        self.visited_regions[(cx, cy)] = self.visited_regions.get((cx, cy), 0) + 1

    @staticmethod
    def _rel_to_phrase(rel: float) -> str:
        """Render a relative heading (rad) as text. Env yaw sign: turning left
        increases yaw, so a direction at rel>0 is to the LEFT, rel<0 to the RIGHT."""
        deg = float(np.degrees(rel))
        if abs(deg) < STRUCTURED_HEADING_BIN_DEG / 2:
            return "straight ahead"
        if abs(deg) > 180.0 - STRUCTURED_HEADING_BIN_DEG / 2:
            return "directly behind"
        side = "left" if deg > 0 else "right"
        return f"{abs(deg):.0f} deg {side}"

    def _format_store(self, current_heading: float) -> Dict[str, str]:
        """Render the store relative to the robot's current facing (the frame the
        VLM can actually reason about). Forced empty when memoryless."""
        if self.memoryless:
            return {"explored_headings": "none yet",
                    "last_seen_bearing": "never seen yet",
                    "landmark_log": "none"}

        if self.explored_bins:
            bin_rad = np.radians(STRUCTURED_HEADING_BIN_DEG)
            ranked = sorted(
                (abs(self._wrap_to_pi(idx * bin_rad - current_heading)),
                 self._rel_to_phrase(self._wrap_to_pi(idx * bin_rad - current_heading)))
                for idx in self.explored_bins
            )
            phrases = []
            for _, phrase in ranked:
                if phrase not in phrases:
                    phrases.append(phrase)
            explored = ", ".join(phrases)
        else:
            explored = "none yet"

        if self.last_seen_bearing is None:
            last_seen = "never seen yet"
        else:
            last_seen = self._rel_to_phrase(
                self._wrap_to_pi(self.last_seen_bearing - current_heading))

        landmarks = ", ".join(self.landmark_log) if self.landmark_log else "none"
        return {"explored_headings": explored,
                "last_seen_bearing": last_seen,
                "landmark_log": landmarks}

    def _maybe_invalidate(self, current_heading: float) -> None:
        """Revision: if we've re-faced the believed last-seen heading and the
        target is still not visible, the belief is contradicted — drop it."""
        if not self.invalidation or self.last_seen_bearing is None:
            return
        rel = abs(self._wrap_to_pi(current_heading - self.last_seen_bearing))
        if rel <= np.radians(STRUCTURED_INVALIDATION_TOL_DEG):
            print(f"[Structured] Contradiction: re-faced last-seen heading "
                  f"({np.degrees(self.last_seen_bearing):.1f} deg) but "
                  f"{self.target_object} absent — invalidating belief.")
            self._mark_heading_explored(self.last_seen_bearing)
            self.last_seen_bearing = None

    def _structured_search_step(self, image: Image.Image,
                                current_heading: float) -> Dict[str, Any]:
        """Run the single-image structured-search pass; return a steering goal."""
        self.consecutive_search_steps += 1
        if self.consecutive_search_steps > self.max_search_steps:
            print(f"[Structured] Search budget exhausted "
                  f"({self.consecutive_search_steps} steps) — stopping")
            return {"vel_x": 0.0, "vel_y": 0.0, "heading": current_heading,
                    "relative_heading": 0.0, "stop": True}

        store = self._format_store(current_heading)
        prompt = SEARCH_STRUCTURED_PROMPT_TEMPLATE.format(
            target=self.target_object, **store)

        _N_SAMPLES = 3
        headings = []
        for i in range(_N_SAMPLES):
            resp = self.query_model(image, prompt)
            parsed = self._parse_heading_response(resp)
            print(f"[Structured Search Sample {i+1}] Response: {resp}")
            print(f"[Structured Search Sample {i+1}] Parsed: {parsed}")
            if parsed is not None:
                headings.append(parsed)

        heading_raw = float(np.median(headings)) if headings else 0.0
        if abs(heading_raw) < 0.1:
            heading_raw = 0.0
        relative_heading_radians = -heading_raw * 45.0 * np.pi / 180.0
        absolute_heading = current_heading + relative_heading_radians

        print(f"[Structured] store={store} heading_raw={heading_raw:.3f} "
              f"commanded={np.degrees(absolute_heading):.1f} deg "
              f"(search_step {self.consecutive_search_steps}/{self.max_search_steps})")

        return {"vel_x": STRUCTURED_SEARCH_VEL_X, "vel_y": 0.0,
                "heading": absolute_heading,
                "relative_heading": relative_heading_radians, "stop": False}

    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None,
                     current_heading: float = 0.0,
                     current_xy: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """
        Scene-understanding-first pipeline with structured-memory search fallback.

        Runs Pass 1 (scene understanding). If the target is visible, records the
        sighting heading and delegates to TwoPassVLMPredictor for Pass 2/3.
        Otherwise revises the belief (invalidation) and runs the structured search.
        """
        import time

        _N_SAMPLES = 3
        image = self.preprocess_frame(frame)

        # Update coverage store from proprioception (no-op render when memoryless).
        self._mark_heading_explored(current_heading)
        self._mark_region_visited(current_xy)

        # ---- Pass 1 only (scene understanding, majority vote) ----
        t0 = time.time()
        pass1_prompt = SCENE_UNDERSTANDING_PROMPT.format(target=self.target_object)
        pass1_scenes = []
        for i in range(_N_SAMPLES):
            resp = self.query_model(image, pass1_prompt)
            parsed = self._parse_scene_response(resp)
            print(f"[Pass 1 Sample {i+1}] Response: {resp}")
            print(f"[Pass 1 Sample {i+1}] Parsed: {parsed}")
            if parsed is not None:
                pass1_scenes.append(parsed)
        t1 = time.time()
        self.vlm_time_total += t1 - t0
        self.vlm_call_count += 1
        print("*" * 50)
        print(f"[Pass 1] Wall time: {t1 - t0:.2f}s  ({len(pass1_scenes)}/{_N_SAMPLES} parsed)")

        target_visible = False
        if pass1_scenes:
            target_visible = sum(s["target_visible"] for s in pass1_scenes) > len(pass1_scenes) / 2

        if not target_visible:
            self._maybe_invalidate(current_heading)
            print("[Structured Search] Target not visible — invoking structured search")
            t2 = time.time()
            goal = self._structured_search_step(image, current_heading)
            self.vlm_time_total += time.time() - t2
            print(f"[Final Goal]: {goal}")
            print("*" * 50)
            self.previous_goal_heading = goal["heading"]
            return goal

        # Target IS visible: record the sighting, reset search budget, run two-pass.
        self.last_seen_bearing = current_heading
        self.consecutive_search_steps = 0
        print(f"[Structured Search] Target visible — last_seen_bearing="
              f"{np.degrees(current_heading):.1f} deg, running two-pass")
        return super().predict_goal(frame, prompt=prompt, current_heading=current_heading)


class HistoryVLMPredictor(TwoPassVLMPredictor):
    """
    Two-pass VLM predictor that conditions Pass 1 (scene understanding) and
    Pass 3 (stop / bbox) on a rolling history of past frames, while keeping
    Pass 2 (heading) on the current frame only.

    Motivation: when the target is partially or briefly out of view the
    one-frame predictor effectively forgets where the target was and which
    way it had been steering. Letting the model see the last N frames gives
    it temporal context without changing the heading-pass dynamics.

    Behavior identical to TwoPassVLMPredictor when the history buffer is
    empty (first call after a reset), so warm-up is graceful.
    """

    def __init__(self, target_object: str = "red disk marker",
                 model_path: str = None, device: str = "cuda",
                 model_type: str = "auto", trust_remote_code: bool = True,
                 discrete_heading: bool = False, direct_stop: bool = False,
                 history_size: int = 3):
        super().__init__(
            target_object=target_object, model_path=model_path,
            device=device, model_type=model_type,
            trust_remote_code=trust_remote_code,
            discrete_heading=discrete_heading, direct_stop=direct_stop,
        )
        self.history_size = history_size
        # Stores past frames only; the current frame is appended as the last
        # image at query time.
        self.frame_history: deque = deque(maxlen=history_size)

    def reset_history(self) -> None:
        """Clear frame history (call between episodes)."""
        self.frame_history.clear()

    def _history_count(self) -> int:
        return len(self.frame_history)

    def _format_pass1_prompt(self) -> str:
        n = self._history_count()
        if n == 0:
            return SCENE_UNDERSTANDING_PROMPT.format(target=self.target_object)
        return SCENE_UNDERSTANDING_PROMPT_HISTORY.format(
            target=self.target_object, n_history=n,
        )

    def _format_pass3_bbox_prompt(self) -> str:
        n = self._history_count()
        if n == 0:
            return STOP_PROMPT_TEMPLATE.format(target=self.target_object)
        return STOP_PROMPT_HISTORY.format(
            target=self.target_object, n_history=n,
        )

    def _format_pass3_direct_prompt(self) -> str:
        n = self._history_count()
        if n == 0:
            return STOP_PROMPT_DIRECT_TEMPLATE.format(target=self.target_object)
        return STOP_PROMPT_DIRECT_HISTORY.format(
            target=self.target_object, n_history=n,
        )

    def _query_with_history(self, image: Image.Image, prompt: str) -> str:
        history = list(self.frame_history)
        if not history:
            return self.query_model(image, prompt)
        return self.query_model_multi_image(history + [image], prompt)

    def _query_pass1(self, image: Image.Image, prompt: str) -> str:
        return self._query_with_history(image, prompt)

    # _query_pass2 inherits the current-frame-only default.

    def _query_pass3(self, image: Image.Image, prompt: str) -> str:
        return self._query_with_history(image, prompt)

    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None,
                     current_heading: float = 0.0) -> Dict[str, Any]:
        """Run the two-pass pipeline and append the current frame to history."""
        # Preprocess once so we append the same image the model saw.
        image = self.preprocess_frame(frame)
        try:
            return super().predict_goal(
                frame, prompt=prompt, current_heading=current_heading,
            )
        finally:
            self.frame_history.append(image)


class SinglePassHistoryVLMPredictor(HuggingFaceVLMPredictor):
    """
    Single-pass VLM predictor with image history.

    Uses one prompt that asks for visibility, blocking, heading, and bbox
    in a single call (like HuggingFaceVLMPredictor) but conditions on N past
    frames followed by the current frame. Falls back to the standard
    single-image prompt while the history buffer is empty.

    Does not support LoRA (assumes the standard JSON output).
    """

    def __init__(self, model_path: str = None, device: str = "cuda",
                 model_type: str = "auto", trust_remote_code: bool = True,
                 history_size: int = 3):
        super().__init__(
            model_path=model_path, device=device,
            model_type=model_type, trust_remote_code=trust_remote_code,
            lora_adapter_path=None,
        )
        self.history_size = history_size
        self.frame_history: deque = deque(maxlen=history_size)

    def reset_history(self) -> None:
        """Clear frame history (call between episodes)."""
        self.frame_history.clear()

    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None,
                     current_heading: float = 0.0) -> Dict[str, float]:
        """Single-pass prediction with N past frames + current frame as input."""
        import time

        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        t0 = time.time()
        image = self.preprocess_frame(frame)
        try:
            history = list(self.frame_history)
            n_history = len(history)

            if n_history > 0:
                images = history + [image]
                if prompt is None:
                    prompt = SINGLE_PASS_PROMPT_HISTORY.format(
                        target=self.target_object, n_history=n_history,
                    )

                def _query() -> str:
                    return self.query_model_multi_image(images, prompt)
            else:
                if prompt is None:
                    prompt = SINGLE_PASS_PROMPT_TEMPLATE.format(target=self.target_object)

                def _query() -> str:
                    return self.query_model(image, prompt)

            sample_count = 3
            parsed_samples = []
            for i in range(sample_count):
                response = _query()
                parsed = self._parse_single_pass_response(response)
                print(f"[Single Pass+history({n_history}) Sample {i+1}] Response: {response}")
                print(f"[Single Pass+history({n_history}) Sample {i+1}] Parsed: {parsed}")
                if parsed is not None:
                    parsed_samples.append(parsed)

            print("*" * 50)
            print(f"Prompt: {prompt}")
            print(f"Parsed samples: {len(parsed_samples)}/{sample_count}")

            if not parsed_samples:
                goal = {
                    'vel_x': 0.0, 'vel_y': 0.0,
                    'heading': current_heading, 'relative_heading': 0.0,
                    'stop': True,
                }
                print("All single-pass samples failed to parse — stopping")
            else:
                visible_votes = [s["target_visible"] for s in parsed_samples]
                blocking_votes = [s["object_blocking"] for s in parsed_samples]
                target_visible = sum(visible_votes) > len(visible_votes) / 2
                object_blocking = sum(blocking_votes) > len(blocking_votes) / 2
                print(f"Single-pass visible votes: {visible_votes}")
                print(f"Single-pass blocking votes: {blocking_votes}")
                if not target_visible:
                    goal = {
                        'vel_x': 0.0, 'vel_y': 0.0,
                        'heading': current_heading, 'relative_heading': 0.0,
                        'stop': True,
                    }
                    print("Single-pass majority vote: target not visible — stopping")
                else:
                    aggregated_heading = float(np.median(
                        [s["heading_change"] for s in parsed_samples]
                    ))
                    stop_votes = [
                        (s["bbox_2d"][3] / 1000.0) >= STOP_BOTTOM_THRESHOLD
                        for s in parsed_samples
                    ]
                    should_stop = sum(stop_votes) > len(stop_votes) / 2
                    aggregated = {
                        "target_visible": target_visible,
                        "object_blocking": object_blocking,
                        "heading_change": aggregated_heading,
                        "bbox_2d": parsed_samples[0]["bbox_2d"],
                    }
                    print(f"Aggregated single-pass output: {aggregated}")
                    print(f"Single-pass stop votes: {stop_votes}")
                    goal = self.parse_response_to_goal(
                        json.dumps(aggregated), current_heading=current_heading,
                    )
                    if should_stop:
                        goal = {
                            'vel_x': 0.0, 'vel_y': 0.0,
                            'heading': current_heading, 'relative_heading': 0.0,
                            'stop': True,
                        }

            print(f"Parsed Goal: {goal}")
            print("*" * 50)

            if "heading" in goal:
                self.previous_goal_heading = goal["heading"]

            return goal
        finally:
            self.vlm_time_total += time.time() - t0
            self.vlm_call_count += 1
            self.frame_history.append(image)


class OpenVLAGoalPredictor(VLMGoalPredictor):
    """
    OpenVLA-based goal predictor (kept for compatibility).
    Note: Consider using HuggingFaceVLMPredictor instead.
    """
    
    def __init__(self, model_path: str, device: str = "cuda"):
        print("WARNING: OpenVLAGoalPredictor is deprecated. Consider using HuggingFaceVLMPredictor.")
        super().__init__(model_path, device)
    
    def load_model(self, model_path: str):
        """
        Load OpenVLA model.
        """
        print(f"Loading OpenVLA model from {model_path}...")
        # TODO: Implement OpenVLA model loading if needed
        # from openvla import load_vla
        # self.model = load_vla(model_path, device=self.device)
        raise NotImplementedError("OpenVLA integration not implemented. Use HuggingFaceVLMPredictor instead.")
    
    def predict_goal(self, frame: np.ndarray, prompt: Optional[str] = None) -> Dict[str, float]:
        """
        Use OpenVLA to predict navigation goal.
        """
        raise NotImplementedError("OpenVLA integration not implemented. Use HuggingFaceVLMPredictor instead.")


def create_vlm_predictor(predictor_type: str = "dummy", **kwargs) -> VLMGoalPredictor:
    """
    Factory function to create VLM predictors.

    Args:
        predictor_type: Type of predictor ('dummy', 'huggingface', 'hf', 'twopass', 'openvla')
        **kwargs: Additional arguments for predictor initialization
            - model_path: Ignored for 'huggingface'/'twopass' (always uses Qwen3-VL-8B-Instruct)
            - device: 'cuda' or 'cpu' (default: 'cuda')
            - trust_remote_code: Trust remote code (default: True)
            - target_object: str (default: 'red disk marker') — used only with 'twopass'

    Returns:
        VLMGoalPredictor instance

    Examples:
        # Dummy predictor for testing
        predictor = create_vlm_predictor('dummy')

        # Qwen3-VL-8B-Instruct (single-pass)
        predictor = create_vlm_predictor('huggingface', device='cuda')

        # Three-pass predictor with configurable target
        predictor = create_vlm_predictor('twopass', device='cuda', target_object='red disk marker')
    """
    if predictor_type == "dummy":
        return DummyVLMPredictor(**kwargs)
    elif predictor_type in ["huggingface", "hf"]:
        return HuggingFaceVLMPredictor(**kwargs)
    elif predictor_type == "twopass":
        target_object = kwargs.pop("target_object", "red disk marker")
        discrete_heading = kwargs.pop("discrete_heading", False)
        direct_stop = kwargs.pop("direct_stop", False)
        return TwoPassVLMPredictor(
            target_object=target_object,
            discrete_heading=discrete_heading,
            direct_stop=direct_stop,
            **kwargs,
        )
    elif predictor_type == "search":
        target_object = kwargs.pop("target_object", "red disk marker")
        discrete_heading = kwargs.pop("discrete_heading", False)
        direct_stop = kwargs.pop("direct_stop", False)
        history_size = kwargs.pop("history_size", 4)
        max_search_steps = kwargs.pop("max_search_steps", 30)
        return SearchVLMPredictor(
            target_object=target_object,
            discrete_heading=discrete_heading,
            direct_stop=direct_stop,
            history_size=history_size,
            max_search_steps=max_search_steps,
            **kwargs,
        )
    elif predictor_type == "search_structured":
        target_object = kwargs.pop("target_object", "red disk marker")
        discrete_heading = kwargs.pop("discrete_heading", False)
        direct_stop = kwargs.pop("direct_stop", False)
        max_search_steps = kwargs.pop("max_search_steps", 30)
        memoryless = kwargs.pop("memoryless", False)
        invalidation = kwargs.pop("invalidation", True)
        return SearchStructuredVLMPredictor(
            target_object=target_object,
            discrete_heading=discrete_heading,
            direct_stop=direct_stop,
            max_search_steps=max_search_steps,
            memoryless=memoryless,
            invalidation=invalidation,
            **kwargs,
        )
    elif predictor_type == "history":
        target_object = kwargs.pop("target_object", "red disk marker")
        discrete_heading = kwargs.pop("discrete_heading", False)
        direct_stop = kwargs.pop("direct_stop", False)
        history_size = kwargs.pop("history_size", 3)
        return HistoryVLMPredictor(
            target_object=target_object,
            discrete_heading=discrete_heading,
            direct_stop=direct_stop,
            history_size=history_size,
            **kwargs,
        )
    elif predictor_type == "history_single":
        history_size = kwargs.pop("history_size", 3)
        # Drop two-pass-only kwargs if a generic launcher passes them.
        kwargs.pop("discrete_heading", None)
        kwargs.pop("direct_stop", None)
        kwargs.pop("target_object", None)
        return SinglePassHistoryVLMPredictor(
            history_size=history_size,
            **kwargs,
        )
    elif predictor_type == "openvla":
        return OpenVLAGoalPredictor(**kwargs)
    else:
        raise ValueError(
            f"Unknown predictor type: {predictor_type}. "
            "Choose from: dummy, huggingface, hf, twopass, search, search_structured, "
            "history, history_single, openvla"
        )
