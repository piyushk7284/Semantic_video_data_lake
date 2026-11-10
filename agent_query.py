import gc
import os
import threading
import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

# Global mutex to serialize Metal command buffer submissions and prevent concurrent race conditions
_VLM_LOCK = threading.Lock()


class VLMVerifierM1:
    def __init__(self, model_id="mlx-community/Qwen3-VL-4B-Instruct-4bit"):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.config = None

    def load_model(self):
        with _VLM_LOCK:
            if self.model is None:
                self.model, self.processor = load(self.model_id)
                self.config = load_config(self.model_id)
                if hasattr(mx, "synchronize"):
                    mx.synchronize()

    def verify_evidence(self, crop_path: str, user_query: str) -> str:
        if not os.path.exists(crop_path):
            return f"Error: Evidence crop file not found at {crop_path}"
        self.load_model()

        from data_lake import normalize_natural_query
        from scenarios import SCENARIO_ENGINE
        target_term = normalize_natural_query(user_query)["clean_query"]
        scen = SCENARIO_ENGINE.match_scenario(user_query)
        scenario_guidance = ""
        if scen:
            scenario_guidance = f"\nTarget AI Scenario: {scen['badge']} {scen['name']}\nScenario Verification Focus: {scen['vlm_prompt']}\n"

        # Resize image to compact resolution (max 336x336) to prevent token explosion and Metal OOM on 8GB Mac
        input_image = crop_path
        try:
            from PIL import Image
            img = Image.open(crop_path).convert("RGB")
            if max(img.size) > 336:
                img.thumbnail((336, 336), Image.Resampling.LANCZOS)
                compact_path = f"/tmp/vlm_crop_{os.path.basename(crop_path)}"
                img.save(compact_path, quality=90)
                input_image = compact_path
        except Exception:
            input_image = crop_path

        prompt = (
            f"You are an automated CCTV surveillance forensic auditor and evidence verification system.\n"
            f"Target Query: '{target_term}'\n"
            f"{scenario_guidance}\n"
            f"Carefully examine this cropped surveillance evidence image to verify if it specifically satisfies the query.\n"
            f"Verification Rules:\n"
            f"1. Subject & Category: Singular/plural terms are equivalent ('women' matches an individual woman, 'vehicles' matches car/truck). Incompatible categories must be [NO MATCH].\n"
            f"2. Specific Objects & Devices: If the query specifies an object, device, or accessory (e.g. 'phone', 'cell phone', 'helmet', 'hat', 'bag', 'backpack', 'fire', 'smoke'), that specific item MUST be clearly visible. If the requested item is absent, hidden, or not visible in the crop, you MUST conclude with [NO MATCH].\n"
            f"3. Actions & Activities: If the query specifies an action or activity (e.g. 'using phone', 'talking on phone', 'looking at phone', 'running', 'sitting', 'eating'), the subject MUST actually be performing that specific action. If the subject is merely present without performing the requested action (e.g. a driver with hands on the steering wheel and no phone), you MUST conclude with [NO MATCH].\n"
            f"4. Incidents & Events: If the query asks about an incident or event (e.g. 'accident', 'collision', 'crash', 'hit', 'robbery', 'stealing', 'theft', 'fire', 'arson'), check if the evidence image depicts vehicles in a collision or impact state, a fallen or downed motorcycle/bicycle, an injured/downed person on the road, theft/robbery activity, or emergency incident conditions. Conclude with [MATCH]: if the event or incident evidence is present, or [NO MATCH]: if normal non-incident conditions are shown.\n"
            f"5. Format Requirement: Begin your response strictly with either '[MATCH]:' or '[NO MATCH]:' followed by 1 concise sentence describing the evidence.\n"
            f"IMPORTANT: If the requested action or object is absent, you must NEVER output [MATCH]. Output strictly [NO MATCH]: <reason>."
        )

        with _VLM_LOCK:
            try:
                formatted_prompt = apply_chat_template(
                    self.processor, self.config, prompt, num_images=1
                )
                res = generate(
                    self.model,
                    self.processor,
                    formatted_prompt,
                    [input_image],
                    max_tokens=60,
                    temp=0.0,
                    verbose=False
                )
                output_text = res.text if hasattr(res, "text") else str(res)
            finally:
                # Synchronize GPU queue before clearing cache to prevent Metal command buffer aborts
                if hasattr(mx, "synchronize"):
                    try:
                        mx.synchronize()
                    except Exception:
                        pass
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
                gc.collect()

        return output_text


# Alias for backward compatibility
BlueVLMVerifierM1 = VLMVerifierM1
