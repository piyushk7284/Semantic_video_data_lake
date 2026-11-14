import gc
import logging
import os
import threading

logger = logging.getLogger("VLMVerifier")

# Global mutex to serialize Metal command buffer submissions and prevent concurrent race conditions
_VLM_LOCK = threading.Lock()

# On-demand MLX handles
_HAS_MLX = None
_mx = None
_load = None
_generate = None
_apply_chat_template = None
_load_config = None


def _ensure_mlx_vlm() -> bool:
    global _HAS_MLX, _mx, _load, _generate, _apply_chat_template, _load_config
    if _HAS_MLX is True:
        return True
    if _HAS_MLX is False:
        return False
    try:
        import mlx.core as _mx_module
        from mlx_vlm import load as _load_fn, generate as _gen_fn
        from mlx_vlm.prompt_utils import apply_chat_template as _act_fn
        from mlx_vlm.utils import load_config as _lc_fn

        _mx = _mx_module
        _load = _load_fn
        _generate = _gen_fn
        _apply_chat_template = _act_fn
        _load_config = _lc_fn
        _HAS_MLX = True
        return True
    except Exception as e:
        logger.warning(f"MLX-VLM is not available in this environment: {e}")
        _HAS_MLX = False
        return False


class VLMVerifierM1:
    def __init__(self, model_id="mlx-community/Qwen3-VL-4B-Instruct-4bit"):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.config = None

    def load_model(self):
        if not _ensure_mlx_vlm():
            raise RuntimeError("mlx-vlm or Apple Silicon Metal GPU is not available in this environment.")

        with _VLM_LOCK:
            if self.model is None:
                self.model, self.processor = _load(self.model_id)
                self.config = _load_config(self.model_id)
                if _mx and hasattr(_mx, "synchronize"):
                    try:
                        _mx.synchronize()
                    except Exception:
                        pass

    def verify_evidence(self, crop_path: str, user_query: str) -> str:
        if not os.path.exists(crop_path):
            return f"Error: Evidence crop file not found at {crop_path}"
        try:
            self.load_model()
        except Exception as e:
            return f"[VLM Offline]: Local VLM model unavailable ({e}). Primary semantic search & detection remain 100% active."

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
                formatted_prompt = _apply_chat_template(
                    self.processor, self.config, prompt, num_images=1
                )
                res = _generate(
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
                if _mx and hasattr(_mx, "synchronize"):
                    try:
                        _mx.synchronize()
                    except Exception:
                        pass
                if _mx and hasattr(_mx, "clear_cache"):
                    try:
                        _mx.clear_cache()
                    except Exception:
                        pass
                elif _mx and hasattr(_mx, "metal") and hasattr(_mx.metal, "clear_cache"):
                    try:
                        _mx.metal.clear_cache()
                    except Exception:
                        pass
                gc.collect()

        return output_text


# Alias for backward compatibility
BlueVLMVerifierM1 = VLMVerifierM1
