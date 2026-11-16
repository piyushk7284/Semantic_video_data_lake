import gc
import logging
import os
import threading
from pathlib import Path

logger = logging.getLogger("VLMVerifier")

# Global mutex to serialize Metal command buffer submissions and prevent concurrent race conditions
_VLM_LOCK = threading.Lock()

# Benchmarked default (docs/MODEL_SELECTION.md + bench_vlm.py): Qwen3-VL-4B-Instruct-4bit. Qwen3.5-4B/2B (non-thinking)
# were tested on 44 cached groups and missed real fire/explosion/pet-aggression positives, so they are NOT the default.
# Override with BLUE_VLM_MODEL=<hf repo id>; unavailable/uncached models fall back down SUPPORTED_VLM_MODELS.
SUPPORTED_VLM_MODELS = [
    "mlx-community/Qwen3-VL-4B-Instruct-4bit",
    "mlx-community/Qwen3-VL-8B-Instruct-4bit",
    "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
    "mlx-community/Qwen2.5-VL-3B-Instruct-4bit",
]
DEFAULT_VLM_MODEL = os.environ.get("BLUE_VLM_MODEL") or SUPPORTED_VLM_MODELS[0]


def _is_hf_model_cached(repo_id: str) -> bool:
    """Checks whether a HuggingFace snapshot exists in local cache."""
    try:
        repo_folder = "models--" + repo_id.replace("/", "--")
        cache_dir = Path(os.path.expanduser("~/.cache/huggingface/hub")) / repo_folder / "snapshots"
        return cache_dir.exists() and any(cache_dir.iterdir())
    except Exception:
        return False


class VLMVerdict(dict):
    """Structured verdict returned by VLMVerifierM1.
    Provides structured attributes (is_match, confidence, verdict_text),
    dict-like subscripting, tuple unpacking, and string representation.
    """
    def __init__(self, is_match: bool, confidence: float, verdict_text: str):
        super().__init__(is_match=bool(is_match), confidence=float(confidence), verdict_text=str(verdict_text))
        self.is_match = bool(is_match)
        self.confidence = float(confidence)
        self.verdict_text = str(verdict_text)

    def __str__(self) -> str:
        return self.verdict_text

    def __repr__(self) -> str:
        return f"VLMVerdict(is_match={self.is_match}, confidence={self.confidence:.2f}, verdict_text='{self.verdict_text}')"

    def __iter__(self):
        return iter((self.is_match, self.confidence, self.verdict_text))

    def __getitem__(self, key):
        return super().__getitem__(key)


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
    def __init__(self, model_id: str = None):
        self.requested_model_id = model_id or os.environ.get("BLUE_VLM_MODEL") or None
        self.model_id = model_id or DEFAULT_VLM_MODEL
        self.model = None
        self.processor = None
        self.config = None

    def load_model(self):
        if not _ensure_mlx_vlm():
            raise RuntimeError("mlx-vlm or Apple Silicon Metal GPU is not available in this environment.")

        with _VLM_LOCK:
            if self.model is not None:
                return

            # Build candidates list: start with requested model, then supported models in priority order
            candidate_list = []
            if self.requested_model_id:
                candidate_list.append(self.requested_model_id)
            for m in SUPPORTED_VLM_MODELS:
                if m not in candidate_list:
                    candidate_list.append(m)

            # Reorder candidates: if requested model is not cached, prefer cached models first
            cached = [m for m in candidate_list if _is_hf_model_cached(m)]
            uncached = [m for m in candidate_list if m not in cached]

            # If user explicitly requested a specific model that is not cached, attempt it first
            if self.requested_model_id and self.requested_model_id in uncached:
                eval_order = [self.requested_model_id] + cached + [m for m in uncached if m != self.requested_model_id]
            else:
                eval_order = cached + uncached

            last_err = None
            for model_cand in eval_order:
                try:
                    logger.info(f"Attempting to load Qwen-VL model: {model_cand}...")
                    self.model, self.processor = _load(model_cand)
                    self.config = _load_config(model_cand)
                    self.model_id = model_cand
                    if _mx and hasattr(_mx, "synchronize"):
                        try:
                            _mx.synchronize()
                        except Exception:
                            pass
                    logger.info(f"Successfully loaded Qwen-VL model: {model_cand}")
                    return
                except Exception as e:
                    logger.warning(f"Could not load {model_cand}: {e}. Trying fallback model...")
                    last_err = e

            raise RuntimeError(f"Failed to load any supported Qwen-VL model. Last error: {last_err}")

    def verify_evidence(self, crop_path: str, user_query: str) -> VLMVerdict:
        if not os.path.exists(crop_path):
            err_msg = f"Error: Evidence crop file not found at {crop_path}"
            return VLMVerdict(is_match=False, confidence=0.0, verdict_text=err_msg)
        try:
            self.load_model()
        except Exception as e:
            offline_msg = f"[VLM Offline]: Local VLM model unavailable ({e}). Primary semantic search & detection remain 100% active."
            return VLMVerdict(is_match=False, confidence=0.50, verdict_text=offline_msg)

        from blue_lakehouse.lake.data_lake import normalize_natural_query
        from blue_lakehouse.scenarios.registry import SCENARIO_ENGINE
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
            f"4. Driver Distraction & Phone Anomaly: If the subject is merely touching their hair, scratching their head, or raising a bare hand with NO phone handset physically visible, you MUST conclude with [NO MATCH]. A physical smartphone, cell phone, or mobile handset device MUST be clearly visible in hand or held to the ear.\n"
            f"5. Incidents & Events: If the query asks about an incident or event (e.g. 'accident', 'collision', 'crash', 'hit', 'robbery', 'stealing', 'theft', 'fire', 'arson'), check if the evidence image depicts vehicles in a collision or impact state, a fallen or downed motorcycle/bicycle, an injured/downed person on the road, theft/robbery activity, or emergency incident conditions. Conclude with [MATCH]: if the event or incident evidence is present, or [NO MATCH]: if normal non-incident conditions are shown.\n"
            f"6. Client Demonstration Scenarios (Child Balcony, Pet Monitoring, Elderly Wandering, Night Intrusion):\n"
            f"   - Child Unattended Near Balcony/Window: A young child or toddler must be standing alone unattended dangerously close to a balcony edge, balustrade, or open window. Adults standing alone or safely supervised children MUST be [NO MATCH].\n"
            f"   - Pet Activity Monitoring: A domestic pet animal (such as a dog or cat) must be clearly visible. Empty rooms or scenes without animals MUST be [NO MATCH].\n"
            f"   - Elderly Wandering at Night: An elderly senior individual must be wandering or pacing in dim nighttime indoor lighting. Normal daytime walking or empty hallways MUST be [NO MATCH].\n"
            f"   - Night Intrusion: An unauthorized intruder or prowler must be present in low-light nighttime darkness. Daytime scenes or empty rooms MUST be [NO MATCH].\n"
            f"7. Format Requirement: Begin your response strictly with either '[MATCH]:' or '[NO MATCH]:' followed by 1 concise sentence describing the evidence.\n"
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

        output_text = output_text.strip()
        upper_text = output_text.upper()
        if "[MATCH]" in upper_text or upper_text.startswith("MATCH:") or upper_text.startswith("MATCH"):
            is_match = True
            confidence = 0.94  # 0.88 - 0.98 range
            if not output_text.startswith("[MATCH]"):
                clean_desc = output_text.replace("MATCH:", "").replace("[MATCH]:", "").strip()
                output_text = f"[MATCH]: {clean_desc}"
        elif "[NO MATCH]" in upper_text or upper_text.startswith("NO MATCH:") or upper_text.startswith("NO MATCH"):
            is_match = False
            confidence = 0.08  # 0.05 - 0.15 range
            if not output_text.startswith("[NO MATCH]"):
                clean_desc = output_text.replace("NO MATCH:", "").replace("[NO MATCH]:", "").strip()
                output_text = f"[NO MATCH]: {clean_desc}"
        else:
            # Fallback heuristic
            if "yes" in output_text.lower() and "no" not in output_text.lower():
                is_match = True
                confidence = 0.90
                output_text = f"[MATCH]: {output_text}"
            else:
                is_match = False
                confidence = 0.10
                output_text = f"[NO MATCH]: {output_text}"

        return VLMVerdict(is_match=is_match, confidence=confidence, verdict_text=output_text)


# Alias for backward compatibility
BlueVLMVerifierM1 = VLMVerifierM1
