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
    def __init__(self, model_id="mlx-community/Qwen2.5-VL-3B-Instruct-4bit"):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.config = None

    def load_model(self):
        with _VLM_LOCK:
            if self.model is None:
                self.model, self.processor = load(self.model_id)
                # transformers >= 4.49 defaults to Qwen2VLImageProcessorFast which rejects non-PyTorch
                # return_tensors (mlx). For Qwen models, swap to standard Qwen2VLImageProcessor (use_fast=False).
                if "Qwen" in self.model_id:
                    try:
                        self.processor.image_processor = Qwen2VLImageProcessor.from_pretrained(
                            self.model_id, local_files_only=True, use_fast=False
                        )
                    except Exception:
                        try:
                            self.processor.image_processor = Qwen2VLImageProcessor.from_pretrained(
                                self.model_id, use_fast=False
                            )
                        except Exception as e:
                            print(f"[VLMVerifier] Warning swapping image processor: {e}")
                self.config = load_config(self.model_id)
                if hasattr(mx, "synchronize"):
                    mx.synchronize()

    def verify_evidence(self, crop_path: str, user_query: str) -> str:
        if not os.path.exists(crop_path):
            return f"Error: Evidence crop file not found at {crop_path}"
        self.load_model()
        prompt = (
            f"You are an automated CCTV surveillance and evidence verification system.\n"
            f"Target Query: '{user_query}'\n\n"
            f"Analyze this cropped surveillance evidence image to verify if it satisfies the query.\n"
            f"Verification Rules:\n"
            f"1. Treat singular and plural terms as equivalent (e.g. 'women' matches an individual woman/female; 'people' matches a person; 'vehicles' matches a car/truck/bike).\n"
            f"2. Consider synonyms, visual attributes, apparel, actions, and evident demographic/gender presentation.\n"
            f"3. If visual attributes match or are consistent with the query, conclude with MATCH. If the subject clearly belongs to an incompatible category (e.g. male when querying women, or vehicle when querying person), conclude with NO MATCH.\n\n"
            f"Output strictly 1-2 concise sentences in this exact format:\n"
            f"[MATCH or NO MATCH]: <Brief visual description of the subject and reason for verdict.>"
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
                    [crop_path],
                    max_tokens=80,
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
