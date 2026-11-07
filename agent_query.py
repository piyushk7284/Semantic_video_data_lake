import gc
import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


class VLMVerifierM1:
    def __init__(self, model_id="mlx-community/Qwen2.5-VL-3B-Instruct-4bit"):
        self.model_id = model_id
        self.model = None
        self.processor = None
        self.config = None

    def load_model(self):
        if self.model is None:
            self.model, self.processor = load(self.model_id)
            self.config = load_config(self.model_id)

    def verify_evidence(self, crop_path: str, user_query: str) -> str:
        self.load_model()
        prompt = (
            f"You are an automated CCTV safety and operations auditor. "
            f"Query: '{user_query}'. "
            f"Examine this cropped evidence image. Reply in 1-2 short sentences: "
            f"State whether it matches the query and describe the object/subject visible."
        )
        formatted_prompt = apply_chat_template(
            self.processor, self.config, prompt, num_images=1
        )
        res = generate(
            self.model,
            self.processor,
            formatted_prompt,
            [crop_path],
            max_tokens=70,
            temp=0.0,
            verbose=False
        )
        mx.metal.clear_cache()
        gc.collect()
        return res.text if hasattr(res, "text") else str(res)


# Alias for backward compatibility
BlueVLMVerifierM1 = VLMVerifierM1

