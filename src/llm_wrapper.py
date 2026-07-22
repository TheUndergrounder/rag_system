# src/llm_wrapper.py (упрощённый вариант)
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.config import LLM_MODEL_PATH, LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_DO_SAMPLE


class LocalLLM:
    def __init__(self, model_path: str):
        print(f"Загрузка LLM из: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        # Определяем устройство
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0

        if gpu_count >= 1:
            print(f"Обнаружено {gpu_count} GPU, используем 'auto' для распределения...")
            device_map = "auto"
            dtype = torch.float16
        else:
            print("GPU не обнаружены, используем CPU...")
            device_map = "cpu"
            dtype = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            dtype=dtype,  # вместо torch_dtype
            trust_remote_code=True
        )
        self.model.eval()
        print("LLM загружена.")

    def generate(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=LLM_MAX_TOKENS,
                do_sample=LLM_DO_SAMPLE,
                temperature=LLM_TEMPERATURE if LLM_DO_SAMPLE else 1.0,
                pad_token_id=self.tokenizer.eos_token_id
            )
        input_length = inputs['input_ids'].shape[1]
        response = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True
        )
        return response.strip()