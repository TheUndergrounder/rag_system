# src/llm_wrapper.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.config import LLM_DEVICE_MAP, LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_DO_SAMPLE

class LocalLLM:
    def __init__(self, model_path: str):
        """
        Инициализирует модель и токенизатор.
        model_path: путь к папке с моделью (содержит config.json, tokenizer.model и т.д.)
        """
        print(f"Загрузка LLM из: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False  # для некоторых моделей лучше использовать медленный токенизатор
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=LLM_DEVICE_MAP,
            torch_dtype=torch.bfloat16,  # экономия памяти, хорошее качество
            trust_remote_code=True
        )
        self.model.eval()
        print("LLM загружена.")

    def generate(self, prompt: str) -> str:
        """
        Генерирует ответ на основе промпта.
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=LLM_MAX_TOKENS,
                do_sample=LLM_DO_SAMPLE,
                temperature=LLM_TEMPERATURE if LLM_DO_SAMPLE else 1.0,
                pad_token_id=self.tokenizer.eos_token_id
            )
        # Декодируем только новую часть (ответ), пропуская промпт
        input_length = inputs['input_ids'].shape[1]
        response = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True
        )
        return response.strip()