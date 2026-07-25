# src/llm_wrapper.py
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

        # Модель 8B целиком влезает в одну карту — грузим на cuda:0.
        # device_map="auto"/"sequential" тут не нужны: "auto" виснет на L40 (нет NVLink),
        # "sequential" не быстрее (карты работают по очереди, не параллельно).
        if torch.cuda.is_available():
            print(f"Обнаружено {torch.cuda.device_count()} GPU, грузим на cuda:0")
            device_map = {"": 0}
            dtype = torch.float16
        else:
            print("GPU не обнаружены, используем CPU...")
            device_map = "cpu"
            dtype = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=True
        )
        self.model.eval()

        # Стоп-токены Llama3: eos + <|eot_id|> (конец реплики ассистента).
        # Без <|eot_id|> модель генерит до max_new_tokens и дописывает лишнее.
        self.terminators = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0:
            self.terminators.append(eot)

        print("LLM загружена.")

    def generate(self, prompt: str) -> str:
        # Оборачиваем в chat-формат Llama3 — иначе модель хуже держит инструкции.
        messages = [
            {
                "role": "system",
                # Нейтральный системный промпт: специфика (эксперт по ГОСТам / общий вопрос)
                # приходит уже внутри prompt из make_prompt() либо get_general_response().
                "content": "Ты — вежливый ассистент. Отвечай на русском языке, кратко и по делу.",
            },
            {"role": "user", "content": prompt},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=LLM_MAX_TOKENS,
                do_sample=LLM_DO_SAMPLE,
                temperature=LLM_TEMPERATURE if LLM_DO_SAMPLE else 1.0,
                eos_token_id=self.terminators,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        input_length = inputs["input_ids"].shape[-1]
        response = self.tokenizer.decode(
            outputs[0][input_length:],
            skip_special_tokens=True,
        )
        return response.strip()
