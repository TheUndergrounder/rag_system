# src/llm_wrapper.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.config import LLM_MODEL_PATH, LLM_MAX_TOKENS, LLM_TEMPERATURE, LLM_DO_SAMPLE


class LocalLLM:
    def __init__(self, model_path: str):
        print(f"Loading LLM from: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        # The 8B model fits entirely on a single GPU - load it onto cuda:0.
        # device_map="auto"/"sequential" are not needed here: "auto" hangs on L40 (no NVLink),
        # "sequential" is no faster (the GPUs work in turns, not in parallel).
        if torch.cuda.is_available():
            print(f"Detected {torch.cuda.device_count()} GPU(s), loading onto cuda:0")
            device_map = {"": 0}
            dtype = torch.float16
        else:
            print("No GPUs detected, using CPU...")
            device_map = "cpu"
            dtype = torch.bfloat32

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map=device_map,
            dtype=dtype,
            trust_remote_code=True
        )
        self.model.eval()

        # Llama3 stop tokens: eos + <|eot_id|> (end of assistant turn).
        # Without <|eot_id|> the model generates up to max_new_tokens and appends extra text.
        self.terminators = [self.tokenizer.eos_token_id]
        eot = self.tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if isinstance(eot, int) and eot >= 0:
            self.terminators.append(eot)

        print("LLM loaded.")

    def generate(self, prompt: str) -> str:
        # Wrap in Llama3 chat format - otherwise the model follows instructions worse.
        messages = [
            {
                "role": "system",
                # Neutral system prompt: the specifics (GOST expert / general question)
                # already come inside the prompt from make_prompt() or get_general_response().
                "content": "You are a polite assistant. Answer briefly and to the point.",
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
