"""
Модуль с классом LocalEmbeddings для работы с моделью эмбеддингов.
"""
import torch
from transformers import AutoTokenizer, AutoModel


class LocalEmbeddings:
    """Обертка для локальной модели с правильной загрузкой"""

    def __init__(self, model_path, device="cpu"):
        # Загружаем модель и токенизатор напрямую по указанному пути
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True
        )
        self.model = AutoModel.from_pretrained(
            str(model_path),
            local_files_only=True
        )
        self.model.to(device)
        self.model.eval()
        self.device = device

    def encode(self, texts):
        """Кодирует тексты в векторы (возвращает numpy array)"""
        if isinstance(texts, str):
            texts = [texts]

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )

        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            embeddings = outputs.last_hidden_state[:, 0, :]  # CLS token
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        return embeddings.cpu().numpy()
