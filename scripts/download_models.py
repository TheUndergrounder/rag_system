from huggingface_hub import snapshot_download
from pathlib import Path
import argparse

models_dir = Path(__file__).parent.parent / "models"


def download_embedding_model(force=False):
    """Скачивает модель для эмбеддингов"""
    local_dir = models_dir / "multilingual-e5-base"

    if local_dir.exists() and not force:
        print("Модель эмбеддингов уже существует. Используйте --force для перезагрузки.")
        return

    print("Скачивание модели эмбеддингов (intfloat/multilingual-e5-base)...")
    snapshot_download(
        repo_id="intfloat/multilingual-e5-base",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
        resume_download=True
    )
    print("Модель эмбеддингов скачана")


def download_llm_model(force=False):
    """Скачивает LLM модель"""
    local_dir = models_dir / "saiga_llama3_8b"

    if local_dir.exists() and not force:
        print("LLM модель уже существует. Используйте --force для перезагрузки.")
        return

    print("Скачивание LLM модели (IlyaGusev/saiga_llama3_8b)...")
    snapshot_download(
        repo_id="IlyaGusev/saiga_llama3_8b",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
        resume_download=True
    )
    print("LLM модель скачана!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Перезаписать модели")
    parser.add_argument("--model", choices=["embedding", "llm", "all"], default="all",
                        help="Какую модель скачать")
    args = parser.parse_args()

    models_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ["embedding", "all"]:
        download_embedding_model(args.force)

    if args.model in ["llm", "all"]:
        download_llm_model(args.force)

    print("\nГотово")