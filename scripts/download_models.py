from huggingface_hub import snapshot_download
from pathlib import Path
import argparse

models_dir = Path(__file__).parent.parent / "models"


def download_embedding_model(force=False):
    """Downloads the embeddings model"""
    local_dir = models_dir / "multilingual-e5-base"

    if local_dir.exists() and not force:
        print("Embeddings model already exists. Use --force to re-download.")
        return

    print("Downloading the embeddings model (intfloat/multilingual-e5-base)...")
    snapshot_download(
        repo_id="intfloat/multilingual-e5-base",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
        resume_download=True
    )
    print("Embeddings model downloaded")


def download_llm_model(force=False):
    """Downloads the LLM model"""
    local_dir = models_dir / "saiga_llama3_8b"

    if local_dir.exists() and not force:
        print("LLM model already exists. Use --force to re-download.")
        return

    print("Downloading the LLM model (IlyaGusev/saiga_llama3_8b)...")
    snapshot_download(
        repo_id="IlyaGusev/saiga_llama3_8b",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
        resume_download=True
    )
    print("LLM model downloaded!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Overwrite the models")
    parser.add_argument("--model", choices=["embedding", "llm", "all"], default="all",
                        help="Which model to download")
    args = parser.parse_args()

    models_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ["embedding", "all"]:
        download_embedding_model(args.force)

    if args.model in ["llm", "all"]:
        download_llm_model(args.force)

    print("\nDone")
