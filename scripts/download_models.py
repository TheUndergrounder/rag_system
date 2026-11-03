from huggingface_hub import snapshot_download
from pathlib import Path
import argparse

models_dir = Path(__file__).parent.parent / "models"


def download_embedding_model(force=False):
    """Downloads the embedding model BAAI/bge-base-en-v1.5."""
    local_dir = models_dir / "bge-base-en-v1.5"

    if local_dir.exists() and not force:
        print(f"Embedding model already exists at {local_dir}. Use --force to re-download.")
        return

    print("Downloading embedding model (BAAI/bge-base-en-v1.5)...")
    snapshot_download(
        repo_id="BAAI/bge-base-en-v1.5",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
        resume_download=True
    )
    print("Embedding model downloaded.")


def download_llm_model(force=False):
    """Downloads the LLM model Llama-3.2-3B-Instruct (requires prior login and license acceptance)."""
    local_dir = models_dir / "Llama-3.2-3B-Instruct"

    if local_dir.exists() and not force:
        print(f"LLM model already exists at {local_dir}. Use --force to re-download.")
        return

    print("Downloading LLM model (meta-llama/Llama-3.2-3B-Instruct)...")
    print("Warning: this is a gated model. Make sure you have accepted the license on the model page and are logged in via `hf auth login`.")
    try:
        snapshot_download(
            repo_id="meta-llama/Llama-3.2-3B-Instruct",
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
            ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
            resume_download=True
        )
        print("LLM model downloaded!")
    except Exception as e:
        print(f"Error downloading LLM: {e}")
        print("Check that you are logged in (`hf auth login`) and have accepted the terms on the model page.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Overwrite existing models")
    parser.add_argument("--model", choices=["embedding", "llm", "all"], default="all",
                        help="Which model to download")
    args = parser.parse_args()

    models_dir.mkdir(parents=True, exist_ok=True)

    if args.model in ["embedding", "all"]:
        download_embedding_model(args.force)

    if args.model in ["llm", "all"]:
        download_llm_model(args.force)

    print("\nDone.")