"""
Script for downloading project models.
- Embeddings: BAAI/bge-base-en-v1.5 (full folder)
- LLM: Qwen3-4B-Instruct-2507-GGUF (single Q4_K_M file from Unsloth)
- Reranker: BAAI/bge-reranker-v2-m3 (full folder)
"""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

# Project root (assuming this script is in the scripts/ directory)
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def download_embedding_model(force: bool = False):
    """Downloads the embedding model BAAI/bge-base-en-v1.5 to models/bge-base-en-v1.5."""
    local_dir = MODELS_DIR / "bge-base-en-v1.5"
    if local_dir.exists() and not force:
        print(f"[embedding] Already exists: {local_dir}. Use --force to re-download.")
        return

    print("[embedding] Downloading BAAI/bge-base-en-v1.5...")
    snapshot_download(
        repo_id="BAAI/bge-base-en-v1.5",
        local_dir=str(local_dir),
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
    )
    print(f"[embedding] Done: {local_dir}")


def download_llm_gguf(force: bool = False):
    """Downloads the default Qwen3-4B-Instruct-2507 Q4_K_M file to models/."""
    gguf_filename = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    local_file = MODELS_DIR / gguf_filename

    if local_file.exists() and not force:
        print(f"[LLM] Already exists: {local_file}. Use --force to re-download.")
        return

    print("[LLM] Downloading unsloth/Qwen3-4B-Instruct-2507-GGUF (Q4_K_M, ~2.50 GB)...")
    downloaded_path = hf_hub_download(
        repo_id="unsloth/Qwen3-4B-Instruct-2507-GGUF",
        filename=gguf_filename,
        local_dir=str(MODELS_DIR),
        force_download=force,
    )
    print(f"[LLM] Done: {downloaded_path}")


def download_reranker(force: bool = False):
    """Downloads the reranker BAAI/bge-reranker-v2-m3 to models/bge-reranker-v2-m3."""
    local_dir = MODELS_DIR / "bge-reranker-v2-m3"
    if local_dir.exists() and not force:
        print(f"[reranker] Already exists: {local_dir}. Use --force to re-download.")
        return

    print("[reranker] Downloading BAAI/bge-reranker-v2-m3 (~2.2 GB)...")
    snapshot_download(
        repo_id="BAAI/bge-reranker-v2-m3",
        local_dir=str(local_dir),
        ignore_patterns=["*.onnx", "*.openvino*", "*.eval_results/*"],
    )
    print(f"[reranker] Done: {local_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-download even if files exist")
    parser.add_argument(
        "--model",
        choices=["embedding", "llm", "reranker", "all"],
        default="all",
        help="Which model to download",
    )
    args = parser.parse_args()

    if args.model in ("embedding", "all"):
        download_embedding_model(args.force)
    if args.model in ("llm", "all"):
        download_llm_gguf(args.force)
    if args.model in ("reranker", "all"):
        download_reranker(args.force)

    print("\nAll requested models processed.")
