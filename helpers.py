import json
import os
import warnings
from pathlib import Path


def config_prompt(i=-1):
    """Read the latest prompt configuration; select the last entry by default."""
    prompt_file = Path(__file__).resolve().with_name("prompts.json")
    with prompt_file.open(encoding="utf-8") as file:
        prompts = json.load(file)
    selected = prompts[i]
    return selected["prompt"], selected["negative_prompt"]


def configure_runtime(*, proxy=None, endpoint=None, cache_dir=None, offline=None):
    """Configure the process before importing Hugging Face or model libraries."""
    if proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ[key] = proxy
    if endpoint is not None:
        os.environ["HF_ENDPOINT"] = endpoint
    if cache_dir is not None:
        os.environ["HF_HUB_CACHE"] = str(cache_dir)
    if offline is not None:
        os.environ["HF_HUB_OFFLINE"] = "1" if offline else "0"
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", message="IProgress not found")
    warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*")


def configure_library_logging():
    from diffusers.utils import logging as diffusers_logging
    from transformers.utils import logging as transformers_logging

    diffusers_logging.set_verbosity_error()
    transformers_logging.set_verbosity_error()


def configure_inference_backend():
    """Enable TF32 and cuDNN benchmark optimizations for CUDA inference."""
    import torch

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
