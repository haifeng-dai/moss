import json
import os
import warnings
from pathlib import Path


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


def load_tokenizer(local_files_only=False):
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer

    snapshot = Path(
        snapshot_download(
            "OpenMOSS-Team/MOSS-Image-SFT",
            allow_patterns=["tokenizer/*", "text_encoder/config.json"],
            local_files_only=local_files_only,
        )
    )
    config = AutoConfig.from_pretrained(
        str(snapshot / "text_encoder"), local_files_only=local_files_only
    )
    return AutoTokenizer.from_pretrained(
        str(snapshot / "tokenizer"), config=config, local_files_only=local_files_only
    )


def load_text_encoder(dtype, local_files_only=False):
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        "OpenMOSS-Team/MOSS-Image-SFT",
        subfolder="text_encoder",
        dtype=dtype,
        local_files_only=local_files_only,
    ).eval()


def load_generation_components(dtype, local_files_only=False):
    import torch
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

    from pipeline import MOSSImageScheduler, MOSSImageTransformer

    scheduler = MOSSImageScheduler.from_pretrained(
        "OpenMOSS-Team/MOSS-Image-SFT",
        subfolder="scheduler",
        local_files_only=local_files_only,
    )
    transformer = MOSSImageTransformer.from_pretrained(
        "OpenMOSS-Team/MOSS-Image-SFT",
        subfolder="transformer",
        torch_dtype=dtype,
        local_files_only=local_files_only,
    ).eval()
    vae = AutoencoderKLFlux2.from_pretrained(
        "OpenMOSS-Team/MOSS-Image-SFT",
        subfolder="vae",
        torch_dtype=torch.float32,
        local_files_only=local_files_only,
    ).eval()
    return scheduler, transformer, vae


def build_pipeline(scheduler, transformer, vae, tokenizer=None, text_encoder=None):
    from pipeline import MOSSImagePipeline

    return MOSSImagePipeline(
        scheduler=scheduler,
        transformer=transformer,
        vae=vae,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
    )


def load_lora(transformer, scale, dtype, local_files_only=False):
    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, inject_adapter_in_model, set_peft_model_state_dict
    from peft.tuners.lora.layer import LoraLayer
    from safetensors.torch import load_file

    config_path = hf_hub_download(
        repo_id="axiomofmind/Moss-image-nsfw-uncensored-lora",
        filename="adapter_config.json",
        local_files_only=local_files_only,
    )
    weights_path = hf_hub_download(
        repo_id="axiomofmind/Moss-image-nsfw-uncensored-lora",
        filename="pytorch_lora_weights.safetensors",
        local_files_only=local_files_only,
    )
    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    inject_adapter_in_model(
        LoraConfig(
            r=config["r"],
            lora_alpha=config["lora_alpha"],
            target_modules=config["target_modules"],
        ),
        transformer,
    )
    state = {
        key.removeprefix("transformer."): value
        for key, value in load_file(weights_path, device="cpu").items()
    }
    _, unexpected = set_peft_model_state_dict(transformer, state)
    if unexpected:
        raise RuntimeError(f"Unexpected LoRA tensors: {unexpected[:5]}")

    for layer in transformer.modules():
        if isinstance(layer, LoraLayer):
            layer.set_scale("default", scale)
            layer.to(dtype=dtype)
    return transformer
