"""Load the official Krea 2 Turbo Diffusers pipeline."""

MODEL_ID = "krea/Krea-2-Turbo"


def load_pipeline(dtype, *, local_files_only=False, gpu_id=0):
    """Load the official model and enable CUDA model-level CPU offloading."""
    from diffusers import Krea2Pipeline

    pipe = Krea2Pipeline.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        local_files_only=local_files_only,
    )
    pipe.enable_model_cpu_offload(gpu_id=gpu_id)
    return pipe


V4_VERSION_ID = 3373630
V4_FILENAME = "Pornmaster_krea2_Turbo_int8_convrot_v4.safetensors"
V4_SHA256 = "5428d68bfd4768355b12d98ea1b9b413f319bf60d6b5c2d35064a03637d0b8e0"


def download_v4(model_dir=None, *, token=None):
    """Download and verify the V4 INT8 ConvRot transformer using a Civitai API token."""
    import hashlib
    import os
    from pathlib import Path

    import requests
    from tqdm import tqdm

    directory = Path(model_dir) if model_dir is not None else Path(__file__).resolve().parent.parent / "models" / "krea2"
    destination = directory / V4_FILENAME

    def verify(path):
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == V4_SHA256

    if destination.exists():
        if not verify(destination):
            raise ValueError(f"SHA-256 mismatch for {destination}; check or remove the existing file.")
        return destination

    token = token or os.environ.get("CIVITAI_API_TOKEN")
    token_file = Path(__file__).resolve().parent.parent / ".civitai_token"
    if not token and token_file.is_file():
        token = token_file.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError("Set CIVITAI_API_TOKEN or place a token in .civitai_token before downloading.")
    headers = {"Authorization": f"Bearer {token}"}
    with requests.get(
        f"https://civitai.red/api/v1/model-versions/{V4_VERSION_ID}",
        headers=headers,
        timeout=(15, 60),
    ) as response:
        response.raise_for_status()
        metadata = response.json()
    matches = [item for item in metadata.get("files", []) if item.get("name") == V4_FILENAME]
    if len(matches) != 1 or not isinstance(matches[0].get("id"), int):
        raise ValueError(f"Could not uniquely identify {V4_FILENAME} in Civitai metadata.")

    directory.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with requests.get(
            f"https://civitai.red/api/download/models/{V4_VERSION_ID}",
            params={"fileId": matches[0]["id"]},
            headers=headers,
            stream=True,
            timeout=(15, 120),
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0)) or None
            with partial.open("wb") as file, tqdm(total=total, unit="B", unit_scale=True, desc=V4_FILENAME) as bar:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        file.write(chunk)
                        bar.update(len(chunk))
        if not verify(partial):
            raise ValueError("Downloaded file failed SHA-256 verification.")
        partial.replace(destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return destination


def load_v4_pipeline(model_path, dtype, *, local_files_only=False, gpu_id=0):
    """Load Comfy-quantized V4 weights using Diffusers and Comfy-Kitchen."""
    try:
        from diffusers import ComfyQuantizationConfig, Krea2Pipeline, Krea2Transformer2DModel
    except ImportError as exc:
        raise ImportError(
            "INT8 ConvRot requires a Diffusers version with ComfyQuantizationConfig "
            "and comfy-kitchen>=0.2.41. See the Diffusers Comfy quantization documentation."
        ) from exc

    transformer = Krea2Transformer2DModel.from_single_file(
        str(model_path), config=MODEL_ID, subfolder="transformer",
        dtype=dtype, local_files_only=local_files_only,
        quantization_config=ComfyQuantizationConfig(compute_dtype=dtype),
    )
    pipe = Krea2Pipeline.from_pretrained(
        MODEL_ID, transformer=transformer, dtype=dtype,
        local_files_only=local_files_only,
    )
    pipe.enable_model_cpu_offload(gpu_id=gpu_id)
    return pipe
