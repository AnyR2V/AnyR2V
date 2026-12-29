"""Report the installed software and GPU configuration before inference."""

import importlib
import importlib.metadata
import json
import platform
import shutil
import sys


def main():
    result = {"python": platform.python_version(), "system": platform.platform(), "packages": {}}
    for name in (
        "torch",
        "torchvision",
        "transformers",
        "flash-attn",
        "transformer-engine",
        "decord",
        "megatron-core",
    ):
        result["packages"][name] = importlib.metadata.version(name)
    import torch

    result["cuda_runtime"] = torch.version.cuda
    result["gpus"] = [
        {
            "name": torch.cuda.get_device_name(i),
            "memory_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 2),
        }
        for i in range(torch.cuda.device_count())
    ]
    for module in ("flash_attn", "transformer_engine.pytorch", "decord", "megatron.core", "apex"):
        importlib.import_module(module)
    result["ffmpeg"] = shutil.which("ffmpeg")
    print(json.dumps(result, indent=2))
    errors = []
    if sys.version_info[:2] != (3, 10):
        errors.append("Python 3.10 is required by the tested lock file.")
    if torch.__version__ != "2.7.1+cu128":
        errors.append("Expected PyTorch 2.7.1+cu128.")
    if len(result["gpus"]) != 8:
        errors.append("Expose exactly eight GPUs for the release configuration.")
    if any(gpu["memory_gib"] < 79 for gpu in result["gpus"]):
        errors.append("The validated GPUs have 80GB memory each.")
    if not result["ffmpeg"]:
        errors.append("Install the ffmpeg executable.")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Environment checks passed.")


if __name__ == "__main__":
    main()
