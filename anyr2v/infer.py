# SPDX-License-Identifier: Apache-2.0
"""Generate seven-camera videos from precomputed or newly rendered AnyR2V conditions."""
import argparse
from contextlib import nullcontext
import gc
import importlib
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/inference.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/AnyR2V-EMA")
    parser.add_argument("--data-root", type=Path, default=ROOT / "examples")
    parser.add_argument("--samples", nargs="+", default=["053_dense"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Decode and validate inputs without loading the model",
    )
    return parser.parse_args()


def load_model(checkpoint, world_size, process_group):
    import torch
    from torch.distributed.checkpoint import FileSystemReader
    from cosmos_transfer2._src.imaginaire.lazy_config import instantiate
    from cosmos_transfer2._src.imaginaire.utils.config_helper import override
    from cosmos_transfer2._src.predict2.checkpointer.dcp import (
        DefaultLoadPlanner,
        ModelWrapper,
        dcp_load_state_dict,
    )

    module = importlib.import_module(
        "cosmos_transfer2._src.transfer2_multiview.configs.vid2vid_transfer.config"
    )
    config = override(module.make_config(), ["--", "experiment=anyr2v_inference"])
    config.model.config.ema.enabled = False
    config.model.config.fsdp_shard_size = world_size
    config.validate()
    config.freeze()
    model = instantiate(config.model).cuda()
    model.on_train_start()
    model.net.enable_context_parallel(process_group)
    wrapper = ModelWrapper(model, load_ema_to_reg=True)
    state = wrapper.state_dict()
    dcp_load_state_dict(
        state,
        FileSystemReader(str(checkpoint / "model")),
        DefaultLoadPlanner(allow_partial_load=False),
    )
    wrapper.load_state_dict(state)
    model.eval()
    return model


def generate(model, batch, settings):
    import torch
    from cosmos_transfer2._src.predict2.models.video2world_model import NUM_CONDITIONAL_FRAMES_KEY

    integer_images = {
        "video",
        "control_input_blur",
        "control_input_depth",
        "control_input_hdmap_bbox",
    }
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            batch[key] = value.cuda() if key in integer_images else value.to(**model.tensor_kwargs)
    with torch.no_grad():
        model.inplace_compute_text_embeddings_online(batch)
        _, latent, _ = model.get_data_and_condition(batch)
        batch[NUM_CONDITIONAL_FRAMES_KEY] = 0
        batch["control_weight"] = settings["control_weight"]
        samples = model.generate_samples_from_batch(
            batch,
            guidance=settings["guidance"],
            state_shape=latent.shape[1:],
            n_sample=latent.shape[0],
            num_steps=settings["num_steps"],
            seed=settings["noise_seed"],
            is_negative_prompt=False,
        )
        return model.decode(samples)


def main():
    args = parse_args()
    settings = json.loads(args.config.read_text())
    from anyr2v.data import CAMERAS, load_sample, read_manifest

    sample_dirs = []
    for sample in args.samples:
        if Path(sample).name != sample:
            raise ValueError("Sample identifiers must be directory names, not paths")
        sample_dirs.append(args.data_root / sample)
    if args.check_inputs:
        for sample_dir in sample_dirs:
            batch = load_sample(sample_dir)
            print(f"OK {sample_dir.name}: 3 conditions x 7 cameras x 29 frames, 1280x720")
            del batch
        return
    if not (args.checkpoint / "model/.metadata").is_file():
        raise FileNotFoundError(f"Missing released EMA checkpoint: {args.checkpoint}")
    os.environ.setdefault("NVTE_FUSED_ATTN", "0")
    import torch
    import torch.distributed as dist
    from megatron.core import parallel_state
    from cosmos_transfer2._src.imaginaire.visualize.video import save_img_or_video

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != settings["context_parallel_size"]:
        raise RuntimeError(
            f"This release is validated with {settings['context_parallel_size']} GPUs; use scripts/infer.sh"
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.manual_seed(settings["initialization_seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dist.init_process_group(backend="nccl")
    parallel_state.initialize_model_parallel(context_parallel_size=world_size)
    rank = dist.get_rank()
    started = time.perf_counter()
    try:
        model = load_model(args.checkpoint, world_size, parallel_state.get_context_parallel_group())
        if rank == 0:
            print(f"Model loaded in {time.perf_counter()-started:.1f} seconds", flush=True)
        for sample_dir in sample_dirs:
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            seed = read_manifest(sample_dir).get("pre_encoding_seed")
            scope = (
                torch.random.fork_rng(devices=[torch.cuda.current_device()])
                if seed is not None
                else nullcontext()
            )
            with scope:
                if seed is not None:
                    torch.random.default_generator.manual_seed(seed)
                    torch.cuda.manual_seed(seed)
                batch = load_sample(sample_dir)
                generated = generate(model, batch, settings)
            dist.barrier()
            if rank == 0:
                output = args.output_dir / sample_dir.name
                output.mkdir(parents=True, exist_ok=True)
                for index, camera in enumerate(CAMERAS):
                    video = generated[0, :, index * 29 : (index + 1) * 29]
                    video = ((video.float() + 1) / 2).clamp(0, 1)
                    save_img_or_video(video, str(output / camera), fps=settings["fps"])
                report = dict(
                    sample_id=sample_dir.name,
                    checkpoint=args.checkpoint.name,
                    settings=settings,
                    pre_encoding_seed=seed,
                    elapsed_seconds=time.perf_counter() - started,
                    rank0_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                )
                (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
                print(
                    f"Completed {sample_dir.name}: {report['elapsed_seconds']:.1f} seconds",
                    flush=True,
                )
            del generated, batch
            gc.collect()
            torch.cuda.empty_cache()
            dist.barrier()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
