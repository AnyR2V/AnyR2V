# Inference

Complete the [installation](installation.md) and run either of the [examples](../README.md#try-the-examples). The [inference configuration](../configs/inference.json) and sample manifests specify the generation settings.

Each run writes seven camera videos and `run.json` to `outputs/<sample_name>/`. The corresponding archived videos are in `examples/<sample_name>/reference_output/`.

## Recording vehicle

For vehicle 52 in scene 053, compare `outputs/053_dense/` with `examples/053_dense/reference_onboard/` by camera name and frame index. The onboard recordings are used only for comparison.

We [rendered the conditions](conditions.md#start-with-a-prepared-scene) for this clip and verified that they matched the archived inputs.

## Other vehicles

Vehicles 20 and 9 in scene 056 have separate output folders and no onboard recordings. Their clips start at different times. Use the [frame map](../examples/056_sync.json) to align shared timestamps.

We reproduced all 14 archived videos for these two vehicles with the released checkpoint.
