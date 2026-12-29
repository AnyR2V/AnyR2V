# Runtime provenance

AnyR2V uses a vendored runtime based on [NVIDIA Cosmos-Transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5), together with the multi-view and multi-control modifications used by the research implementation.

## Dependencies

See the [lock file](../uv.lock) for pinned dependencies and the [tested environment](environment_versions.json) for runtime versions.

## Model components

`python -m anyr2v.fetch_models` downloads the following components from Hugging Face using the revisions in `checkpoint_db.py`.

| Component | Resource / revision |
|---|---|
| Wan tokenizer | `nvidia/Cosmos-Predict2.5-2B`, `6787e176dce74a101d922174a95dba29fa5f0c55`, `tokenizer.pth` |
| Text encoder/tokenizer | `nvidia/Cosmos-Reason1-7B`, `3210bec0495fdc7a8d3dbb8d58da5711eab4b423` |

The source retains NVIDIA and third-party notices. See [licenses](licenses.md) for source, model and data terms.
