# Training on paired surround-view clips

We fine-tune the control branch and freeze the base network. Training requires paired sequences and a scene split file beyond the supplied examples.

## Prepare paired samples

Activate the [environment](installation.md#environment). For each training clip, [render the conditions](conditions.md) for the recording vehicle, then export its seven rectified videos using the same `SEQ` and `SUPPORT`. Replace `prepared/my_recording_clip` with the rendered sample directory.

```bash
python -m anyr2v.conditions.supervision --sample prepared/my_recording_clip \
  --sequence "$SEQ" --rig "$SUPPORT/NoEER705_v3/camera"
```

Match camera names and frames across all streams using the [example format](data_format.md).

## Declare the split

Create `train_index.json` with disjoint scene lists and sample paths relative to the index. Replace the example IDs with your three-digit scene IDs.

```json
{
  "splits": {
    "train": ["train-example"],
    "validation": ["validation-example"],
    "test": ["test-example"]
  },
  "train_samples": ["prepared/my_recording_clip"]
}
```

## Run

Fetch the tokenizer and text encoder, then initialize training from the pretrained multiview checkpoint.

```bash
python -m anyr2v.fetch_models
export ANYR2V_INIT_CHECKPOINT="$(LOGURU_LEVEL=ERROR python -c 'from cosmos_transfer2._src.imaginaire.utils.checkpoint_db import get_checkpoint_by_uuid; print(get_checkpoint_by_uuid("4ecc66e9-df19-4aed-9802-0d11e057287a").path)')"
export ANYR2V_TRAIN_INDEX="$PWD/train_index.json"
export IMAGINAIRE_OUTPUT_ROOT="$PWD/training_runs"
bash scripts/train.sh --dry-run
bash scripts/train.sh
```

The dry run checks the index and configuration. Training uses eight GPUs, one seven-view clip per batch, four gradient-accumulation steps and a peak learning rate of 3 × 10⁻⁵.
