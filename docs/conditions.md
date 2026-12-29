# Constructing target-view conditions

For each of the seven views, the renderer uses the same pose and timestamp for appearance, depth and layout.

## Start with a prepared scene

Activate the [environment](installation.md#environment). Use the [prepared scene](downloads.md#prepared-scene) and [camera request](../examples/requests/053_recording.json) for vehicle 52 in scene 053.

```bash
python -m anyr2v.download scene --from-archives ..
g=examples/geometry/053
python -m anyr2v.conditions render --scene "$g/scene" --rig "$g/rig" \
  --poses "$g/poses.json" --calibration "$g/calibration.json" \
  --request examples/requests/053_recording.json --out prepared/053_recording
python -m anyr2v.infer --check-inputs --data-root prepared --samples 053_recording
```

The renderer writes the videos and manifest to `prepared/053_recording/`. It runs on CPU by default. If you have installed the [recording vehicle example](../README.md#compare-generated-views-with-onboard-recordings), you can compare the rendered inputs with the archived conditions.

```bash
python scripts/compare_conditions.py examples/053_dense prepared/053_recording
```

## Build a scene from a complete sequence

Full reconstruction requires a complete R2V360 sequence. Set `SEQ` to its directory and `SUPPORT` to the dataset’s `support_info` directory.

```text
SEQ/
  road/lidar/merged_pcd/<road_ms>.pcd
  road/cameras/<camera_folder>/cam<id>_<road_ms>.png
  road_labels/interpolation_labels/<road_ms>.json
  car/pcds/main/<vehicle_seconds>.pcd
  car/images/<short_camera_name>/*.jpg
SUPPORT/
  calib.json
  carid.json
  NoEER705_v3/camera/camera_{01..07}_{intrinsics,extrinsics}.yaml
```

The roadside scans are fused ASCII PCDs in roadside coordinates, with x, y and z in metres. Each annotation contains an `object` list with ID, category, box centre, length, width, height and heading in radians. The scans, annotations and four pinhole images share roadside timestamps. Onboard LiDAR scans for calibration require per-point `timestamp` values in seconds. Onboard images provide paired supervision.

```bash
python -m anyr2v.conditions build --sequence "$SEQ" --support "$SUPPORT" \
  --workers 8 --out work/scene
python -m anyr2v.conditions calibrate --sequence "$SEQ" --support "$SUPPORT" \
  --scene work/scene --poses poses.json --out work/calibration.json
```

Supply `poses.json` with the recording vehicle’s LiDAR odometry in roadside coordinates. Each entry contains `timestamp` in vehicle seconds and `world2lidar` with a Rodrigues rotation and a three-element translation in metres. Calibration estimates the clock offset and rigid alignment.

| Stage | Method |
| --- | --- |
| Dynamic objects | Refine object poses and aggregate motion-compensated points across frames. |
| Static scene | Remove moving objects and fuse the remaining points across scans. |
| Appearance | Assign colours from roadside cameras where the points are visible. |
| Camera placement | Place the calibrated rig along the recording vehicle’s trajectory or a selected roadside track. |
| Rendering | Project appearance, depth and object boxes into the seven camera views. |

## Request a different trajectory

For a [recording vehicle](../examples/requests/053_recording.json), set `target.type` to `recording` and supply 29 capture timestamps in milliseconds for each [camera](data_format.md).

For another vehicle, list the tracks in the reconstructed scene.

```bash
python -m anyr2v.conditions tracks --scene work/scene
```

Set `target.type` to `tracked` and use the reported ID and label. Supply 29 increasing `road_times_ms` within the track and seven captions in camera order. See the requests for [vehicle 20](../examples/requests/056_id20.json) and [vehicle 9](../examples/requests/056_id9.json).

For a tracked vehicle, run `render` with the matching scene and rig. Omit `--poses` and `--calibration`. The [scene 056 examples](downloads.md#other-vehicles) use precomputed conditions and require no rendering.

For [supervised training](training.md#prepare-paired-samples), pair the rendered conditions with the recording vehicle’s onboard videos.
