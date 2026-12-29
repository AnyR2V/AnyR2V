<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wordmark-dark.png">
    <img src="assets/wordmark.png" width="280" alt="AnyR2V">
  </picture>
</p>

<p align="center">
  <strong>Beyond Vehicle-Centric Data<br>Scaling Autonomous Driving through Roadside-to-Vehicle Generation</strong>
</p>

<p align="center">
  <a href="#video"><img src="assets/film.png" width="138" alt="Video"></a>&nbsp;
  <a href="docs/downloads.md"><img src="assets/data.png" width="138" alt="Data"></a>&nbsp;
  <a href="docs/downloads.md#model-weights"><img src="assets/weights.png" width="138" alt="Weights"></a>&nbsp;
  <a href="#try-the-examples"><img src="assets/guide.png" width="138" alt="Reproduce"></a>
</p>

<a name="video"></a>

https://github.com/user-attachments/assets/21b8bb01-bba8-4acb-8490-1f702b287196

<p align="center">
  <em>The centre shows four roadside camera views and fused LiDAR observations.<br>
  The side panels show generated onboard views for the highlighted vehicles.</em><br>
  <a href="https://github.com/AnyR2V/AnyR2V/raw/refs/heads/main/assets/AnyR2V.mp4" title="Download the original 4K video">Watch in 4K</a>
</p>

**AnyR2V** generates seven synchronized camera views along a vehicle’s trajectory using roadside cameras and LiDAR.

## Try the examples

| Example | Archives | Contents |
| --- | --- | --- |
| [Recording vehicle](docs/downloads.md#recording-vehicle) | `053_dense.zip` | Conditions, generated views and onboard recordings |
| [Other vehicles](docs/downloads.md#other-vehicles) | `056_id20_seg01.zip`<br>`056_id9_seg01.zip` | Conditions and generated views |
| [Prepared scene](docs/downloads.md#prepared-scene) | `053_scene.zip` | Optional geometry, calibration and roadside observations |

Place the [example archives](docs/downloads.md) and both [weight files](docs/downloads.md#model-weights) next to `AnyR2V/`. Follow the [installation guide](docs/installation.md), then run either example from `AnyR2V/`.

### Compare generated views with onboard recordings

Compare the seven generated views for vehicle 52 in scene 053 with the corresponding recordings.

```bash
python -m anyr2v.download clip --from-archives ..
bash scripts/infer.sh --samples 053_dense
```

### Generate views along other vehicles’ trajectories

Generate views for vehicles 20 and 9 in scene 056 without using onboard recordings from either vehicle.

```bash
python -m anyr2v.download tracked --from-archives ..
bash scripts/infer.sh --samples 056_id20_seg01 056_id9_seg01
```

## Documentation

[Condition construction](docs/conditions.md) · [Training](docs/training.md) · [Inference](docs/inference.md) · [Data format](docs/data_format.md)

[Citation](CITATION.cff) · [Licenses](docs/licenses.md)
