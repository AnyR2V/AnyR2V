# Example format

Each condition video contains 29 RGB frames at 1280 × 720 and 10 fps. Use the same camera names across conditions, recordings and generated views.

```text
examples/053_dense/
  manifest.json
  conditions/
    appearance/<camera>.mp4
    depth/<camera>.mp4
    layout/<camera>.mp4
  reference_onboard/<camera>.mp4
  reference_output/<camera>.mp4
```

The two scene 056 examples omit `reference_onboard/`. Their manifests use roadside timestamps directly. Scene 053 records both the original camera times and the corrected roadside times.

## Camera order

| Model camera | Rig key |
| --- | --- |
| `front_wide_120fov` | `FW` |
| `cross_right_120fov` | `FR` |
| `rear_right_70fov` | `RR` |
| `rear_tele_30fov` | `RN` |
| `rear_left_70fov` | `RL` |
| `cross_left_120fov` | `FL` |
| `front_tele_30fov` | `FN` |

Each manifest includes the target and seven captions in this order. The checkpoint uses `blur` for appearance, `depth` for depth and `hdmap_bbox` for layout.

The optional [prepared scene](downloads.md#prepared-scene) maps each frame to a roadside scan, four camera images and tracked boxes in `examples/geometry/053/roadside/associations.json`.
