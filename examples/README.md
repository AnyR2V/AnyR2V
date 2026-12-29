# Example data

[Download the examples](../docs/downloads.md) and run the commands from `AnyR2V/`.

| Path | Contents |
| --- | --- |
| `053_dense/` | Vehicle 52 in scene 053. Seven onboard recordings, the input conditions and seven generated videos. |
| `056_id20_seg01/` | Vehicle 20 in scene 056. Input conditions, camera captions, timestamps and seven generated videos. |
| `056_id9_seg01/` | Vehicle 9 in scene 056. Input conditions, camera captions, timestamps and seven generated videos. |
| `056_sync.json` | The 23 shared timestamps and zero-based frame indices for the two SUVs. |
| `requests/053_recording.json` | Camera times and captions for vehicle 52. |
| `requests/056_id20.json`, `requests/056_id9.json` | Vehicle ID, class, roadside times and captions for each SUV. |
| `geometry/053/` | Optional scene geometry, calibration and roadside observations for vehicle 52. |

Both examples include model-ready inputs. Only vehicle 52 has onboard recordings. The [condition renderer](../docs/conditions.md) can also render a request from the corresponding reconstructed scene.
