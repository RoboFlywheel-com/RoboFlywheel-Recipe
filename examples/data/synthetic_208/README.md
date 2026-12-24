# Synthetic 208-Episode collection

These are generated test assets, not recordings from a real robot or a third-party dataset. They contain no private inputs, credentials or external download dependencies.

| Source | Episodes | Frames | Action/state dimensions | Cameras |
| --- | ---: | ---: | --- | --- |
| `source_a` | 206 | 2060 | 2 / 2 | `observation.image` |
| `source_b` | 2 | 20 | 7 / 8 | `observation.images.cam_high`, `observation.images.cam_wrist` |

Each Episode has ten frames at 30 fps, synthetic numerical values and a tiny generated MPEG-4 stream. The collection is LeRobot v2.1 and totals 208 Episodes / 2080 frames. The raw assets comprise 424 files / 806116 bytes.

The assets were produced using Recipe's existing `tests.collection_fixtures.load_test_collection` generator, with directory names changed to `source_a` and `source_b`. That function is provenance information; running the public example does not import test code or generate fixtures. The generated assets are distributed under this repository's Apache-2.0 license.

Use [the basic example](../../config/README.md) for commands and artifact checks. Keep source files read only; runtime publication and scratch belong in the chosen output directory.
