# Visual looks

Choose what stays recognizable as the image changes. Inspect the face, action and background in `inspect_scene`. Check light and color with `compose_layers.color`. Try a look on the brightest and darkest moments plus the neighboring cut.

| Look | Experiment | Back off when |
| --- | --- | --- |
| Clean / natural | Preserve the existing light. Use `compose_layers.grade` to preview a small correction across a mismatched cut. | The change erases a real shift in time or place. |
| Retro / film / VHS | Let a memory arrive warmer and softer. Compare that grade to a brief `transition:vhs` at the boundary. | Texture hides the expression or suggests an unintended recording. |
| Dreamy / soft | Let bright windows bloom while the eyes stay sharp. Test `bloom` behind a subject isolated with `compose_layers.segment` and `compose_layers.adjust`. | Highlights merge with the silhouette. |
| Noir / monochrome | Separate the face from the wall by brightness before draining color in a grade preview. | The gaze disappears into shadow. |
| Neon / high contrast | Let a sign color the background. Protect skin with a mask and compare a restrained grade against the source. | Every light competes with the subject. |
| [Psychedelic](psychedelic.md) | Bend the room around a steady gaze. Return to stable geometry on recognition. | The viewer loses the focal point. |
| [Glitch / digital](glitch.md) | Interrupt the signal on a missed connection. Restore it on the answer. | The interruption obscures the clue. |
| [Mixed media / collage / double exposure](../../clipflow-shot-emphasis/references/effect-exploration.md#two-images-one-idea) | Place city lights inside a portrait with a mask. Compare Screen and Overlay using a second source in `compose_layers.add`. | The two images tell the same thing or eyes wash out. |

For effects and joins, search `compose_layers.catalog` by visual intent and use returned IDs in `compose_layers.audition` on the actual passage. Check the finished layers with `compose_layers.preview`. See [effect exploration](../../clipflow-shot-emphasis/references/effect-exploration.md) for comparisons.
