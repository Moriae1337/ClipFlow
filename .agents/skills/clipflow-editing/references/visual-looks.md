# Visual looks

Choose what stays recognizable as the image changes. Inspect the face, action and background in `inspect_scene`. Check light and color with `compose_layers.color`. Try a look on the brightest and darkest moments plus the neighboring cut.

| Look | Experiment | If the look competes with the shot |
| --- | --- | --- |
| Clean / natural | Preserve the existing light. Use `compose_layers.grade` to preview a small correction across a mismatched cut. | Match exposure locally and preserve the change of light between places. |
| Retro / film / VHS | Let a memory arrive warmer and softer. Compare that grade to a brief `transition:vhs` at the boundary. | Move noisy texture to the edges or confine tracking errors to the join. |
| Dreamy / soft | Let bright windows bloom while the eyes stay sharp. Test `bloom` behind a subject isolated with `compose_layers.segment` and `compose_layers.adjust`. | Pull bloom away from the outline and keep the windows luminous. |
| Noir / monochrome | Separate the face from the wall by brightness before draining color in a grade preview. | Lift the eyes locally while keeping deep blacks in the room. |
| Neon / high contrast | Let a sign color the background. Protect skin with a mask and compare a restrained grade against the source. | Keep the strongest hue near the subject and dim rival signs. |
| [Psychedelic](psychedelic.md) | Bend the room around a steady gaze. Return to stable geometry on recognition. | Center the distortion on the gaze and increase displacement toward the edges. |
| [Glitch / digital](glitch.md) | Interrupt the signal on a missed connection. Restore it on the answer. | Shift the strongest tear just after the clue becomes legible. |
| [Mixed media / collage / double exposure](../../clipflow-shot-emphasis/references/effect-exploration.md#two-images-one-idea) | Place city lights inside a portrait with a mask. Compare Screen and Overlay using a second source in `compose_layers.add`. | Shift the reflection into the shadows or feather it around the eyes. |

For effects and joins, search `compose_layers.catalog` by visual intent and use returned IDs in `compose_layers.audition` on the actual passage. Check the finished layers with `compose_layers.preview`. See [effect exploration](../../clipflow-shot-emphasis/references/effect-exploration.md) for comparisons.
