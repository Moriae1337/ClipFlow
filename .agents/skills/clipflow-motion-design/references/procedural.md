# Procedural motion

Decide what the field describes. A trail follows prior motion, a wake
diverges from an obstacle, and a cloud catching light can change brightness
without a change in direction. Give the viewer a stable reference for scale
and direction. Reduce density behind the focal shape if it loses its edge.

## Keep the scene revisitable

- Derive positions from local time and stable particle identities for
  analytic motion. Sample birth properties from a reproducible seed.
  Keep palette variation independent of trajectory randomness.
- For collisions or accumulated forces, integrate from a known initial state
  at a fixed simulation step or restore a compatible cached state and replay.
  Invalidate caches after geometry, seed or timing changes. Store a bake
  with its source settings when direct seeking would be too expensive.
- Evaluate trails and feedback from known history. Clearing a canvas while
  relying on the previous draw can make a random seek lose the trail.
  Sequential playback alone will miss this defect.
- During a requested full freeze, stop every contributing clock, including
  noise, camera, reflections and secondary emitters. A text-only hold can
  leave the environment moving.

## Check the boundaries

Render the same times in forward and shuffled order. Compare equal settings
and alpha before attributing differences to simulation. Check births,
loop seams, cuts, mattes and the tails of glows. For explicit safe margins
account for the entire sprite footprint. If a hard crop would reveal the
boundary, fade or redirect the field before it reaches the edge.

For slow previews, profile a representative dense interval. Try cached
sprites or reduced preview resolution. Check final density, occlusion,
motion blur and fine detail again at delivery resolution.
