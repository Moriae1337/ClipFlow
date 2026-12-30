# Effect and transition controls

- For directional_blur, animate length (0 to 0.5 short sides, default 0.04) and angle_deg (clockwise from +x, default
  0) with scalars or scalar curves.
- For zoom_blur, animate amount (0 to 0.75 radial scale change, default 0.08) and center_x, center_y (0 to 1 from the
  top left, default 0.5 each) with scalars or scalar curves.
- For flash, animate mix from 0 to 1 and set an optional #RRGGBB tint.
- For chromatic_aberration use direct animated amount (-0.25 to 0.25, default 0.01) as a fraction of radius and
  center_x, center_y (0 to 1, default 0.5). Positive samples red toward the center and blue away from it. Green and
  coverage stay in place.
- For track_matte supply noise={kind:"fractal_noise", seed:28} instead of asset_path. No file or
  start offset. Fixed seed, octaves (1–8) and persistence (0–1). Animate scale (short sides), offset_x/y (axis
  fractions), evolution, contrast and brightness with scalar curves. Noise is static unless animated.
- For motion_tile, set mode (mirror, repeat, transparent) and a nested transform.
- Set transition.post to an EffectStack to process the combined frame after cut or over.
- Camera shake accepts an optional uint32 seed for smooth random motion with cycles knot intervals per window. Omit
  seed for periodic motion.
- For camera_shake, use amplitude in short-side fractions, cycles per effect, direction_deg, rotation_deg, cross_ratio
  and decay (0 sustains). To start on a cut beat, use alignment="start" and place the shake in incoming.effects. The
  default edge mode is mirror.
- For transitions set plan.transition_fps equal to fps, zero-based after_clip, duration_frames and optional beat_time
  in original song seconds. Use cut for one visible layer or over for incoming over outgoing. Supply left_tail and
  right_head in output frames or explicitly choose shortage="hold". Inspect effect_review for actual holds and
  preview-relative review_seconds.
- For mode="over", choose blend_mode normal (default), screen, add, multiply, overlay, soft_light, difference, lighten
  or darken.
- For non-normal modes set blend_strength (0 normal to 1 full, scalar or curve) and blend_matrix (bt601 default or
  bt709).
- Optional wipe on over takes kind linear_wipe, radial_wipe, venetian_blinds, iris_wipe, block_dissolve,
  turbulent_noise, gradient_wipe or venetian_grid. Gradient source ramp uses normalized corners TL, TR, BL, BR. Source
  incoming uses its luma with blend_matrix. Venetian grid uses the blinds controls on both axes. See
  clipflow.core.contracts.effects.transition_effects.WIPE_CONTROLS.
- Alternatively use surface on plain over without wipe, matte or light wrap. Choose mosaic_transition (size in short
  sides), card_flip or cube_rotation (perspective 0–1), or page_turn (curl and tilt in axis fractions). Turns support
  axis x or y, reverse and shade.
- For slide use mode push (default), cover, reveal, split_open, split_close or strips (strips count 2–128, default 6).
  Travel left (axis x) or up (y), optionally reverse. Surface and wipe share the optional visible-frame completion
  curve. Reverse flips reveal order. Feather is a fraction of the reveal field. Completion is an optional 0 to 1 curve
  from first to last visible frame. One frame selects incoming. Turbulent noise folds each octave and accepts nested
  noise settings inside a wipe.
- Optional light_wrap on over screens outgoing light onto the incoming alpha edge. Use radius (0–0.25 short sides) and
  intensity (0–4), both animated, and set blend_matrix.
- Optional track_matte on over gates incoming after its effects.
- For files set asset_path to a workspace PNG or video, mode alpha, alpha_inverted, luma or luma_inverted, and
  strength (0 bypass to 1 full, scalar or curve). Video starts at start_frame (default 0), one picture per output
  frame with no looping. PNG holds. Alpha requires decoded transparency. Luma includes alpha. Blend strength does not
  fade in the incoming layer. Animate incoming opacity separately.
