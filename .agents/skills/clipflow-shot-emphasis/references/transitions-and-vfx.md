# Test transitions and effects on the cut

Match exposure and color across shots that share light, then shape the intended mood. Inspect with compose_layers.color. Preview a short range with compose_layers.grade on tagged SDR footage. Apply the chosen grade through compose_layers.adjust. Check dark detail, highlights and faces in context.

Compare a straight cut with a transition motivated by shared motion, occlusion or changing light. Use design_graphics.catalog for built-in transition IDs and compose_layers.recipe to fit frames and zero-based after_clip. Verify both clips have enough real frames for the overlap. Set transition_fps to the render rate, put the fitted transition into the EditPlan and test via explore_motion.render. Check holds and timing warnings. If the approach or reaction vanishes, shorten it or return to the cut.

For local effects use compose_layers.adjust with a layer_id, start_frame, duration_frames and either video or the latest composition. Inside effects.effects try one treatment at a time. Tune these illustrative values to the actual frame rate, contrast and movement.

- For a contact, start camera_shake at the contact and let it decay. Try {"kind":"camera_shake","amplitude":0.006,"cycles":1.5,"decay":2.0}. Amplitude is a fraction of the shorter side. Check edge reflections and facial detail.
- For a distracted gaze, test {"kind":"vignette","params":{"intensity":0.16,"feather":0.85}}. Follow the subject through the frame. A stationary dark edge can bury a moving face.
- For changing light, animate flash via mix, for example {"kind":"flash","mix":{"keys":[{"at":0,"value":0},{"at":0.35,"value":0.06},{"at":0.8,"value":0},{"at":1,"value":0}]}}. Keep the pulse subtle and avoid rapid repeated flashes. Leave existing exposure changes alone if they already carry the event.

Use [Blender](../../clipflow-motion-design/references/blender.md) for actual depth, occlusion or changing perspective and [HyperFrames](../../clipflow-motion-design/references/hyperframes.md) for timed typography and layouts. Respect scene approvals. Place approved rendered assets separately. Preview the latest composition and use export_edit.timeline for the layered version. Check the final soundtrack.
