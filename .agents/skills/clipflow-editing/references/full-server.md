# When the client exposes the full server

Check the live list first. If project_context is present, stay on the compact surface. If get_capabilities is present instead, the full server exposes individual operations. Match the intended operation below and read only its live schema. Pass fields directly on the full server. Omit the compact action and options wrapper. Do not call an unavailable name.

## Common handoffs

| Compact intent | Full server |
|---|---|
| project_context | get_capabilities |
| inspect_scene overview then detail | prepare_source, look_source, look_shot |
| inspect_music | look_song |
| plan_cut with trial_chapter | plan_song then try_cut on the selected chapter window |
| check_cut | check_cut |
| preview_edit then review_edit | apply_cut then look_final with the original trial paths |
| prepare_audio.compare | separate_audio, mix_audio and listen_audio on matching intervals |
| mix_audio.place | Copy only selected events into a new full mix with corrected offsets. Exclude the comparison bed. |
| explore_motion.compare | Compare normal playback and explicitly mapped render_time_map variants on identical source bounds. |
| export_edit with cut | cut_audio_plan then render_project using the edit and checked mix |

The full server lacks some combined actions. Preserve every check and confirmation. A file path alone does not establish a listening or visual result.

## Action lookup

### inspect_scene

| Compact action | Full operation |
|---|---|
| lines | find_lines |
| streams | select_source_audio |
| speakers | review_speakers |
| reel | review_reel |

### inspect_music

| Compact action | Full operation |
|---|---|
| cues | music_cues |

### design_graphics

| Compact action | Full operation |
|---|---|
| render | render_graphics |
| preview | preview_graphics |
| inspect | inspect_graphics_source |
| revise | rerender_graphics |
| open | open_blender_session |
| step | blender_session_step |
| close | close_blender_session |
| scene | inspect_blender_scene |
| edit | edit_blender_scene |
| fonts | list_fonts |
| measure | measure_text |
| font_preview | preview_fonts |
| text_check | text_preflight |
| text | render_typography |
| catalog | animation_catalog |
| recipe | animation_recipe |
| animate | create_animation |
| import | import_animation |
| animation | inspect_animation |
| check | check_animation |
| change | revise_animation |
| sample | preview_animation |
| compare | review_animation |
| encode | render_animation |
| bake | bake_animation_prefix |

### compose_layers

| Compact action | Full operation |
|---|---|
| add | add_overlay |
| adjust | add_adjustment |
| stack | composite_layers |
| preview | preview_composition |
| inspect | inspect_composition |
| render | render_composition |
| update | update_layer |
| replace | replace_layer_source |
| animate | animate_cut |
| color | analyze_color |
| grade | preview_grade |
| flatten | precompose |
| masks | list_masks |
| mask | inspect_mask |
| sequence | inspect_mask_sequence |
| key | key_mask |
| segment | segment_mask |
| refine | refine_mask |
| combine | combine_masks |
| correct | correct_mask |
| activate | activate_mask |
| preset | apply_effect_preset |
| save_preset | save_effect_preset |
| program | save_effect_program |
| recipes | list_visual_recipes |
| recipe | visual_recipe |
| save_recipe | save_visual_recipe |
| overlays | search_overlays |
| overlay | inspect_overlay |
| measure | measure_overlay |
| sample | preview_overlay |
| import | import_overlay |
| encode | render_overlay |
| search_provider | search_provider_overlays |
| inspect_provider | inspect_provider_overlay |
| import_provider | import_provider_overlay |

### design_sound

| Compact action | Full operation |
|---|---|
| search | rank_sfx |
| browse | search_sfx |
| index | index_sfx |
| compare | audition_sfx |
| recipes | list_sfx_recipes |
| recipe | inspect_sfx_recipe |
| save | save_sfx_recipe |
| apply | apply_sfx_recipe |
| synthesize | synthesize_sfx |
| providers | list_sfx_providers |
| provider | search_provider_sfx |
| openverse | search_openverse_sfx |
| overlay | mix_sfx |

### mix_audio

| Compact action | Full operation |
|---|---|
| render | mix_audio |
| from_cut | cut_audio_plan |
| inspect | inspect_audio_plan |
| gain | revise_audio_gain |
| effect | revise_audio_effect |
| effects | audio_effect_catalog |
| presets | list_audio_presets |
| preset | inspect_audio_preset |
| save | save_audio_preset |
| apply | apply_audio_preset |
| save_dsp | save_audio_dsp |
| dsp | inspect_audio_dsp |
| process | apply_audio_dsp |

### export_edit

| Compact action | Full operation |
|---|---|
| timeline | render_composition |
| project | render_project |
| composition | export_composition |
| animation | export_animation |
| package | package_animation |
| capcut | build_capcut_draft |
| after_effects | build_ae_project |

### review_edit

| Compact action | Full operation |
|---|---|
| listen | listen_audio |
| measure | inspect_audio |
| frames | inspect_frames |

### prepare_audio

| Compact action | Full operation |
|---|---|
| separate | separate_audio |
| align | align_dialogue |
| revise | revise_dialogue |

### explore_motion

| Compact action | Full operation |
|---|---|
| inspect | shot_cues |
| render | render_time_map |
