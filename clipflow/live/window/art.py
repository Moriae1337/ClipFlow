"""Vector illustrations for the settings panel, one small scene per setting or feature (120x60 units)."""

# Each shape is SVG path data with fill/stroke, or a text label positioned by its top-left corner.
ART: dict[str, list[dict]] = {
    'CLIPFLOW_DATA_DIR': [
        {'d': 'M12,12 h32 l6,7 h58 v33 h-96 z', 'fill': '#22292C', 'stroke': '#68E09F'},
        {'d': 'M26,28 h18 v14 h-18 z M51,28 h18 v14 h-18 z M76,28 h18 v14 h-18 z', 'fill': '#3A4448'},
        {'text': 'models  cache  library', 'x': 24.0, 'y': 44.0, 'size': 5.0, 'color': '#A6B0B4'},
    ],
    'CLIPFLOW_LIBRARY_DIR': [
        {'d': 'M8,14 h104 v32 h-104 z', 'fill': '#1B2023'},
        {'d': 'M12,16 h4 v3 h-4 z M24,16 h4 v3 h-4 z M36,16 h4 v3 h-4 z M48,16 h4 v3 h-4 z M60,16 h4 v3 h-4 z M72,16 h4 v3 h-4 z M84,16 h4 v3 h-4 z M96,16 h4 v3 h-4 z M12,41 h4 v3 h-4 z M24,41 h4 v3 h-4 z M36,41 h4 v3 h-4 z M48,41 h4 v3 h-4 z M60,41 h4 v3 h-4 z M72,41 h4 v3 h-4 z M84,41 h4 v3 h-4 z M96,41 h4 v3 h-4 z', 'fill': '#464D50'},
        {'d': 'M14,22 h26 v16 h-26 z', 'fill': '#9FCBFA'},
        {'d': 'M46,22 h26 v16 h-26 z', 'fill': '#68E09F'},
        {'d': 'M78,22 h26 v16 h-26 z', 'fill': '#FFC172'},
        {'d': 'M84,30 l6,6 l10,-12', 'stroke': '#0C0D0F', 'width': 2.5},
    ],
    'CLIPFLOW_CACHE_DIR': [
        {'d': 'M66,4 L38,34 h17 l-6,22 l30,-32 h-17 z', 'fill': '#FFC172'},
        {'d': 'M14,30 h16 M18,22 h12 M18,38 h12 M90,30 h16 M90,22 h12 M90,38 h12', 'stroke': '#464D50', 'width': 2.0},
    ],
    'CLIPFLOW_MODELS_DIR': [
        {'d': 'M42,12 h36 v36 h-36 z', 'fill': '#22292C', 'stroke': '#68E09F'},
        {'d': 'M48,6 v6 M56,6 v6 M64,6 v6 M72,6 v6 M48,48 v6 M56,48 v6 M64,48 v6 M72,48 v6 M36,18 h6 M36,26 h6 M36,34 h6 M36,42 h6 M78,18 h6 M78,26 h6 M78,34 h6 M78,42 h6', 'stroke': '#68E09F', 'width': 1.5},
        {'text': 'AI', 'x': 52.0, 'y': 21.0, 'size': 13.0, 'color': '#68E09F'},
    ],
    'CLIPFLOW_CLAP_DIR': [
        {'d': 'M6,30 l6,-8 l6,16 l6,-24 l6,30 l6,-18 l6,8 l6,-6 l6,4 l6,-2', 'stroke': '#68E09F', 'width': 2.0},
        {'d': 'M76,26 a13,13 0 1 0 26,0 a13,13 0 1 0 -26,0', 'stroke': '#FFC172', 'width': 2.5},
        {'d': 'M99,36 l12,12', 'stroke': '#FFC172', 'width': 3.5},
        {'text': '"punch"', 'x': 8.0, 'y': 46.0, 'size': 7.0, 'color': '#A6B0B4'},
    ],
    'CLIPFLOW_SAM_DIR': [
        {'d': 'M8,6 h104 v48 h-104 z', 'fill': '#1B2023'},
        {'d': 'M14,48 l14,-18 l10,10 l12,-16 l14,24 z', 'fill': '#2C3438'},
        {'d': 'M52,20 a8,8 0 1 0 16,0 a8,8 0 1 0 -16,0 M44,54 q16,-30 32,0 z', 'fill': '#68E09F'},
        {'d': 'M49,20 a11,11 0 1 0 22,0 a11,11 0 1 0 -22,0 M40,54 q20,-36 40,0', 'stroke': '#FFC172', 'width': 1.2, 'dash': True},
    ],
    'CLIPFLOW_BANDIT_DIR': [
        {'d': 'M8,14 l5,-5 l5,10 l5,-8 l5,6 l5,-4 l5,6 l5,-7 l5,5 l5,-3 l5,3', 'stroke': '#9FCBFA', 'width': 2.0},
        {'d': 'M8,32 q6,-8 12,0 t12,0 t12,0 t12,0 t12,0', 'stroke': '#68E09F', 'width': 2.0},
        {'d': 'M8,48 h10 l3,-8 l3,14 l3,-6 h20 l3,-10 l3,12 h10', 'stroke': '#FFC172', 'width': 2.0},
        {'text': 'voice', 'x': 82.0, 'y': 8.0, 'size': 7.0, 'color': '#9FCBFA'},
        {'text': 'music', 'x': 82.0, 'y': 26.0, 'size': 7.0, 'color': '#68E09F'},
        {'text': 'effects', 'x': 82.0, 'y': 43.0, 'size': 7.0, 'color': '#FFC172'},
    ],
    'CLIPFLOW_VFI_DIR': [
        {'d': 'M8,10 h30 v40 h-30 z M82,10 h30 v40 h-30 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M45,10 h30 v40 h-30 z', 'fill': '#1B2023', 'stroke': '#68E09F', 'dash': True},
        {'d': 'M17,40 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0 M91,20 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0', 'fill': '#9FCBFA'},
        {'d': 'M54,30 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0', 'fill': '#68E09F'},
        {'text': 'new', 'x': 52.0, 'y': 51.0, 'size': 6.0, 'color': '#68E09F'},
    ],
    'CLIPFLOW_BLENDER_EXE': [
        {'d': 'M14,46 l18,-30 h60 l-18,30 z', 'fill': '#1D2326', 'stroke': '#464D50'},
        {'d': 'M30,48 l14,-24 h20 l-14,24 z', 'fill': '#68E09F'},
        {'text': 'TITLE', 'x': 52.0, 'y': 24.0, 'size': 11.0, 'color': '#FFC172'},
        {'d': 'M56,54 l14,-24 h20 l-14,24 z', 'fill': '#9FCBFA'},
    ],
    'CLIPFLOW_NODE_EXE': [
        {'d': 'M60,6 l22,12 v24 l-22,12 l-22,-12 v-24 z', 'fill': '#1B2023', 'stroke': '#68E09F', 'width': 2.0},
        {'text': 'JS', 'x': 51.0, 'y': 21.0, 'size': 13.0, 'color': '#68E09F'},
    ],
    'CLIPFLOW_HYPERFRAMES_CLI': [
        {'d': 'M10,22 h18 M6,30 h22 M12,38 h16', 'stroke': '#464D50', 'width': 2.0},
        {'text': 'Aa', 'x': 36.0, 'y': 8.0, 'size': 34.0, 'color': '#FFC172'},
        {'d': 'M92,14 l8,8 M96,40 l10,-4', 'stroke': '#68E09F', 'width': 2.0},
    ],
    'CLIPFLOW_PROJECT_DIR': [
        {'d': 'M10,16 h16 l5,6 h25 v26 h-46 z', 'fill': '#1B2023', 'stroke': '#68E09F', 'width': 2.0},
        {'d': 'M64,32 h12 M71,27 l5,5 l-5,5', 'stroke': '#A6B0B4', 'width': 2.0},
        {'d': 'M84,16 h10 l4,5 h16 v27 h-30 z', 'fill': '#1B2023', 'stroke': '#464D50', 'width': 2.0},
    ],
    # Features without a setting of their own use their feature id.
    'whisper': [
        {'d': 'M8,20 v20 M14,12 v36 M20,22 v16 M26,8 v44 M32,18 v24 M38,24 v12', 'stroke': '#68E09F', 'width': 2.5},
        {'d': 'M48,30 h10 M54,26 l4,4 l-4,4', 'stroke': '#464D50', 'width': 2.0},
        {'d': 'M66,12 h46 v36 h-46 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M71,20 h24 M71,30 h36 M71,40 h16', 'stroke': '#A6B0B4', 'width': 2.5},
    ],
    'demucs': [
        {'d': 'M6,30 l4,-10 l4,18 l4,-26 l4,34 l4,-24 l4,16 l4,-8', 'stroke': '#A6B0B4', 'width': 2.0},
        {'d': 'M42,30 q8,0 12,-13 M42,30 q8,0 12,13', 'stroke': '#464D50', 'width': 2.0},
        {'d': 'M60,17 l4,-6 l4,12 l4,-14 l4,14 l4,-8 l4,2', 'stroke': '#68E09F', 'width': 2.5},
        {'d': 'M60,43 h4 l3,-4 l3,8 l3,-6 l3,3 h8', 'stroke': '#464D50', 'width': 2.0},
        {'text': 'voice', 'x': 90.0, 'y': 13.0, 'size': 7.0, 'color': '#68E09F'},
        {'text': 'rest', 'x': 90.0, 'y': 39.0, 'size': 7.0, 'color': '#A6B0B4'},
    ],
    'film': [
        {'d': 'M8,8 h104 v44 h-104 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M22,42 Q60,-6 98,42', 'stroke': '#464D50', 'width': 1.5, 'dash': True},
        {'d': 'M16,42 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0 M92,42 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0', 'fill': '#9FCBFA'},
        {'d': 'M35,25 a5,5 0 1 0 10,0 a5,5 0 1 0 -10,0 M55,18 a5,5 0 1 0 10,0 a5,5 0 1 0 -10,0'
              ' M75,25 a5,5 0 1 0 10,0 a5,5 0 1 0 -10,0', 'fill': '#68E09F'},
    ],
    'upscale_anime': [
        {'d': 'M8,20 h24 v24 h-24 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M13,34 q7,-9 14,0 q-7,6 -14,0 z', 'stroke': '#A6B0B4', 'width': 1.0},
        {'d': 'M38,32 h12 M46,28 l4,4 l-4,4', 'stroke': '#464D50', 'width': 2.0},
        {'d': 'M58,4 h54 v52 h-54 z', 'fill': '#1B2023', 'stroke': '#68E09F'},
        {'d': 'M64,34 q21,-26 42,0 q-21,16 -42,0 z', 'fill': '#E6E9EA', 'stroke': '#68E09F', 'width': 2.0},
        {'d': 'M76,31 a9,11 0 1 0 18,0 a9,11 0 1 0 -18,0', 'fill': '#9FCBFA'},
        {'d': 'M81,32 a4,6 0 1 0 8,0 a4,6 0 1 0 -8,0', 'fill': '#0C0D0F'},
        {'d': 'M86,25 a2.5,2.5 0 1 0 5,0 a2.5,2.5 0 1 0 -5,0', 'fill': '#FFFFFF'},
        {'d': 'M64,20 q21,-16 42,0', 'stroke': '#68E09F', 'width': 2.0},
    ],
    'upscale_general': [
        {'d': 'M8,20 h24 v24 h-24 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M9,43 v-6 h4 v-4 h4 v-4 h4 v4 h4 v4 h6 v6 z', 'fill': '#3A4448'},
        {'d': 'M38,32 h12 M46,28 l4,4 l-4,4', 'stroke': '#464D50', 'width': 2.0},
        {'d': 'M58,4 h54 v52 h-54 z', 'fill': '#1B2023', 'stroke': '#68E09F'},
        {'d': 'M94,16 a5,5 0 1 0 10,0 a5,5 0 1 0 -10,0', 'fill': '#FFC172'},
        {'d': 'M59,55 l19,-32 l13,20 l7,-9 l13,21 z', 'fill': '#3A4448'},
        {'d': 'M78,23 l-6,10 l5,-2 l3,4 l5,-1 z', 'fill': '#E6E9EA'},
    ],
    'upscale_realbasicvsr': [
        {'d': 'M8,8 h104 v44 h-104 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M14,14 h10 v10 h-10 z M34,14 h10 v10 h-10 z M24,24 h10 v10 h-10 z M44,24 h10 v10 h-10 z'
              ' M14,34 h10 v10 h-10 z M34,34 h10 v10 h-10 z', 'fill': '#3A4448'},
        {'d': 'M24,14 h10 v10 h-10 z M44,34 h10 v10 h-10 z', 'fill': '#464D50'},
        {'d': 'M60,4 v52', 'stroke': '#FFC172', 'width': 2.0},
        {'d': 'M67,42 q10,-28 20,-10 t19,-14', 'stroke': '#68E09F', 'width': 2.5},
    ],
    'semantic': [
        {'d': 'M8,8 h30 v18 h-30 z M44,8 h30 v18 h-30 z M8,34 h30 v18 h-30 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M44,34 h30 v18 h-30 z', 'fill': '#22292C', 'stroke': '#68E09F', 'width': 2.0},
        {'d': 'M49,46 l7,-8 l5,5 l3,-3 l6,6', 'stroke': '#68E09F', 'width': 1.5},
        {'d': 'M82,26 a10,10 0 1 0 20,0 a10,10 0 1 0 -20,0', 'stroke': '#FFC172', 'width': 2.5},
        {'d': 'M99,34 l11,11', 'stroke': '#FFC172', 'width': 3.5},
        {'text': '"rain"', 'x': 81.0, 'y': 6.0, 'size': 6.0, 'color': '#A6B0B4'},
    ],
    'openverse': [
        {'d': 'M10,30 a22,22 0 1 0 44,0 a22,22 0 1 0 -44,0 M10,30 h44 M22,30 a10,22 0 1 0 20,0 a10,22 0 1 0 -20,0',
         'stroke': '#9FCBFA', 'width': 1.8},
        {'d': 'M62,30 h12 M70,26 l4,4 l-4,4', 'stroke': '#464D50', 'width': 2.0},
        {'d': 'M92,42 v-28 l16,-4 v28', 'stroke': '#68E09F', 'width': 2.5},
        {'d': 'M82,43 a5,4 0 1 0 10,0 a5,4 0 1 0 -10,0 M98,39 a5,4 0 1 0 10,0 a5,4 0 1 0 -10,0', 'fill': '#68E09F'},
    ],
}


def svg(key: str) -> bytes:
    """Render one illustration as an SVG document."""
    parts = []
    for shape in ART.get(key, []):
        if "text" in shape:
            size = shape['size']
            parts.append(
                f'<text x="{shape["x"]}" y="{shape["y"] + size * 0.85}" font-size="{size}" '
                f'font-family="Cascadia Mono, Consolas, Menlo, monospace" fill="{shape["color"]}">{shape["text"]}</text>'
            )
            continue
        attrs = [f'd="{shape["d"]}"', f'fill="{shape.get("fill", "none")}"']
        if "stroke" in shape:
            attrs += [f'stroke="{shape["stroke"]}"', f'stroke-width="{shape.get("width", 1.5)}"',
                      'stroke-linejoin="round"', 'stroke-linecap="round"']
        if shape.get("dash"):
            attrs.append(f'stroke-dasharray="{3 * shape.get("width", 1.5)} {2 * shape.get("width", 1.5)}"')
        parts.append(f'<path {" ".join(attrs)}/>')
    body = "".join(parts).replace('&', '&amp;')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 60">{body}</svg>'.encode()
