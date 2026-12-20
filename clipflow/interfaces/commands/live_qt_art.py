"""Vector illustrations for the settings panel, one small scene per setting (120x60 units)."""

# Each shape is SVG path data with fill/stroke, or a text label positioned by its top-left corner.
ART = {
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
    'CLIPFLOW_SFX_CONFIG': [
        {'d': 'M18,24 h12 l14,-12 v36 l-14,-12 h-12 z', 'fill': '#68E09F'},
        {'d': 'M52,20 q8,10 0,20 M60,14 q14,16 0,32 M68,8 q20,22 0,44', 'stroke': '#9FCBFA', 'width': 2.0},
        {'text': 'local  online', 'x': 78.0, 'y': 26.0, 'size': 6.0, 'color': '#A6B0B4'},
    ],
    'CLIPFLOW_PREVIEW_VIDEO': [
        {'d': 'M10,10 h46 v40 h-46 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M14,14 h4 v4 h-4 z M14,42 h4 v4 h-4 z M48,14 h4 v4 h-4 z M48,42 h4 v4 h-4 z', 'fill': '#464D50'},
        {'d': 'M28,22 l12,8 l-12,8 z', 'fill': '#68E09F'},
        {'d': 'M64,10 h46 v40 h-46 z', 'fill': '#1B2023', 'stroke': '#FFC172'},
        {'d': 'M82,22 l12,8 l-12,8 z', 'fill': '#FFC172'},
        {'d': 'M58,30 h4', 'stroke': '#A6B0B4', 'width': 1.5},
    ],
    'CLIPFLOW_SAM_CACHE': [
        {'d': 'M22,14 h40 v36 h-40 z', 'fill': '#1B2023', 'stroke': '#464D50'},
        {'d': 'M30,8 h40 v36 h-40 z', 'fill': '#1B2023', 'stroke': '#68E09F'},
        {'d': 'M44,20 a6,6 0 1 0 12,0 a6,6 0 1 0 -12,0 M38,44 q12,-22 24,0 z', 'fill': '#68E09F'},
        {'d': 'M80,30 l8,8 l18,-20', 'stroke': '#68E09F', 'width': 3.0},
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
