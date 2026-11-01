"""Export persisted visual evidence and descriptions as a standalone local page."""

import base64
import html
from pathlib import Path

from clipflow.catalog.cache import read_evidence_image


def export_description_review(
    snapshot,
    records,
    catalog_root,
    output_path,
    *,
    title="Source descriptions",
    note="Sampled still images; not continuous action verification.",
    overwrite=True,
):
    """Render supplied records and verified images without invoking a model."""
    sections = []
    shots = {s["shot_id"]: s for s in snapshot["shots"]}
    for record in records:
        shot = shots[record["key"][0]]
        candidate = shot["candidate"]
        image = read_evidence_image(catalog_root, record["evidence"])
        picture = (
            '<img alt="Sampled chronological scene evidence" src="data:image/jpeg;base64,'
            + base64.b64encode(image).decode("ascii")
            + '">'
            if image is not None
            else '<p class="error">Evidence image is missing or corrupt.</p>'
        )
        description = record["description"] or {}
        fields = []
        for key, value in description.items():
            if key == "visual_checks" and isinstance(value, list):
                rendered = (
                    "<ul>"
                    + "".join(
                        f"<li><strong>{html.escape(str(check['verdict']))}</strong>: "
                        f"{html.escape(str(check['query']))}<br>{html.escape(str(check['reason']))}</li>"
                        for check in value
                    )
                    + "</ul>"
                )
            else:
                rendered = html.escape(str(value))
            fields.append(f"<dt>{html.escape(key)}</dt><dd>{rendered}</dd>")
        text = "".join(fields)
        error = f'<p class="error">{html.escape(record["error"])}</p>' if record["error"] else ""
        sections.append(
            f"<section><h2>{candidate['source_start']:.3f}–{candidate['source_end']:.3f} s</h2>"
            f"<p>Status: {html.escape(record['status'])} · recipe {record['key'][1][:12]}</p>"
            f'<div class="pair">{picture}<div><dl>{text}</dl>{error}</div></div></section>'
        )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        f"<title>{html.escape(title)}</title><style>"
        "body{font:16px system-ui;background:#14181f;color:#e8edf5;margin:32px;max-width:1400px}"
        "section{border-top:1px solid #435064;padding:20px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}"
        "img{max-width:100%;height:auto}dt{font-weight:bold;color:#a8c8ff}dd{margin:4px 0 16px}.error{color:#ffb4b4}"
        "@media(max-width:800px){.pair{grid-template-columns:1fr}}</style>"
        f"<h1>{html.escape(title)}</h1><p>{html.escape(note)}</p>" + "".join(sections) + "</html>"
    )
    with output.open("w" if overwrite else "x", encoding="utf-8") as destination:
        destination.write(document)
    return output
