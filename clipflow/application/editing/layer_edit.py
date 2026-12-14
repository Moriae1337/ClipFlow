"""Edit visual layers independently of workspace storage."""

from clipflow.contracts.composition import Composition
from clipflow.contracts.layer import VisualLayer


def replace_layer_source(
    scene: Composition,
    layer_id: str,
    source_id: str,
) -> Composition:
    """Replace one file-backed source without mutating the scene.

    :raises ValueError: If the target is missing, reserved or virtual.
    """
    if layer_id == "base":
        raise ValueError("Cannot replace the base layer")

    def replace(
        layers: tuple[VisualLayer, ...],
    ) -> tuple[VisualLayer, ...] | None:
        for index, layer in enumerate(layers):
            if layer.id == layer_id:
                if layer.children or layer.adjustment:
                    raise ValueError("Virtual layers have no file source")

                updated = VisualLayer.model_validate({**layer.model_dump(), "source_id": source_id})
            elif layer.children:
                children = replace(layer.children)
                if children is None:
                    continue
                updated = layer.model_copy(update={"children": children})
            else:
                continue

            return (*layers[:index], updated, *layers[index + 1 :])

        return None

    layers = replace(scene.layers)
    if layers is None:
        raise ValueError(f"Unknown layer ID: {layer_id}")

    return scene.model_copy(update={"layers": layers})
