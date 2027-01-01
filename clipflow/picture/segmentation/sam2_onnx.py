"""Run SAM 2.1 segmentation and tracking from exported ONNX graphs, without PyTorch or the `sam2` package."""

from collections.abc import Iterator
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from clipflow.core.onnx_runtime import OnnxModel

GRAPHS = ("image_encoder", "mask_decoder", "memory_encoder", "memory_attention")
CONSTANTS = "constants.npz"
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
_STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]
_MEMORIES = 7
_POINTERS = 16
_NO_OBJECT = -1024.0
_Features = tuple[np.ndarray, np.ndarray, np.ndarray]
_Memory = tuple[np.ndarray, np.ndarray]  # Tokens of a frame with its mask, and the pointer to the object.


def complete(folder: Path) -> bool:
    """Whether the folder holds every file of one exported model."""
    return all((folder / name).is_file() for name in (*(f"{graph}.onnx" for graph in GRAPHS), CONSTANTS))


def _sine(positions: np.ndarray) -> np.ndarray:
    """Encode pointer ages in the 256 channels expected by memory attention."""
    half = 128
    scale = 10000.0 ** (2 * (np.arange(half, dtype=np.float32) // 2) / half)
    angles = positions[:, None] / scale
    return np.concatenate([np.sin(angles), np.cos(angles)], -1).astype(np.float32)


class SamOnnx:
    """The four graphs and the learned constants that connect them."""

    def __init__(self, folder: Path) -> None:
        self.graphs = {name: OnnxModel(folder / f"{name}.onnx") for name in GRAPHS}
        with np.load(folder / CONSTANTS, allow_pickle=False) as saved:
            self.values = {name: saved[name] for name in saved.files}
        self.size = int(self.values["image_size"])

    def run(self, graph: str, **inputs: np.ndarray) -> list[np.ndarray]:
        """Run one graph by name."""
        return self.graphs[graph].run(inputs)

    def encode(self, rgb: np.ndarray) -> _Features:
        """Compute image features, finest first, from a normalized `size`×`size` RGB image in 0..1."""
        image = (rgb.astype(np.float32).transpose(2, 0, 1) - _MEAN) / _STD
        fine, middle, coarse = self.run("image_encoder", img=image[None])
        return fine, middle, coarse

    def without_memory(self, coarse: np.ndarray) -> np.ndarray:
        """Mark the features of a picture that has no earlier frames."""
        return coarse + self.values["no_mem_embed"].reshape(1, -1, 1, 1)

    def decode(
        self, features: np.ndarray, fine: np.ndarray, middle: np.ndarray, points: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None, mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Predict four masks: the single answer first, then three alternatives.

        Args:
            points: N×2 positions in model pixels. Labels 2 and 3 mark the corners of a box.
            mask: Optional coarse mask prompt at a quarter of the model size.

        Returns:
            Mask logits, predicted IoU, object pointers (4×256) and the score of the object being visible.
        """
        if points is None:
            points, labels = np.zeros((1, 2), np.float32), np.full(1, -1)
        quarter = self.size // 4
        prompt = np.zeros((1, 1, quarter, quarter), np.float32) if mask is None else mask
        masks, quality, pointers, score = self.run(
            "mask_decoder", features=features, f0=fine, f1=middle, points=points[None].astype(np.float32),
            labels=np.asarray(labels, np.float32)[None], mask=prompt,
            has_mask=np.array([mask is not None], np.float32))
        return masks[0], quality[0], pointers[0], float(score.ravel()[0])


def _resize(logits: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)


def _fit(image: Image.Image, size: int) -> Image.Image:
    """Resize to a square with the antialiased filter that SAM was given in training."""
    return image.resize((size, size), Image.Resampling.BILINEAR)


class ImagePredictor:
    """Segment one image with the calls that `SamSegmenter` makes on SAM's own image predictor."""

    def __init__(self, model: SamOnnx) -> None:
        self.model = model
        self.reset_predictor()

    def reset_predictor(self) -> None:
        """Forget the current image."""
        self._features: Optional[_Features] = None
        self._size = 0, 0  # Height and width.

    def set_image(self, rgb: np.ndarray) -> None:
        """Compute the features of an RGB uint8 image once for every following prediction."""
        size = self.model.size
        image = np.asarray(_fit(Image.fromarray(rgb), size)) / np.float32(255)
        fine, middle, coarse = self.model.encode(image)
        self._features = self.model.without_memory(coarse), fine, middle
        self._size = rgb.shape[0], rgb.shape[1]

    def predict(
        self, *, box: np.ndarray, point_coords: Optional[np.ndarray] = None, point_labels: Optional[np.ndarray] = None,
        multimask_output: bool,
    ) -> _Features:
        """Return boolean masks at image size, their predicted IoU and the logits.

        Args:
            point_labels: 1 for a point on the object and 0 for one outside it.
            multimask_output: Return three alternatives instead of the single answer.
        """
        if self._features is None:
            raise RuntimeError("Set an image before asking for its masks.")
        height, width = self._size
        points = np.asarray(box, np.float32).reshape(2, 2)
        labels = np.array([2, 3])
        if point_coords is not None:
            points = np.concatenate([points, point_coords])
            labels = np.concatenate([labels, point_labels])
        scale = np.array([self.model.size / width, self.model.size / height], np.float32)
        coarse, fine, middle = self._features
        masks, quality, _, _ = self.model.decode(coarse, fine, middle, points * scale, labels)
        chosen = slice(1, None) if multimask_output else slice(0, 1)
        logits = masks[chosen]
        return np.stack([_resize(mask, width, height) > 0 for mask in logits]), quality[chosen], logits


class VideoTracker:
    """Follow one object through a shot with SAM's memory of recent frames."""

    def __init__(self, model: SamOnnx) -> None:
        self.model = model

    def _load(self, path: Path) -> tuple[np.ndarray, tuple[int, int]]:
        """Read one frame at model size and its original height and width."""
        with Image.open(path) as image:
            size = self.model.size
            return np.asarray(image.convert("RGB").resize((size, size))) / np.float32(255), (image.height, image.width)

    def _remember(self, coarse: np.ndarray, logits: np.ndarray, visible: bool) -> np.ndarray:
        """Encode the frame with its mask into 64-channel memory tokens."""
        values = self.model.values
        chance = 1 / (1 + np.exp(-logits.clip(-40, 40)))
        mask = (chance * values["sigmoid_scale"] + values["sigmoid_bias"]).astype(np.float32)
        memory = self.model.run("memory_encoder", pix_feat=coarse, mask_for_mem=mask[None, None])[0]
        tokens = memory.reshape(1, 64, -1).transpose(2, 0, 1)
        return tokens if visible else tokens + values["no_obj_embed_spatial"].reshape(1, 1, 64)

    def _start(self, features: _Features, seed: np.ndarray) -> _Memory:
        """Remember the user's mask and ask the decoder which object it marks."""
        fine, middle, coarse = features
        size, values = self.model.size, self.model.values
        mask = (np.asarray(_fit(Image.fromarray(seed.astype(np.float32)), size)) >= 0.5).astype(np.float32)
        quarter = size // 4
        blocks = mask.reshape(quarter, 4, quarter, 4)
        prompt = np.einsum("iajb,ab->ij", blocks, values["mask_downsample_weight"].reshape(4, 4))
        prompt = (prompt + values["mask_downsample_bias"].ravel()[0]).astype(np.float32)
        pointers = self.model.decode(coarse, fine, middle, mask=prompt[None, None])
        visible, shown = bool(mask.any()), pointers[3] > 0
        empty = values["no_obj_ptr"].reshape(256)
        pointer = pointers[2][0] if shown and visible else empty
        return self._remember(coarse, mask * 20 - 10, visible), pointer

    def _attend(self, coarse: np.ndarray, seed_index: int, seed_memory: _Memory, recent: dict[int, _Memory], index: int,
                count: int, step: int) -> np.ndarray:
        """Combine the frame with the seed, up to six recent memories and up to sixteen object pointers."""
        values = self.model.values
        place, when = values["maskmem_pos_enc"], values["maskmem_tpos_enc"].reshape(_MEMORIES, 1, 1, 64)
        memory, position = [seed_memory[0]], [place + when[_MEMORIES - 1]]
        for age in range(_MEMORIES - 1, 0, -1):
            if index - age * step in recent:
                memory.append(recent[index - age * step][0])
                position.append(place + when[age - 1])
        limit = min(count, _POINTERS)
        ages, pointers = [abs(index - seed_index)], [seed_memory[1]]
        for age in range(1, limit):
            if index - age * step in recent:
                ages.append(age)
                pointers.append(recent[index - age * step][1])
        order = _sine(np.array(ages, np.float32) / max(1, limit - 1))
        order = order @ values["obj_ptr_tpos_weight"].T + values["obj_ptr_tpos_bias"]
        tokens = np.stack(pointers).reshape(-1, 1, 64)
        memory.append(tokens)
        position.append(np.repeat(order[:, None], 4, axis=0))
        return self.model.run(
            "memory_attention", curr=coarse.reshape(1, 256, -1).transpose(2, 0, 1), curr_pos=values["vision_pos_enc_2"],
            memory=np.concatenate(memory).astype(np.float32), memory_pos=np.concatenate(position).astype(np.float32),
            num_obj_ptr_tokens=np.array(len(tokens), np.int64))[0]

    def propagate(self, frames: list[Path], seed: np.ndarray, order: range) -> Iterator[tuple[int, np.ndarray]]:
        """Yield frame indices and uint8 masks along `order`, whose first frame is the seed."""
        height, width = seed.shape
        recent: dict[int, _Memory] = {}
        start = None
        for index in order:
            image, shape = self._load(frames[index])
            if shape != seed.shape:
                raise ValueError("Initial mask must match the shot resolution.")
            fine, middle, coarse = self.model.encode(image)
            if start is None:
                start = self._start((fine, middle, coarse), seed)
                yield index, seed.astype(np.uint8) * 255
                continue
            features = self._attend(coarse, order.start, start, recent, index, len(frames), order.step)
            masks, quality, pointers, score = self.model.decode(features, fine, middle)
            best, visible = 1 + int(np.argmax(quality[1:])), score > 0
            logits = masks[best] if visible else np.full_like(masks[best], _NO_OBJECT)
            pointer = pointers[best] if visible else self.model.values["no_obj_ptr"].reshape(256)
            large = _resize(logits, self.model.size, self.model.size)
            recent[index] = self._remember(coarse, large, visible), pointer
            recent.pop(index - _POINTERS * order.step, None)
            yield index, (_resize(logits, width, height) > 0).astype(np.uint8) * 255
