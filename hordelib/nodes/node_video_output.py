"""Horde video output node: encode an RGBA frame batch as animated WebP in memory.

Mirrors :class:`hordelib.nodes.node_image_output.HordeImageOutput`: the node is an output
node that returns the encoded bytes through the bridge's ``imagedata`` ui-entry contract
instead of writing a file. The worker can upload those bytes unchanged and run safety
checks on sampled keyframes decoded from the same blob.
"""

from loguru import logger
from PIL import Image

from hordelib.execution.results import ANIMATED_WEBP_TYPE, UI_ENTRY_DATA_KEY, UI_ENTRY_TYPE_KEY, encode_animated_webp


def _frame_to_pil(image) -> Image.Image:
    """Convert one ComfyUI IMAGE frame (HWC float 0-1) to a PIL image, preserving alpha."""
    import numpy as np

    array = 255.0 * image.cpu().numpy()
    pixels = np.clip(array, 0, 255).astype(np.uint8)
    if pixels.ndim != 3:
        raise ValueError(f"Expected an HWC image frame, got shape {pixels.shape}")
    if pixels.shape[-1] == 4:
        return Image.fromarray(pixels, mode="RGBA")
    if pixels.shape[-1] == 3:
        return Image.fromarray(pixels, mode="RGB")
    if pixels.shape[-1] == 1:
        return Image.fromarray(pixels[:, :, 0], mode="L")
    raise ValueError(f"Unsupported channel count {pixels.shape[-1]} in video frame")


class HordeVideoOutput:
    """Encode a frame batch as animated WebP and return the raw bytes to the horde worker."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("FLOAT", {"default": 16.0, "min": 0.01, "max": 1000.0, "step": 0.01}),
            },
            "optional": {
                "lossless": ("BOOLEAN", {"default": True}),
                "quality": ("INT", {"default": 80, "min": 0, "max": 100}),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "get_video"
    OUTPUT_NODE = True
    CATEGORY = "video"

    def get_video(self, images, fps=16.0, lossless=True, quality=80):
        frame_count = len(images)
        logger.info("video.generating_output: frame_count={}, fps={}", frame_count, fps)
        frames = [_frame_to_pil(image) for image in images]
        encoded = encode_animated_webp(frames, fps=float(fps), lossless=bool(lossless), quality=int(quality))
        logger.info("video.output_complete: bytes={}", encoded.getbuffer().nbytes)
        return {
            "ui": {
                "images": [
                    {
                        UI_ENTRY_DATA_KEY: encoded,
                        UI_ENTRY_TYPE_KEY: ANIMATED_WEBP_TYPE,
                    },
                ],
            },
        }


NODE_CLASS_MAPPINGS = {"HordeVideoOutput": HordeVideoOutput}
