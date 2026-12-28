"""Typed pipeline-run results and the modality-agnostic output-entry collection.

After a run, ComfyUI's ``PromptExecutor`` exposes ``success``, ``status_messages`` and
``history_result`` (``{"outputs": {node_title: ui_dict}, "meta": ...}``). This module turns
those attributes into a :class:`PipelineRunResult` and flattens the per-node ui dicts into
the bridge's wire-shaped artifact entries.

Collection is keyed by the output node, not by artifact type: every list-valued key of a
node's ui dict is walked (``"images"`` today, ``"audio"`` or others later), so a new output
modality needs a new output node but no change to this collection path. Entries must carry
an in-memory ``BytesIO`` under :data:`UI_ENTRY_DATA_KEY`, or an unencoded PIL image under
:data:`UI_ENTRY_IMAGE_KEY` typed :data:`UNENCODED_IMAGE_TYPE`, the contract hordelib output nodes
implement (see ``hordelib/nodes/node_image_output.py``).

This module must remain importable before ``hordelib.initialise()``: it never imports ComfyUI.
"""

import io
import typing

from loguru import logger
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from pydantic import BaseModel, ConfigDict

from hordelib.execution.comfy_events import ExecutionErrorEvent

UI_ENTRY_DATA_KEY: typing.Final[str] = "imagedata"
"""The ui-entry key carrying the artifact bytes (a ``BytesIO``).

Historical name from the image-only era; audio/video output nodes reuse it for their encoded
bytes so the whole wire path stays modality-agnostic.
"""

UI_ENTRY_TYPE_KEY: typing.Final[str] = "type"
"""The ui-entry key naming the encoded format (e.g. ``"PNG"``)."""

UI_ENTRY_SOURCE_NODE_KEY: typing.Final[str] = "source_node"
"""The key collection adds to each entry, carrying the producing node's graph title."""

UI_ENTRY_IMAGE_KEY: typing.Final[str] = "pil_image"
"""The ui-entry key carrying an unencoded ``PIL.Image.Image`` in place of encoded bytes."""

UNENCODED_IMAGE_TYPE: typing.Final[str] = "PIL"
"""The :data:`UI_ENTRY_TYPE_KEY` value of an unencoded image entry."""

_EXPECTED_UI_ENTRY_KEYS: typing.Final[frozenset[str]] = frozenset({UI_ENTRY_DATA_KEY, UI_ENTRY_TYPE_KEY})
_EXPECTED_UNENCODED_ENTRY_KEYS: typing.Final[frozenset[str]] = frozenset({UI_ENTRY_IMAGE_KEY, UI_ENTRY_TYPE_KEY})


PNG_COMPRESS_LEVEL: typing.Final[int] = 4
"""The zlib level of every PNG hordelib encodes; level 4 trades a little size for much faster encodes."""


def encode_image_png(image: Image.Image, pnginfo: PngInfo | None = None) -> io.BytesIO:
    """Encode an image as PNG, rewound to the start, with the settings every hordelib PNG uses."""
    byte_stream = io.BytesIO()
    image.save(byte_stream, format="PNG", pnginfo=pnginfo, compress_level=PNG_COMPRESS_LEVEL)
    byte_stream.seek(0)
    return byte_stream


ANIMATED_WEBP_TYPE: typing.Final[str] = "WEBP"
"""The :data:`UI_ENTRY_TYPE_KEY` value of an animated WebP video entry."""

ANIMATED_WEBP_MIME_TYPE: typing.Final[str] = "image/webp"
"""The mime type of hordelib's v1 video output."""

ANIMATED_WEBP_OUTPUT_FORMAT: typing.Final[str] = "animated_webp"
"""The ``output_format`` label carried on :class:`ResultingVideoReturn`."""


def encode_animated_webp(
    frames: typing.Sequence[Image.Image],
    *,
    fps: float,
    lossless: bool = True,
    quality: int = 80,
) -> io.BytesIO:
    """Encode a frame sequence as animated WebP, rewound to the start.

    Args:
        frames: RGB or RGBA frames in playback order. At least one frame is required.
        fps: Playback rate; converted to per-frame duration in milliseconds.
        lossless: When True, encode lossless WebP (the Wan alpha workflow default).
        quality: Lossy quality 0-100, used when ``lossless`` is False.

    Returns:
        io.BytesIO: The encoded animation.

    Raises:
        ValueError: If ``frames`` is empty or ``fps`` is not positive.
    """
    if not frames:
        raise ValueError("Animated WebP encoding needs at least one frame")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")

    duration_ms = max(1, round(1000.0 / fps))
    prepared = [frame.convert("RGBA") for frame in frames]
    byte_stream = io.BytesIO()
    save_kwargs: dict[str, typing.Any] = {
        "format": "WEBP",
        "save_all": True,
        "append_images": prepared[1:],
        "duration": duration_ms,
        "loop": 0,
        "lossless": lossless,
    }
    if not lossless:
        save_kwargs["quality"] = quality
    prepared[0].save(byte_stream, **save_kwargs)
    byte_stream.seek(0)
    return byte_stream


def inspect_animated_webp(raw_bytes: bytes) -> tuple[int, float | None]:
    """Return ``(frame_count, fps)`` for an animated WebP blob.

    ``fps`` is derived from the first frame's duration when the container records one;
    otherwise it is ``None`` and the caller should keep the requested payload fps.
    """
    with Image.open(io.BytesIO(raw_bytes)) as image:
        frame_count = int(getattr(image, "n_frames", 1) or 1)
        image.seek(0)
        image.load()
        duration = image.info.get("duration")
        fps: float | None = None
        if isinstance(duration, (int, float)) and duration > 0:
            fps = 1000.0 / float(duration)
        return frame_count, fps


def sample_video_keyframes(raw_bytes: bytes) -> list[Image.Image]:
    """Decode first, middle, and last frames of an animated WebP as independent PIL images.

    Duplicate indices collapse (a one-frame clip yields a single keyframe). Frames are copied
    so the caller can use them after the decoder is closed.
    """
    keyframes: list[Image.Image] = []
    with Image.open(io.BytesIO(raw_bytes)) as image:
        frame_count = int(getattr(image, "n_frames", 1) or 1)
        indices = sorted({0, frame_count // 2, frame_count - 1})
        for index in indices:
            image.seek(index)
            keyframes.append(image.convert("RGBA").copy())
    return keyframes


def is_unencoded_image_entry(entry: dict[str, typing.Any]) -> bool:
    """Whether a ui entry carries an unencoded PIL image rather than encoded bytes."""
    return entry.get(UI_ENTRY_TYPE_KEY) == UNENCODED_IMAGE_TYPE and isinstance(
        entry.get(UI_ENTRY_IMAGE_KEY),
        Image.Image,
    )


class PipelineRunResult(BaseModel):
    """Represents the outcome of one executed pipeline graph.

    ``entries`` holds the wire-shaped artifact dicts
    (``{"imagedata": BytesIO, "type": "PNG", "source_node": <node title>}``) consumed by
    :meth:`hordelib.execution.in_process.InProcessComfyBackend._to_artifacts` and, through the
    compatibility surface, by direct ``run_pipeline`` callers.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    success: bool
    entries: list[dict[str, typing.Any]] = []
    error: ExecutionErrorEvent | None = None

    @property
    def produced_nodes(self) -> set[str]:
        """The set of node titles that produced at least one collected entry."""
        return {
            entry[UI_ENTRY_SOURCE_NODE_KEY]
            for entry in self.entries
            if isinstance(entry.get(UI_ENTRY_SOURCE_NODE_KEY), str)
        }


def collect_output_entries(history_outputs: dict[str, typing.Any]) -> list[dict[str, typing.Any]]:
    """Flatten the executor's per-node ui outputs into tagged artifact entries.

    Walks every list-valued key of every node's ui dict and keeps the entries that satisfy
    the bridge's artifact contract (a ``BytesIO`` under :data:`UI_ENTRY_DATA_KEY`). Malformed
    entries are logged and skipped rather than failing the run; the declared-output check in
    ``run_pipeline`` is what turns a missing artifact into a hard error.

    Args:
        history_outputs: The ``history_result["outputs"]`` mapping of node title to ui dict.

    Returns:
        list[dict[str, typing.Any]]: Wire-shaped entries, each tagged with its source node,
        in node-then-list order.
    """
    entries: list[dict[str, typing.Any]] = []
    for node_title, ui_dict in history_outputs.items():
        if not isinstance(ui_dict, dict):
            logger.warning(
                "Output node produced a non-dict ui payload; skipping",
                source_node=node_title,
                payload_type=type(ui_dict).__name__,
            )
            continue
        for ui_key, ui_value in ui_dict.items():
            if not isinstance(ui_value, list):
                continue
            for raw_entry in ui_value:
                if not isinstance(raw_entry, dict):
                    logger.error(
                        "Received non dict output entry from comfyui",
                        source_node=node_title,
                        ui_key=ui_key,
                        entry_type=type(raw_entry).__name__,
                    )
                    continue
                unencoded = is_unencoded_image_entry(raw_entry)
                if not unencoded and not isinstance(raw_entry.get(UI_ENTRY_DATA_KEY), io.BytesIO):
                    logger.error(
                        "Received output entry without in-memory artifact bytes from comfyui",
                        source_node=node_title,
                        ui_key=ui_key,
                        keys=list(raw_entry),
                    )
                    continue
                expected_keys = _EXPECTED_UNENCODED_ENTRY_KEYS if unencoded else _EXPECTED_UI_ENTRY_KEYS
                unexpected_keys = set(raw_entry) - expected_keys
                if unexpected_keys:
                    logger.error(
                        "Received unexpected output entry keys from comfyui",
                        source_node=node_title,
                        ui_key=ui_key,
                        keys=sorted(unexpected_keys),
                    )
                collected = dict(raw_entry)
                collected[UI_ENTRY_SOURCE_NODE_KEY] = node_title
                entries.append(collected)
    return entries
