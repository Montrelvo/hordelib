"""Unit tests for HordeVideoOutput animated WebP encoding and ResultingVideoReturn."""

import io

import torch
from PIL import Image

from hordelib.execution.in_process import InProcessComfyBackend
from hordelib.execution.interface import OutputKind, OutputSpec
from hordelib.execution.results import collect_output_entries, inspect_animated_webp, sample_video_keyframes
from hordelib.horde import ResultingVideoReturn
from hordelib.nodes.node_video_output import HordeVideoOutput


def _rgba_frames(count: int = 3) -> torch.Tensor:
    frames = []
    colors = (
        (1.0, 0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0, 0.5),
        (0.0, 0.0, 1.0, 1.0),
        (1.0, 1.0, 0.0, 1.0),
    )
    for index in range(count):
        color = colors[index % len(colors)]
        frame = torch.zeros((4, 6, 4))
        frame[..., 0] = color[0]
        frame[..., 1] = color[1]
        frame[..., 2] = color[2]
        frame[..., 3] = color[3]
        frames.append(frame)
    return torch.stack(frames, dim=0)


def test_horde_video_output_preserves_multi_frame_animation() -> None:
    ui = HordeVideoOutput().get_video(_rgba_frames(3), fps=16.0, lossless=True)["ui"]
    entries = ui["images"]

    assert len(entries) == 1
    assert entries[0]["type"] == "WEBP"
    raw = entries[0]["imagedata"].getvalue()
    assert raw[:4] == b"RIFF"
    assert raw[8:12] == b"WEBP"

    frame_count, detected_fps = inspect_animated_webp(raw)
    assert frame_count == 3
    assert detected_fps is not None
    assert abs(detected_fps - 16.0) < 0.5

    with Image.open(io.BytesIO(raw)) as image:
        assert getattr(image, "is_animated", False) is True
        assert image.n_frames == 3
        image.seek(0)
        assert image.convert("RGBA").getpixel((0, 0))[0] > 200
        image.seek(2)
        blue = image.convert("RGBA").getpixel((0, 0))
        assert blue[2] > 200
        assert blue[3] > 200


def test_collection_keeps_animated_webp_bytes() -> None:
    ui = HordeVideoOutput().get_video(_rgba_frames(2), fps=8.0)["ui"]
    entries = collect_output_entries({"output_video": ui})

    assert len(entries) == 1
    assert entries[0]["source_node"] == "output_video"
    assert isinstance(entries[0]["imagedata"], io.BytesIO)


def test_video_artifact_uses_webp_mime_and_video_kind() -> None:
    ui_entry = HordeVideoOutput().get_video(_rgba_frames(2), fps=12.0)["ui"]["images"][0]
    collected = {**ui_entry, "source_node": "output_video"}
    artifacts = InProcessComfyBackend._to_artifacts(
        [collected],
        (OutputSpec(node="output_video", kind=OutputKind.VIDEO),),
    )

    assert len(artifacts) == 1
    assert artifacts[0].kind is OutputKind.VIDEO
    assert artifacts[0].mime_type == "image/webp"


def test_resulting_video_return_samples_first_middle_last_keyframes() -> None:
    raw = HordeVideoOutput().get_video(_rgba_frames(3), fps=16.0)["ui"]["images"][0]["imagedata"].getvalue()
    result = ResultingVideoReturn.from_encoded_webp(raw, fps=16.0)

    assert result.raw_bytes == raw
    assert result.mime_type == "image/webp"
    assert result.output_format == "animated_webp"
    assert result.frame_count == 3
    assert result.fps == 16.0
    assert len(result.keyframes) == 3
    assert all(isinstance(frame, Image.Image) for frame in result.keyframes)
    assert result.keyframes[0].getpixel((0, 0))[0] > 200
    assert result.keyframes[-1].getpixel((0, 0))[2] > 200


def test_sampled_keyframes_collapse_on_short_clips() -> None:
    raw = HordeVideoOutput().get_video(_rgba_frames(1), fps=16.0)["ui"]["images"][0]["imagedata"].getvalue()
    keyframes = sample_video_keyframes(raw)
    assert len(keyframes) == 1
