"""Typed payload for the video-generation family.

Like :class:`hordelib.pipeline.payload.ImageGenPayload`, bad input is clamped or defaulted
rather than rejected. Defaults match the Wan 2.1 14B Alpha animated-WebP workflow.
"""

import random
import sys
from typing import Any

from pydantic import field_validator

from hordelib.pipeline.constants import FLOW_SHIFT_BOUNDS, SAMPLERS_MAP, SCHEDULERS
from hordelib.pipeline.payload import _clamp, _HordePayloadModel

WAN21_14B_ALPHA_WORKFLOW = "wan21_14b_alpha"
"""The v1 video workflow identifier selected by :class:`VideoGenPayload.workflow`."""

WAN_VIDEO_DIMENSION_STEP = 16
"""EmptyHunyuanLatentVideo requires width and height on a 16-pixel grid."""

WAN_VIDEO_DEFAULT_WIDTH = 832
WAN_VIDEO_DEFAULT_HEIGHT = 480
WAN_VIDEO_DEFAULT_FRAMES = 33
WAN_VIDEO_DEFAULT_FPS = 16.0
WAN_VIDEO_DEFAULT_STEPS = 20
WAN_VIDEO_DEFAULT_CFG = 6.0
WAN_VIDEO_DEFAULT_SAMPLER = "uni_pc"
WAN_VIDEO_DEFAULT_SCHEDULER = "simple"
WAN_VIDEO_DEFAULT_SHIFT = 5.0

_VIDEO_SAMPLER_NAMES = sorted(set(SAMPLERS_MAP) | set(SAMPLERS_MAP.values()))


def snap_wan_frame_count(frames: int) -> int:
    """Snap a requested frame count to Wan's ``4n+1`` temporal grid, at least 1."""
    if frames < 1:
        return 1
    return ((frames - 1) // 4) * 4 + 1


class VideoGenPayload(_HordePayloadModel):
    """The normalized text-to-video payload for the Wan 2.1 14B Alpha pipeline."""

    prompt: str = ""
    negative_prompt: str = "static, blurry, low quality, worst quality, jpeg artifacts, deformed, watermark, text"
    width: int = WAN_VIDEO_DEFAULT_WIDTH
    height: int = WAN_VIDEO_DEFAULT_HEIGHT
    frames: int = WAN_VIDEO_DEFAULT_FRAMES
    fps: float = WAN_VIDEO_DEFAULT_FPS
    steps: int = WAN_VIDEO_DEFAULT_STEPS
    cfg_scale: float = WAN_VIDEO_DEFAULT_CFG
    sampler_name: str = WAN_VIDEO_DEFAULT_SAMPLER
    scheduler: str = WAN_VIDEO_DEFAULT_SCHEDULER
    shift: float = WAN_VIDEO_DEFAULT_SHIFT
    seed: int = 0
    use_lightx2v_lora: bool = False
    lossless: bool = True
    quality: int = 80
    workflow: str = WAN21_14B_ALPHA_WORKFLOW

    _v_prompt = field_validator("prompt", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=str, default="")),
    )
    _v_negative = field_validator("negative_prompt", mode="before")(
        classmethod(
            lambda cls, value: _clamp(
                value,
                datatype=str,
                default="static, blurry, low quality, worst quality, jpeg artifacts, deformed, watermark, text",
            ),
        ),
    )
    _v_width = field_validator("width", mode="before")(
        classmethod(
            lambda cls, value: _clamp(
                value,
                datatype=int,
                min=16,
                max=8192,
                default=WAN_VIDEO_DEFAULT_WIDTH,
                divisible=WAN_VIDEO_DIMENSION_STEP,
            ),
        ),
    )
    _v_height = field_validator("height", mode="before")(
        classmethod(
            lambda cls, value: _clamp(
                value,
                datatype=int,
                min=16,
                max=8192,
                default=WAN_VIDEO_DEFAULT_HEIGHT,
                divisible=WAN_VIDEO_DIMENSION_STEP,
            ),
        ),
    )
    _v_fps = field_validator("fps", mode="before")(
        classmethod(
            lambda cls, value: _clamp(value, datatype=float, min=0.01, max=120.0, default=WAN_VIDEO_DEFAULT_FPS)
        ),
    )
    _v_steps = field_validator("steps", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=int, min=1, max=200, default=WAN_VIDEO_DEFAULT_STEPS)),
    )
    _v_cfg = field_validator("cfg_scale", mode="before")(
        classmethod(
            lambda cls, value: _clamp(value, datatype=float, min=1.0, max=100.0, default=WAN_VIDEO_DEFAULT_CFG)
        ),
    )
    _v_shift = field_validator("shift", mode="before")(
        classmethod(
            lambda cls, value: _clamp(
                value,
                datatype=float,
                min=FLOW_SHIFT_BOUNDS[0],
                max=FLOW_SHIFT_BOUNDS[1],
                default=WAN_VIDEO_DEFAULT_SHIFT,
            ),
        ),
    )
    _v_seed = field_validator("seed", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=int, min=0, max=sys.maxsize, default=0)),
    )
    _v_lightx2v = field_validator("use_lightx2v_lora", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=bool, default=False)),
    )
    _v_lossless = field_validator("lossless", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=bool, default=True)),
    )
    _v_quality = field_validator("quality", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=int, min=0, max=100, default=80)),
    )
    _v_workflow = field_validator("workflow", mode="before")(
        classmethod(lambda cls, value: _clamp(value, datatype=str, default=WAN21_14B_ALPHA_WORKFLOW)),
    )
    _v_scheduler = field_validator("scheduler", mode="before")(
        classmethod(
            lambda cls, value: _clamp(
                value, datatype=str, values=list(SCHEDULERS), default=WAN_VIDEO_DEFAULT_SCHEDULER
            ),
        ),
    )

    @field_validator("frames", mode="before")
    @classmethod
    def _validate_frames(cls, value: Any) -> int:
        clamped = _clamp(value, datatype=int, min=1, max=257, default=WAN_VIDEO_DEFAULT_FRAMES)
        return snap_wan_frame_count(int(clamped))

    @field_validator("sampler_name", mode="before")
    @classmethod
    def _validate_sampler(cls, value: Any) -> str:
        if value is None:
            return WAN_VIDEO_DEFAULT_SAMPLER
        if not isinstance(value, str):
            try:
                value = str(value)
            except (ValueError, TypeError):
                return WAN_VIDEO_DEFAULT_SAMPLER
        lowered = value.lower()
        if lowered in SAMPLERS_MAP:
            return SAMPLERS_MAP[lowered]
        if lowered in SAMPLERS_MAP.values() or value in SAMPLERS_MAP.values():
            return lowered if lowered in SAMPLERS_MAP.values() else value
        if value in _VIDEO_SAMPLER_NAMES:
            return value
        return WAN_VIDEO_DEFAULT_SAMPLER

    @classmethod
    def from_horde_dict(cls, data: dict[str, Any]) -> "VideoGenPayload":
        """Build a normalized payload from a raw dict (keys lowercased)."""
        normalized = {str(key).lower(): value for key, value in data.items()}
        if "seed" not in normalized or normalized["seed"] is None:
            normalized["seed"] = random.randint(0, sys.maxsize)
        # Image payloads name the step count ``ddim_steps``; accept that alias for video jobs.
        if "steps" not in normalized and "ddim_steps" in normalized:
            normalized["steps"] = normalized["ddim_steps"]
        if "frames" not in normalized and "length" in normalized:
            normalized["frames"] = normalized["length"]
        return cls.model_validate(normalized)
