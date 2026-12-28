"""The video-generation pipeline family.

v1 registers the Wan 2.1 14B Alpha text-to-video graph, which writes an animated WebP
through :class:`hordelib.nodes.node_video_output.HordeVideoOutput`. Adding a video pipeline
means adding a definition and listing it in :data:`VIDEO_PIPELINES`.
"""

from hordelib.pipeline.context import VideoContext
from hordelib.pipeline.definition import PipelineDefinition
from hordelib.pipeline.families.video_gen.wan21_14b_alpha import WAN21_14B_ALPHA
from hordelib.pipeline.identifiers import VideoPipeline
from hordelib.pipeline.payload_video import VideoGenPayload
from hordelib.pipeline.registry import PipelineRegistry

__all__ = [
    "DEFAULT_VIDEO_REGISTRY",
    "VIDEO_PIPELINES",
    "build_video_registry",
]

type VideoGenDefinition = PipelineDefinition[VideoGenPayload, VideoContext]

VIDEO_PIPELINES: tuple[VideoGenDefinition, ...] = (WAN21_14B_ALPHA,)
"""Every video pipeline, explicitly listed (no discovery magic)."""


def build_video_registry() -> PipelineRegistry[VideoGenPayload, VideoContext]:
    """Create a registry holding all video pipelines, auditing each against its graph."""
    registry: PipelineRegistry[VideoGenPayload, VideoContext] = PipelineRegistry(payload_types=(VideoGenPayload,))
    for definition in VIDEO_PIPELINES:
        registry.register(definition)
    return registry


DEFAULT_VIDEO_REGISTRY = build_video_registry()

_registered_pipeline_names = {definition.name for definition in VIDEO_PIPELINES}
_enumerated_pipeline_names = {member.value for member in VideoPipeline}
if _registered_pipeline_names != _enumerated_pipeline_names:
    raise RuntimeError(
        "VideoPipeline enum is out of sync with VIDEO_PIPELINES: "
        f"{sorted(_registered_pipeline_names ^ _enumerated_pipeline_names)}",
    )
