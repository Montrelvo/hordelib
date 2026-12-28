"""The Wan 2.1 14B Alpha text-to-video pipeline: dual RGB/alpha VAE decode to animated WebP."""

from hordelib.execution.interface import OutputKind
from hordelib.pipeline.context import VideoContext
from hordelib.pipeline.definition import (
    OutputSpec,
    PipelineDefinition,
    SelectionTier,
    Selector,
    node,
    pipeline_graph,
)
from hordelib.pipeline.graph import VIDEO_NODE_REPLACEMENTS, ComfyGraph, NodeRef
from hordelib.pipeline.payload_video import VideoGenPayload

__all__ = ["WAN21_14B_ALPHA"]


def _comfy_sampler(payload: VideoGenPayload) -> str:
    """The payload already stores a ComfyUI sampler name."""
    return payload.sampler_name


def _apply_model_files(graph: ComfyGraph, payload: VideoGenPayload, context: VideoContext) -> None:
    """Write the resolved Wan split-file names onto the stock loader nodes."""
    graph.set_input("model_loader.unet_name", context.unet_file)
    graph.set_input("clip_loader.clip_name", context.text_encoder_file)
    graph.set_input("vae_rgb.vae_name", context.rgb_vae_file)
    graph.set_input("vae_alpha.vae_name", context.alpha_vae_file)
    graph.set_input("alpha_lora.lora_name", context.alpha_lora_file)


def _apply_lightx2v_lora(graph: ComfyGraph, payload: VideoGenPayload, context: VideoContext) -> None:
    """Insert the optional LightX2V distill LoRA between the alpha LoRA and the shift node."""
    if not payload.use_lightx2v_lora:
        return
    graph.add_node(
        "lightx2v_lora",
        "LoraLoaderModelOnly",
        {
            "model": NodeRef("alpha_lora", 0),
            "lora_name": context.lightx2v_lora_file,
            "strength_model": 1.0,
        },
    )
    graph.connect("model_sampling.model", "lightx2v_lora")


WAN21_14B_ALPHA: PipelineDefinition[VideoGenPayload, VideoContext] = PipelineDefinition(
    name="wan21_14b_alpha",
    graph_file=pipeline_graph("wan21_14b_alpha"),
    selector=Selector(tier=SelectionTier.FALLBACK),
    bindings=(
        *node("prompt", "CLIPTextEncode").bind(text="prompt"),
        *node("negative_prompt", "CLIPTextEncode").bind(text="negative_prompt"),
        *node("empty_latent", "EmptyHunyuanLatentVideo").bind(width="width", height="height", length="frames"),
        *node("sampler", "KSampler").bind(
            seed="seed",
            steps="steps",
            cfg="cfg_scale",
            sampler_name=_comfy_sampler,
            scheduler="scheduler",
        ),
        *node("model_sampling", "ModelSamplingSD3").bind(shift="shift"),
        *node("output_video", "HordeVideoOutput").bind(fps="fps", lossless="lossless", quality="quality"),
    ),
    outputs=(OutputSpec(node="output_video", kind=OutputKind.VIDEO),),
    patch_steps=(_apply_model_files, _apply_lightx2v_lora),
    node_replacements=VIDEO_NODE_REPLACEMENTS,
)
