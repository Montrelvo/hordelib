"""GPU-free tests for video pipeline registration, selection, and parameter mapping."""

from hordelib.pipeline.context import VideoContext
from hordelib.pipeline.families.video_gen import DEFAULT_VIDEO_REGISTRY, VIDEO_PIPELINES
from hordelib.pipeline.graph import VIDEO_NODE_REPLACEMENTS
from hordelib.pipeline.identifiers import VideoPipeline
from hordelib.pipeline.payload_video import VideoGenPayload, snap_wan_frame_count


def test_video_pipeline_enum_matches_registry() -> None:
    registered = {definition.name for definition in VIDEO_PIPELINES}
    enumerated = {member.value for member in VideoPipeline}
    assert registered == enumerated


def test_default_video_payload_selects_wan21_14b_alpha() -> None:
    payload = VideoGenPayload()
    selected = DEFAULT_VIDEO_REGISTRY.select(payload, VideoContext())
    assert selected is not None
    assert selected.name == VideoPipeline.WAN21_14B_ALPHA.value


def test_video_graph_keeps_stock_loaders_and_replaces_save_node() -> None:
    definition = DEFAULT_VIDEO_REGISTRY.get("wan21_14b_alpha")
    assert definition is not None
    assert definition.node_replacements == VIDEO_NODE_REPLACEMENTS
    graph = definition.load_graph()
    assert graph.node("model_loader")["class_type"] == "UNETLoader"
    assert graph.node("clip_loader")["class_type"] == "CLIPLoader"
    assert graph.node("vae_rgb")["class_type"] == "VAELoader"
    assert graph.node("output_video")["class_type"] == "HordeVideoOutput"
    assert "HordeCheckpointLoader" not in graph.class_types()


def test_video_parameter_mapping() -> None:
    payload = VideoGenPayload.from_horde_dict(
        {
            "prompt": "a paper boat on a pond",
            "negative_prompt": "blurry",
            "width": 832,
            "height": 480,
            "frames": 33,
            "fps": 16,
            "steps": 20,
            "cfg_scale": 6,
            "sampler_name": "uni_pc",
            "shift": 5,
            "seed": 42,
            "lossless": True,
            "quality": 80,
        },
    )
    definition = DEFAULT_VIDEO_REGISTRY.get("wan21_14b_alpha")
    assert definition is not None
    graph = definition.materialize(payload, VideoContext())

    assert graph.node("prompt")["inputs"]["text"] == "a paper boat on a pond"
    assert graph.node("negative_prompt")["inputs"]["text"] == "blurry"
    assert graph.node("empty_latent")["inputs"]["width"] == 832
    assert graph.node("empty_latent")["inputs"]["height"] == 480
    assert graph.node("empty_latent")["inputs"]["length"] == 33
    assert graph.node("sampler")["inputs"]["steps"] == 20
    assert graph.node("sampler")["inputs"]["cfg"] == 6
    assert graph.node("sampler")["inputs"]["sampler_name"] == "uni_pc"
    assert graph.node("sampler")["inputs"]["seed"] == 42
    assert graph.node("model_sampling")["inputs"]["shift"] == 5
    assert graph.node("output_video")["inputs"]["fps"] == 16
    assert graph.node("output_video")["inputs"]["lossless"] is True
    assert "lightx2v_lora" not in graph.node_titles()


def test_horde_sampler_alias_maps_to_comfy_name() -> None:
    payload = VideoGenPayload.from_horde_dict({"seed": 1, "sampler_name": "k_euler"})
    assert payload.sampler_name == "euler"


def test_frames_snap_to_wan_temporal_grid() -> None:
    assert snap_wan_frame_count(33) == 33
    assert snap_wan_frame_count(32) == 29
    payload = VideoGenPayload.from_horde_dict({"seed": 1, "frames": 32})
    assert payload.frames == 29


def test_lightx2v_lora_is_inserted_when_requested() -> None:
    payload = VideoGenPayload.from_horde_dict({"seed": 1, "use_lightx2v_lora": True})
    definition = DEFAULT_VIDEO_REGISTRY.get("wan21_14b_alpha")
    assert definition is not None
    graph = definition.materialize(payload, VideoContext())

    assert graph.node("lightx2v_lora")["class_type"] == "LoraLoaderModelOnly"
    assert graph.node("lightx2v_lora")["inputs"]["lora_name"] == VideoContext().lightx2v_lora_file
    assert graph.node("lightx2v_lora")["inputs"]["model"] == ["alpha_lora", 0]
    assert graph.node("model_sampling")["inputs"]["model"] == ["lightx2v_lora", 0]


def test_image_graphs_still_replace_unet_loader() -> None:
    from pathlib import Path

    from hordelib.pipeline.graph import ComfyGraph

    graph = ComfyGraph.from_file(Path("hordelib/pipelines/pipeline_qwen.json"))
    assert graph.node("model_loader")["class_type"] == "HordeCheckpointLoader"
