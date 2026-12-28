# Video pipeline (v1)

hordelib's first video family runs the **Wan 2.1 14B Alpha** text-to-video graph and returns
an animated WebP. Image pipelines are unchanged.

## ComfyUI nodes

The pinned ComfyUI commit in `hordelib/installation/manifest.json`
(`908b255d84823bcd8449ce149bdd1ef3706a6490`) already includes every `comfy-core` node this
graph uses:

| Node | Role in the graph |
|---|---|
| `UNETLoader` | Loads `wan2.1_t2v_14B_fp8_scaled.safetensors` |
| `CLIPLoader` (`type=wan`) | Loads the UMT5-XXL text encoder |
| `VAELoader` | Loads the RGB and alpha Wan VAEs |
| `LoraLoaderModelOnly` | Applies the RGBA LoRA, and optionally the LightX2V distill LoRA |
| `EmptyHunyuanLatentVideo` | Empty T2V latent (`width`, `height`, `length`) |
| `ModelSamplingSD3` | Flow shift (workflow default 5) |
| `KSampler` | `uni_pc` / `simple`, 20 steps, cfg 6 |
| `VAEDecode` | Dual decode of the same latent through the RGB and alpha VAEs |
| `ImageToMask` / `InvertMask` / `JoinImageWithAlpha` | Builds the RGBA frame batch |
| `SaveAnimatedWEBP` | Replaced at load time by `HordeVideoOutput` |

`WanImageToVideo` is present in the same ComfyUI pin and is the image-to-video counterpart.
The v1 T2V graph does not use it: text-to-video starts from `EmptyHunyuanLatentVideo`.

No ComfyUI commit bump is required for this pipeline.

## Required model files

Place these six files where ComfyUI's folder categories resolve them. Horde workers register
those categories from `AIWORKER_CACHE_HOME` (`hordelib/execution/model_dirs.py`). RunPod /
stock ComfyUI layouts use the `models/<category>/` directories from the reference Dockerfile.

| File | Hugging Face URL | Horde directory | ComfyUI / RunPod directory |
|---|---|---|---|
| `wan2.1_t2v_14B_fp8_scaled.safetensors` | `https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors` | `<AIWORKER_CACHE_HOME>/compvis/` | `models/diffusion_models/` |
| `umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | `<AIWORKER_CACHE_HOME>/text_encoders/` | `models/text_encoders/` |
| `wan_alpha_2.1_rgba_lora.safetensors` | `https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/loras/wan_alpha_2.1_rgba_lora.safetensors` | `<AIWORKER_CACHE_HOME>/lora/` | `models/loras/` |
| `wan_alpha_2.1_vae_rgb_channel.safetensors` | `https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_alpha_2.1_vae_rgb_channel.safetensors` | `<AIWORKER_CACHE_HOME>/vae/` | `models/vae/` |
| `wan_alpha_2.1_vae_alpha_channel.safetensors` | `https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_alpha_2.1_vae_alpha_channel.safetensors` | `<AIWORKER_CACHE_HOME>/vae/` | `models/vae/` |
| `lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors` | `https://huggingface.co/Kijai/WanVideo_comfy/resolve/main/Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors` | `<AIWORKER_CACHE_HOME>/lora/` | `models/loras/` |

The LightX2V LoRA is optional at runtime (`use_lightx2v_lora=True`). Distilled sampling
usually wants fewer steps and a lower cfg; those remain caller-controlled payload fields.

`horde-worker-reGen` and RunPod packaging should download the URLs above and place each file
in the directory for the host layout they use. The filenames in the packaged graph are the
defaults; `VideoContext` can override them.

## Parameters

`VideoGenPayload` / `HordeLib.basic_inference_video` accept:

| Field | Graph target | Default |
|---|---|---|
| `prompt` | `prompt.text` | `""` |
| `negative_prompt` | `negative_prompt.text` | quality negative |
| `width` | `empty_latent.width` | 832 (16-pixel grid) |
| `height` | `empty_latent.height` | 480 (16-pixel grid) |
| `frames` (`length`) | `empty_latent.length` | 33 (snapped to `4n+1`) |
| `fps` | `output_video.fps` | 16 |
| `steps` (`ddim_steps`) | `sampler.steps` | 20 |
| `cfg_scale` | `sampler.cfg` | 6 |
| `sampler_name` | `sampler.sampler_name` | `uni_pc` |
| `scheduler` | `sampler.scheduler` | `simple` |
| `shift` | `model_sampling.shift` | 5 |
| `seed` | `sampler.seed` | random when omitted from a dict |
| `use_lightx2v_lora` | inserts `lightx2v_lora` | `False` |
| `lossless` / `quality` | `output_video` | lossless `True`, quality 80 |

## Result interface

`HordeLib.basic_inference_video` returns `ResultingVideoReturn`:

- `raw_bytes`: the animated WebP, unchanged
- `mime_type`: `image/webp`
- `output_format`: `animated_webp`
- `frame_count`, `fps`
- `keyframes`: PIL copies of the first, middle, and last frames for `horde-safety`

Do not pass a video result through the image path: `PIL.Image.open` on an animated WebP
keeps only the first frame.

## Call example

```python
import hordelib
from hordelib.api import HordeLib, VideoGenPayload

hordelib.initialise()
horde = HordeLib()
result = horde.basic_inference_video(
    VideoGenPayload(prompt="a paper boat drifting on a pond", seed=1),
)
open("clip.webp", "wb").write(result.raw_bytes)
```
