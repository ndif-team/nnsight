---
title: DiffusionModel
one_liner: Wraps any diffusers DiffusionPipeline (UNet- or transformer-based) with NNsight tracing.
tags: [models, diffusion, diffusers]
related: [docs/models/index.md, docs/models/nnsight-base.md, docs/models/transformers-model.md]
sources: [src/nnsight/modeling/diffusion.py, src/nnsight/modeling/huggingface.py, tests/test_diffusion.py]
---

# DiffusionModel

## What this is for

`nnsight.DiffusionModel` wraps any `diffusers.DiffusionPipeline` — UNet-based (SD 1.x/2.x/XL) or transformer-based (Flux, DiT, SD3) — so you can trace and intervene on its `nn.Module` components (denoiser, VAE, text encoders) with the same API as other models, across denoising steps and per prompt. A pipeline that isn't a `DiffusionPipeline` goes through [`NNsight`](nnsight-base.md) on its underlying module.

## Loading

```python
from nnsight import DiffusionModel

sd = DiffusionModel("stabilityai/stable-diffusion-2-1", dispatch=True)
```

`DiffusionModel` needs diffusers 0.40 or later.

### Constructor

```python
DiffusionModel(
    repo_id,                # repo id, or a loaded DiffusionPipeline
    *,
    task=None,              # "image-to-image", "inpainting", ...
    revision=None,          # git branch / tag / commit
    dispatch=False,         # True = load real weights now; False = lazy meta build
    rename=None,            # dict of module-path aliases
    **kwargs,               # forwarded to from_pretrained(), except device=
)
```

| Parameter | Description |
|-----------|-------------|
| `repo_id` | HuggingFace repo id (e.g. `"stabilityai/stable-diffusion-2-1"`, `"black-forest-labs/FLUX.1-schnell"`), a local path, or a loaded `DiffusionPipeline`, whose `name_or_path` becomes `model.repo_id`. A loaded pipeline is moved by `device=` and switched to the class of `task=`; `dtype=` is not applied to it. |
| `task` | What to load the weights for: `"text-to-image"`, `"image-to-image"` or `"inpainting"`. Default `None` loads the class the repo's `model_index.json` declares. See [A different task from the same weights](#a-different-task-from-the-same-weights). |
| `dispatch` | `True` loads real weights via `from_pretrained` during `__init__`. `False` (default) builds a meta pipeline: each `nn.Module` component from its config on the `meta` device, light components (schedulers, tokenizers) loaded normally (`_build_component`). |
| `rename` | Module-path aliases, e.g. `{"unet": "denoiser"}`. |
| `dtype`, `device` | See [Precision and placement](#precision-and-placement). |
| `safety_checker` | A checker to run on the output images. Without it none is loaded, even where the repo declares one, so images come back unfiltered. Cosmos pipelines and `StableDiffusionUpscalePipeline` load theirs as before, and a loaded pipeline keeps its own. |
| `device_map`, `variant`, ... | Forwarded to `from_pretrained`. The lazy build reads every config with `cache_dir`, `token`, `local_files_only` and `force_download`, and a kwarg naming a component is used there too: `unet=my_unet` in place of building it, `None` to leave it out (`text_encoder_3=None`). |

### A different task from the same weights

Every Stable Diffusion repo declares the text-to-image pipeline, so `image=` has nowhere to go even though the weights serve image-to-image. Name the task with `task=`:

```python
from nnsight import DiffusionModel

model = DiffusionModel("stable-diffusion-v1-5/stable-diffusion-v1-5",
                       task="image-to-image")

with model.trace("a photo of a cat", image=source, strength=0.5,
                 num_inference_steps=20):
    latents = model.unet.output[0].save()
    result = model.output.save()
```

Each task loads through diffusers' `AutoPipelineFor*` class for it, which picks the pipeline class for the architecture. Any other name raises `ValueError`.

### Precision and placement

`dtype=` is a `torch.dtype` or its name (`"bfloat16"`, `"torch.float16"`). `torch_dtype=` is the same keyword. A quantization name (`"nf4"`, `"int8"`, ...) loads the pipeline quantized on the current GPU; see [Quantization](quantization.md#diffusionmodel).

`device=` (`"cuda"`, `"cuda:1"`, `0`) moves the loaded pipeline to one device. With neither `device=` nor `device_map=`, an unquantized pipeline loads on CPU. `device_map=` goes to diffusers unchanged. The lazy build does not apply the dtype.

```python
model = DiffusionModel(REPO, dtype="bfloat16", device="cuda", dispatch=True)
model.unet.dtype, model.unet.device   # torch.bfloat16, cuda:0
```

## Canonical pattern

`.trace()` and `.generate()` both run the **whole pipeline**, and `model.output` (like `tracer.result`) is the pipeline's return object (with `.images`).

!!! warning "`.trace()` denoises once or twice by default"

    `.trace()` defaults to `num_inference_steps=1` — a fast probe pass — or, on a pipeline that takes `strength` (image-to-image, inpainting), to `ceil(1 / strength)`, which leaves one denoising step (two on some, such as Flux and SD3). `.generate()` uses the pipeline's own default. A single text-to-image step gives a noise blob rather than an image, with nothing printed to say so.

    **Pass `num_inference_steps=N` whenever the image itself matters.**

```python
from nnsight import DiffusionModel

sd = DiffusionModel("hf-internal-testing/tiny-stable-diffusion-torch")

with sd.generate("a photo of a cat", num_inference_steps=2, output_type="np") as tracer:
    out = sd.output.save()

print(out.images.shape)        # (1, 128, 128, 3)
```

Run without a trace to bypass NNsight entirely:

```python
out = sd.generate("a photo of a cat", num_inference_steps=2)   # default output_type -> PIL
out.images[0].save("cat.png")
```

### Reading the denoiser

```python
with sd.generate("a cat", num_inference_steps=2, output_type="np"):
    unet_out = sd.unet.output[0].save()      # unet runs return_dict=False -> tuple
```

Transformer-based pipelines (Flux, DiT, SD3) use `sd.transformer` instead of `sd.unet`.

### Running one component's forward alone

To run a single component (rather than the whole pipeline), trace that envoy directly. This needs a dispatched model — a child-envoy trace does not dispatch the model for you:

```python
sd.dispatch()

# build one denoiser forward's inputs from its config
cfg = sd.unet.config
sample = torch.randn(1, cfg.in_channels, cfg.sample_size, cfg.sample_size)
timestep = torch.tensor(1.0)
encoder_hidden_states = torch.randn(1, 4, cfg.cross_attention_dim)

with sd.unet.trace(sample, timestep, encoder_hidden_states=encoder_hidden_states):
    out = sd.unet.output.save()
# out.sample.shape == sample.shape   # UNet2DConditionOutput
```

### Multi-prompt / batched generation

Multiple `tracer.invoke(prompt)` blocks batch into a single pipeline run. Each invoke's interventions on the denoiser (`sd.unet` / `sd.transformer`) are narrowed to just that invoke's rows — accounting for classifier-free-guidance doubling and `num_images_per_prompt`. Open the trace with the shared kwargs (no top-level prompt) and give each prompt its own `invoke`:

```python
with sd.generate(num_inference_steps=2, output_type="np") as tracer:
    with tracer.invoke("a cat"):
        a = sd.unet.output[0].save()
    with tracer.invoke("a dog"):
        b = sd.unet.output[0].save()
# a.shape[0] == 2 and b.shape[0] == 2  (each invoke sees its own uncond + cond rows)
```

With `num_images_per_prompt=2` on the trace call, each invoke's denoiser view is `2 images x guidance = 4` rows. Edits stay isolated to their invoke — zeroing one prompt's denoiser rows leaves the other prompt's rows untouched.

An invoke also takes the pipeline keywords that hold one entry per prompt: `prompt` and `negative_prompt` with their `_2` and `_3` forms, `image`, `mask_image`, `control_image`, and `prompt_embeds` and `pooled_prompt_embeds` with their `negative_` forms. They are joined across invokes in row order. A single string or image covers every prompt of its invoke; a list or a tensor holds one entry per prompt, and tensors are concatenated on dim 0:

```python
with sd.generate(num_inference_steps=2, output_type="np") as tracer:
    with tracer.invoke("a cat", negative_prompt="blurry"):
        a = sd.unet.output[0].save()
    with tracer.invoke(["a dog", "a fox"], negative_prompt="dark"):
        b = sd.unet.output[0].save()
```

Giving such a keyword in some invokes only, or a list or tensor whose length is not its invoke's prompt count, raises `ValueError`. Keywords on the trace call itself (`sd.trace(strength=0.6)`) go to the pipeline as they are, so give the per-prompt ones in the invokes.

Narrowing knows three layouts of a denoiser tensor: one row per prompt, one row per image, and twice that under guidance. A tensor whose leading dim matches none of them is not split, so every invoke reads all of it. InstructPix2Pix triples its denoiser batch for guidance, so there each invoke reads every prompt's rows.

The *pipeline result object* cannot be read per invoke in a batched trace; read component tensors like `sd.unet.output[0]` inside each invoke.

### Iterating across denoising steps

The denoiser runs once per iteration of the pipeline's loop, and `tracer.iter[:N]` repeats the block's body for the first `N` of them. Bound the loop by the number of **denoiser calls**, which the scheduler decides — it is not always `num_inference_steps`:

```python
import nnsight

STEPS = 2
sd.pipeline.scheduler.set_timesteps(STEPS)
CALLS = len(sd.pipeline.scheduler.timesteps)      # PNDM: 3 for 2 steps

with sd.generate("a cat", num_inference_steps=STEPS, output_type="np") as tracer:
    outs = nnsight.save([])
    for step in tracer.iter[:CALLS]:
        outs.append(sd.unet.output[0])
    images = tracer.result.save()
# len(outs) == CALLS; step is a plain int, so `if step > 3:` really branches
```

SD 1.x defaults to `PNDMScheduler`, which calls the denoiser `num_inference_steps + 1` times (50 steps, 51 forwards); `DDIMScheduler` on the same pipeline calls it exactly `num_inference_steps` times. `len(scheduler.timesteps)` after `set_timesteps` is the count in both cases.

Bounding the loop past the calls the run makes cuts it short with a warning — bounded and open loops alike — and the statements after the loop never run: `tracer.result.save()` among them, leaving the name unbound after the block. If the loop body touches no module at all, an open `tracer.iter[:]` never returns.

### Intervening / skipping

```python
# zero the UNet output
with sd.generate("a cat", num_inference_steps=2, output_type="np"):
    sd.unet.output[0][:] = 0
    zeroed = sd.output.save()

# bypass a component with a replacement value: skip() takes what that component
# would have returned, so build it from the config
cfg = sd.unet.config
shape = (2, cfg.block_out_channels[0], cfg.sample_size, cfg.sample_size)  # 2 rows = guidance
with sd.generate("a cat", num_inference_steps=2, output_type="np", seed=0) as tracer:
    sd.unet.conv_in.skip(torch.zeros(shape))
    skipped = tracer.result.save()
```

### Caching component activations

```python
with sd.generate("a cat", num_inference_steps=2, output_type="np") as tracer:
    cache = tracer.cache(modules=[sd.unet]).save()
```

### Reproducibility

Pass `seed=` (an int); it becomes a reproducible `generator`. For a batch (`num_images_per_prompt>1` or several prompts) it fans out to one generator per image (`seed + i`), so each image is independently reproducible. Diffusers' native `generator=` still works and overrides `seed=`.

```python
a = sd.generate("a cat", seed=7, num_inference_steps=2, output_type="np")
b = sd.generate("a cat", seed=7, num_inference_steps=2, output_type="np")
# a.images == b.images
```

Renaming components (`rename={"unet": "denoiser"}`) works as on any wrapper; see [rename-modules.md](../usage/rename-modules.md).

## Special properties

| Attribute | Description | Source |
|-----------|-------------|--------|
| `model.pipeline` | The raw `diffusers.DiffusionPipeline`. Use it for non-traced operations (scheduler swaps, `save_pretrained`, ...). | `DiffusionModel.pipeline` |
| `model.unet` / `model.transformer` | The denoiser envoy (attribute name depends on the pipeline). | `_PipelineModule.__init__` |
| `model.vae`, `model.text_encoder` (and `_2` for SDXL/Flux) | Other `nn.Module` components, as envoys. | same |
| `model.output` | The pipeline's return object (e.g. `.images`) inside a trace. | — |
| `model._module` | The `_PipelineModule` wrapper; `model._module.pipeline` is the same object as `model.pipeline`. | `_PipelineModule` |
| `model.dispatched` | Whether real weights are loaded. | `MetaMixin` |

Only `torch.nn.Module` components are envoys — the **scheduler is not**. Swap or configure it on `model.pipeline` before the trace.

## Limitations

- **Writes inside the denoising loop are ordered.** Reading a later component and then writing an earlier one raises `OutOfOrderError` rather than parking the write until the next step, whether or not the access sits inside a `tracer.iter` loop.
- **No `.scan()`.** The scheduler indexes by the timestep's value, which a fake tensor lacks, so `model.scan(...)` raises `NotImplementedError`. Read shapes from a `.trace()`.
- **Op-level `.source` raises `SourceNotAvailable`** only when a forward has no Python source to instrument (a builtin or C function); see [source.md](../usage/source.md).
- **Remote:** diffusion models are not deployed on NDIF.

## Related

- [docs/models/index.md](index.md) — decision tree
- [docs/models/nnsight-base.md](nnsight-base.md) — base wrapper
- `src/nnsight/modeling/diffusion.py` — source (`_PipelineModule`, `DiffusionModel`, `DiffusionBatcher`, meta build)
- `tests/test_diffusion.py` — runnable examples (build, generate/trace, component trace, interventions, iteration, skip, cache, rename, seed reproducibility, batching, output types)
