from __future__ import annotations

import copy
import importlib
import inspect
import math
from typing import TYPE_CHECKING, Any, Optional

import torch

from ..intervention.batching import Batcher, BatchGroup
from ..intervention.envoy import traceable
from .huggingface import HuggingFaceModel
from .mixins.meta import MetaDevice

if TYPE_CHECKING:
    from diffusers import DiffusionPipeline

#: The diffusers Auto class each ``task=`` loads through.
_TASKS = {
    "text-to-image": "AutoPipelineForText2Image",
    "image-to-image": "AutoPipelineForImage2Image",
    "inpainting": "AutoPipelineForInpainting",
    "text-to-audio": "AutoPipelineForText2Audio",
}


def _resolve_component_class(library: Optional[str], class_name: Optional[str]) -> Optional[type]:
    """Resolve a pipeline component's class from its ``[library, class_name]`` spec.

    ``model_index.json`` records each component this way. The library is usually
    ``"diffusers"`` or ``"transformers"``, but can also be a diffusers pipeline
    subpackage (e.g. ``"stable_diffusion"`` -> ``diffusers.pipelines.stable_diffusion``
    for a safety checker). A Flax/TF class name resolves to its PyTorch equivalent,
    since the meta build is always PyTorch. Returns ``None`` when the spec names no
    class (a disabled component) or the class can't be found.
    """
    import diffusers
    import transformers

    if class_name is None:
        return None
    # Flax/TF variants share the PyTorch class's name without the prefix.
    for prefix in ("Flax", "TF"):
        if class_name.startswith(prefix):
            class_name = class_name[len(prefix):]
            break
    if library == "diffusers":
        return getattr(diffusers, class_name, None)
    if library == "transformers":
        return getattr(transformers, class_name, None)
    try:
        module = importlib.import_module(f"diffusers.pipelines.{library}")
    except (ImportError, RuntimeError):
        return None
    return getattr(module, class_name, None)


class _PipelineModule(torch.nn.Module):
    """An ``nn.Module`` view over a ``DiffusionPipeline`` whose forward runs it.

    A diffusion pipeline is not itself a module — it orchestrates several
    (unet/transformer, vae, text_encoder, ...). This registers each module
    component as a child so the whole tree is reachable as envoys
    (``model.unet``, ...), and forwards a call to the pipeline's denoising loop, so
    ``model.output`` is the pipeline's result. A ``seed`` is turned into a
    ``generator`` here (a per-image list for a batch), where the final batch size
    is known.
    """

    def __init__(self, pipeline: "DiffusionPipeline") -> None:
        super().__init__()
        # Not Modules, so these are plain attributes — never registered children.
        # `loaded` is what `DiffusionModel._remoteable_set_env` switches back to.
        self.pipeline = pipeline
        self.loaded = pipeline
        # Where `HuggingFaceModel` reads the repo id of a module it is handed.
        self.name_or_path = pipeline.name_or_path
        for name, component in pipeline.components.items():
            if isinstance(component, torch.nn.Module):
                self.add_module(name, component)

    def forward(self, *args: Any, seed: Optional[int] = None, **kwargs: Any) -> Any:
        if seed is not None and kwargs.get("generator") is None:
            kwargs["generator"] = self._generator(seed, args, kwargs)
        return self.pipeline(*args, **kwargs)

    def _generator(self, seed: int, args: tuple, kwargs: dict) -> Any:
        # One generator per image; a batch of prompts gets `seed + i` per image so
        # each is independently reproducible (mirrors the batched-prompt offset).
        prompt = kwargs.get("prompt", args[0] if args else None)
        embeds = kwargs.get("prompt_embeds")
        if embeds is not None:
            batch = embeds.shape[0]
        elif isinstance(prompt, (list, tuple)):
            batch = len(prompt)
        else:
            batch = 1
        total = batch * kwargs.get("num_images_per_prompt", 1)
        device = self.pipeline.device
        if total > 1:
            return [torch.Generator(device).manual_seed(seed + i) for i in range(total)]
        return torch.Generator(device).manual_seed(seed)


#: The pipeline call's keywords that hold one entry per prompt.
_ROW_KEYWORDS = (
    "prompt", "prompt_2", "prompt_3",
    "negative_prompt", "negative_prompt_2", "negative_prompt_3",
    "image", "mask_image", "control_image",
    "prompt_embeds", "negative_prompt_embeds",
    "pooled_prompt_embeds", "negative_pooled_prompt_embeds",
)


class DiffusionBatcher(Batcher):
    """Batcher for the denoiser's guidance-doubled, multi-image batch layout.

    Where the base batcher assumes every batched activation is a plain dim-0 stack
    of the invokes' rows, a diffusion denoiser sees an expanded batch: each prompt
    is repeated ``num_images_per_prompt`` times, and under classifier-free guidance
    the whole thing is doubled (an unconditional half followed by a conditional
    half). This maps each invoke's plain ``[start, size]`` group onto that layout,
    picking the case by the tensor's leading dim at run time — so an intervention on
    ``model.unet`` reads (and writes) exactly its invoke's rows across both halves.
    """

    def __init__(self, envoy: Any, kwargs: Optional[dict] = None) -> None:
        super().__init__(envoy, kwargs)
        self.num_images: int = self.kwargs.get("num_images_per_prompt", 1)
        # Plain group start -> [start, size] in the image-expanded (pre-guidance)
        # batch. Filled as invokes are added; the sum of sizes is `image_total`.
        self.image_groups: dict[int, list] = {}
        self.image_total = 0

    def add(self, *inputs: Any, **kwargs: Any) -> BatchGroup:
        group = super().add(*inputs, **kwargs)
        if group is not None:
            _, size = group
            image_size = size * self.num_images
            self.image_groups[group[0]] = [self.image_total, image_size]
            self.image_total += image_size
        return group

    def _narrow_tensor(self, tensor: torch.Tensor, group: list) -> torch.Tensor:
        rows = tensor.shape[0]
        if rows == self.total:  # a plain (un-expanded) activation
            start, size = group
            return tensor.narrow(0, start, size)
        if rows == self.image_total:  # repeated num_images_per_prompt times
            start, size = self.image_groups[group[0]]
            return tensor.narrow(0, start, size)
        if rows == self.image_total * 2:  # + classifier-free guidance (uncond|cond)
            start, size = self.image_groups[group[0]]
            uncond = tensor.narrow(0, start, size)
            cond = tensor.narrow(0, start + self.image_total, size)
            return torch.cat([uncond, cond], dim=0)
        return tensor

    def _widen_tensor(
        self, full: torch.Tensor, group: list, edited: torch.Tensor
    ) -> torch.Tensor:
        rows = full.shape[0]
        if rows == self.total:
            start, size = group
            return self._splice(full, start, size, edited)
        if rows == self.image_total:
            start, size = self.image_groups[group[0]]
            return self._splice(full, start, size, edited)
        if rows == self.image_total * 2:  # edited holds both halves, uncond then cond
            start, size = self.image_groups[group[0]]
            uncond, cond = edited.chunk(2, dim=0)
            full = self._splice(full, start, size, uncond)
            return self._splice(full, start + self.image_total, size, cond)
        return edited

    @staticmethod
    def _splice(
        full: torch.Tensor, start: int, size: int, edited: torch.Tensor
    ) -> torch.Tensor:
        pre = full.narrow(0, 0, start)
        post = full.narrow(0, start + size, full.shape[0] - start - size)
        return torch.cat([pre, edited, post], dim=0)


class DiffusionModel(HuggingFaceModel):
    """A model backed by a ``diffusers.DiffusionPipeline``.

    A diffusion pipeline orchestrates several modules (unet/transformer, vae,
    text_encoder, ...) around a denoising loop. This wraps the whole pipeline as one
    nnsight model: the pipeline is exposed as `pipeline`, each of its module
    components as an envoy (``model.unet``, ``model.vae``, ...), and interventions
    apply to any component along the way.

    Both `trace` and `generate` run the whole pipeline, with
    interventions firing on every component the denoising loop invokes;
    ``model.output`` (and ``tracer.result``) is the pipeline's output object.

    To run one component's forward on its own, trace that envoy directly —
    ``with model.unet.trace(sample, timestep, encoder_hidden_states=...):``.

    On dispatch a real pipeline is built with real weights. The lazy meta build
    can't load a pipeline without weights, so each module component is constructed
    from its config on the meta device while the light components (scheduler,
    tokenizer, ...) load normally, and a meta pipeline of the same shape is
    assembled from them.

    Requires the optional ``diffusers`` package, 0.40 or later.

    Args:
        repo_id: A ``diffusers`` pipeline repo id (or local path) to load, or a
            loaded ``DiffusionPipeline`` to wrap.
        *args: Forwarded to the mixin chain.
        task: What to load the weights for: ``"text-to-image"``,
            ``"image-to-image"``, ``"inpainting"`` or ``"text-to-audio"``, each
            loaded through diffusers' ``AutoPipelineFor*`` class for it. ``None``
            loads the class the repo's ``model_index.json`` declares.
        **kwargs: Forwarded to the mixin chain and, on dispatch, to
            ``from_pretrained``. ``device=`` moves the loaded pipeline to one
            device; ``dtype=`` (or ``torch_dtype=``) also takes a dtype name or a
            quantization name (``"nf4"``, ``"int8"``, ...). ``rename=`` exposes
            components under different envoy names (e.g. ``{"unet": "denoiser"}``);
            ``dispatch=True`` loads real weights immediately instead of building
            lazily on the meta device.

    Examples:
        >>> from nnsight.modeling.diffusion import DiffusionModel
        >>> model = DiffusionModel("hf-internal-testing/tiny-stable-diffusion-torch")
        >>> with model.generate("a photo of a cat", num_inference_steps=2) as tracer:
        ...     latents = model.unet.output[0].save()   # per denoising step
        ...     images = model.output.save()
        >>> images.images[0]  # a PIL image
    """

    pipeline: Optional["DiffusionPipeline"]

    def __init__(
        self, repo_id: Any, *args: Any, task: str | None = None, **kwargs: Any
    ) -> None:
        import diffusers
        from packaging.version import Version

        if Version(diffusers.__version__) < Version("0.40.0"):
            raise RuntimeError(
                f"DiffusionModel needs diffusers >= 0.40.0, but {diffusers.__version__} "
                "is installed."
            )
        if task is not None and task not in _TASKS:
            raise ValueError(
                f"DiffusionModel has no task {task!r}; the tasks are {list(_TASKS)}."
            )
        self.pipeline = None
        self.task = task
        # The mixins wrap an `nn.Module` and load anything else as a repo id.
        if isinstance(repo_id, diffusers.DiffusionPipeline):
            repo_id = _PipelineModule(repo_id)
        super().__init__(repo_id, *args, **kwargs)

    def _pipeline_class(self, task: str | None) -> type:
        """The diffusers class to load ``task`` through."""
        import diffusers

        if task is None:
            return diffusers.DiffusionPipeline
        return getattr(diffusers, _TASKS[task])

    # -- loading -------------------------------------------------------------

    def _meta_pipeline(self, repo_id: str, **kwargs: Any) -> "DiffusionPipeline":
        # Build the pipeline component-by-component so no weights are loaded:
        # module components come from their config on meta (see MetaDevice),
        # everything else (schedulers, tokenizers, processors) loads normally.
        import diffusers

        # Only the Hub kwargs: a tokenizer keeps any kwarg it does not know as
        # an init kwarg.
        fetch = {
            k: v
            for k, v in kwargs.items()
            if k in ("cache_dir", "token", "local_files_only", "force_download", "proxies")
        }
        fetch["revision"] = self.revision
        config = diffusers.DiffusionPipeline.load_config(repo_id, **fetch)
        # The declared class whatever the task: an Auto class cannot be
        # constructed, and every task's class takes the same components.
        pipeline_cls = getattr(diffusers, config["_class_name"])

        expected = set(inspect.signature(pipeline_cls.__init__).parameters) - {"self"}

        # Every constructor argument, as `from_pretrained` passes them on.
        components: dict[str, Any] = {k: v for k, v in kwargs.items() if k in expected}
        for name, spec in config.items():
            # Each component is recorded as [library_name, class_name]; scalars
            # like `_class_name` or `requires_safety_checker` aren't components.
            if (
                name in components
                or name.startswith("_")
                or not isinstance(spec, list)
                or name not in expected
            ):
                continue
            library, class_name = spec
            klass = _resolve_component_class(library, class_name)
            if klass is None:
                # Unresolvable (or null) component — leave it out, as diffusers
                # would for a disabled one (e.g. a safety checker).
                components[name] = None
                continue
            components[name] = self._build_component(klass, repo_id, name, fetch)

        return pipeline_cls(**components)

    def _build_component(self, klass: type, repo_id: str, name: str, fetch: dict) -> Any:
        import transformers

        # Module components carry the weights, so build them empty from config.
        if isinstance(klass, type) and issubclass(klass, torch.nn.Module):
            if hasattr(klass, "from_config") and hasattr(klass, "load_config"):
                # diffusers ModelMixin / ConfigMixin.
                sub_config = klass.load_config(repo_id, subfolder=name, **fetch)
                return klass.from_config(sub_config)
            # transformers PreTrainedModel.
            sub_config = transformers.AutoConfig.from_pretrained(
                repo_id, subfolder=name, **fetch
            )
            return klass._from_config(sub_config)

        # Everything else is light (schedulers, tokenizers, processors) — load it
        # fully, on a real device: their constructors may move buffers around,
        # which a meta tensor can't do.
        with MetaDevice.real():
            return klass.from_pretrained(repo_id, subfolder=name, **fetch)

    def _load_meta(self, repo_id: str, *args: Any, **kwargs: Any) -> torch.nn.Module:
        self.pipeline = self._meta_pipeline(repo_id, **kwargs)
        return _PipelineModule(self.pipeline)

    def _load(
        self, repo_id: str, *args: Any, device: Any = None, **kwargs: Any
    ) -> torch.nn.Module:
        import diffusers

        from .quantization import QUANTIZATIONS, _torch_dtype, quantization, resolve_load_kwargs

        fmt = quantization(kwargs.get("dtype", kwargs.get("torch_dtype")))
        if fmt is QUANTIZATIONS["fp8"]:
            raise ValueError("diffusers has no backend for dtype='fp8'; use 'nf4' or 'int8'.")
        kwargs = resolve_load_kwargs(kwargs)
        if fmt is not None:
            # diffusers' `from_pretrained` refuses any config but a pipeline-level one.
            config = kwargs["quantization_config"]
            kwargs["quantization_config"] = diffusers.PipelineQuantizationConfig(
                quant_backend="bitsandbytes_4bit" if config.load_in_4bit else "bitsandbytes_8bit",
                quant_kwargs=config.to_dict(),
                # Not the VAE: pipelines cast it to float32 (`force_upcast`), which a
                # quantized model refuses. The other conditions keep diffusers from warning.
                components_to_quantize=[
                    name
                    for name, spec in diffusers.DiffusionPipeline.load_config(
                        repo_id, revision=self.revision, **kwargs
                    ).items()
                    if isinstance(spec, list) and spec[0] and name not in kwargs and name != "vae"
                ],
            )

        # diffusers reads a dtype name as float32.
        for key in ("dtype", "torch_dtype"):
            if isinstance(kwargs.get(key), str):
                kwargs[key] = _torch_dtype(kwargs[key])
        self.pipeline = self._pipeline_class(self.task).from_pretrained(
            repo_id, revision=self.revision, **kwargs
        )
        if fmt is not None and device is None and kwargs.get("device_map") is None:
            # Where bitsandbytes put the quantized components; the VAE loaded on CPU.
            device = torch.cuda.current_device()
        # diffusers' `from_pretrained` takes no `device`.
        if device is not None:
            self.pipeline.to(device)
        return _PipelineModule(self.pipeline)

    def _wrap(
        self, module: _PipelineModule, *args: Any, device: Any = None, **kwargs: Any
    ) -> torch.nn.Module:
        if self.task is not None:
            module.pipeline = self._pipeline_class(self.task).from_pipe(module.loaded)
        self.pipeline = module.pipeline
        if device is not None:
            self.pipeline.to(device)
        return module

    # -- running -------------------------------------------------------------

    def trace(self, *inputs: Any, fn: Any = None, **kwargs: Any):
        """Trace the whole pipeline, defaulting to one or two denoising steps.

        ``num_inference_steps=1`` unless overridden — a fast pass for inspecting or
        editing activations — or ``ceil(1 / strength)`` on a pipeline that takes
        ``strength``, which leaves one step (two on some, such as Flux and SD3).
        ``model.output`` is the pipeline's output object.

        Examples:
            >>> with model.trace("a photo of a cat"):
            ...     latents = model.unet.output[0].save()
            ...     images = model.output.save()
        """
        if fn is None:
            fn = self._call
        return super().trace(*inputs, fn=fn, **kwargs)

    def _call(self, *inputs: Any, **kwargs: Any) -> Any:
        if "num_inference_steps" not in kwargs:
            signature = inspect.signature(self.pipeline.__call__)
            parameter = signature.parameters.get("strength")
            # Stable Diffusion keeps `int(steps * strength)` of the steps.
            strength = kwargs.get("strength", parameter.default) if parameter else 1
            kwargs["num_inference_steps"] = math.ceil(1 / strength)
        return self._module(*inputs, **kwargs)

    def scan(self, *inputs: Any, **kwargs: Any):
        """Refuse: the scheduler indexes by tensor values, which a fake tensor lacks."""
        raise NotImplementedError(
            "scan is unavailable on DiffusionModel; read shapes from "
            "model.trace(...), which runs one or two denoising steps by default"
        )

    @traceable
    def generate(self, *inputs: Any, **kwargs: Any) -> Any:
        """Run the diffusion pipeline, returning its output object.

        ``with model.generate(...):`` traces the whole pipeline, so the block's
        interventions run against every component the denoising loop invokes (use
        ``tracer.iter`` to target a particular inference step); calling it directly
        just runs the pipeline. Both forms run the pipeline's own default step
        count unless ``num_inference_steps`` is given. The return value is the
        pipeline's own output object — read the images off its ``.images`` (or
        off ``model.output`` / ``tracer.result`` inside a trace).

        Examples:
            >>> with model.generate("a photo of a cat", num_inference_steps=20):
            ...     images = model.output.save()
            >>> images.images[0]  # a PIL image

        Args:
            *inputs: The pipeline's inputs, e.g. a text prompt.
            **kwargs: Forwarded to the pipeline, e.g. ``num_inference_steps``,
                ``guidance_scale``, ``num_images_per_prompt``, ``output_type``.
                ``seed`` (int) is turned into a reproducible ``generator`` — a
                per-image list for a batch; pass ``generator`` directly to override.

        Returns:
            The pipeline's output object; its ``.images`` holds the generated images.
        """
        # Dispatch is handled by interleave when tracing; the pipeline (and the
        # `seed` -> `generator` conversion) runs through the root _PipelineModule.
        return self._module(*inputs, **kwargs)

    # -- batching ------------------------------------------------------------

    _batcher_class = DiffusionBatcher

    def _batch_size(self, *inputs: Any, **kwargs: Any) -> int:
        """Number of batch rows an invoke's input contributes.

        A prompt is one row per string (a list of prompts is one per entry);
        ``prompt_embeds`` is one per leading row. Zero rows means params only (e.g.
        ``num_inference_steps=``), so the trace expects ``invoke()`` blocks.
        """
        value = inputs[0] if inputs else kwargs.get("prompt", kwargs.get("prompt_embeds"))
        if value is None:
            return 0
        if isinstance(value, str):
            return 1
        if isinstance(value, torch.Tensor):
            return 1 if value.ndim == 0 else value.shape[0]
        if isinstance(value, (list, tuple)):
            return len(value)
        return 1

    def _batch(self, invokes: list, fn: Any) -> tuple:
        """Join the invokes' ``_ROW_KEYWORDS`` into one pipeline call.

        Tensors concatenate on dim 0; anything else becomes one list with an entry per
        row, a single value in an invoke of N prompts repeated N times. Every other
        keyword is a call argument, and a later invoke's wins. Across two or more
        invokes a list or tensor must hold one entry per prompt of its invoke; a lone
        invoke's passes as given, since diffusers takes some lists that are not per
        prompt (MultiControlNet's ``image=[canny, depth]``).
        """
        sizes = [self._batch_size(*inputs, **kwargs) for inputs, kwargs in invokes]
        calls = [
            {**kwargs, "prompt": inputs[0]} if inputs else kwargs
            for inputs, kwargs in invokes
        ]
        forward = {k: v for kwargs in calls for k, v in kwargs.items() if k not in _ROW_KEYWORDS}
        for key in _ROW_KEYWORDS:
            values = [kwargs.get(key) for kwargs in calls]
            if all(value is None for value in values):
                continue
            if any(value is None for value in values):
                raise ValueError(f"{key!r} is given in some invokes and not others")
            if len(calls) > 1 and any(
                isinstance(value, (list, tuple, torch.Tensor)) and len(value) != size
                for value, size in zip(values, sizes)
            ):
                raise ValueError(f"{key!r} does not hold one entry per prompt of its invoke")
            if isinstance(values[0], torch.Tensor):
                forward[key] = torch.cat(values, dim=0)
                continue
            joined: list = []
            for value, size in zip(values, sizes):
                joined.extend(value if isinstance(value, (list, tuple)) else [value] * size)
            forward[key] = joined
        return tuple(), forward

    # -- remote --------------------------------------------------------------

    @staticmethod
    def _hub_parameter_count(repo_id: str, revision: str | None) -> int | None:
        """``None``, so the lazy build sizes the pipeline: the Hub counts its denoiser only."""
        return None

    def _remoteable_get_env(self) -> dict:
        """Send the task with each request; the model key holds none, so one deployment serves every task."""
        return {"task": self.task}

    def _remoteable_set_env(self, env: dict | None) -> None:
        """Switch the pipeline to the request's task.

        The Auto class's ``from_pipe`` shares the loaded pipeline's components, so
        nothing is reloaded and the envoy tree stays valid. The scheduler is copied
        instead: a run changes it (``add_noise`` moves its tensors to the device),
        and one task's run must not change the next request's. ``None`` restores
        the loaded pipeline itself: ``DiffusionPipeline.from_pipe`` would cast every
        component to float32.

        Raises:
            ValueError: for a task the architecture has no pipeline for.
        """
        task = (env or {}).get("task")
        if task == self.task:
            return
        pipeline = self._module.loaded
        if task is not None:
            pipeline = self._pipeline_class(task).from_pipe(
                pipeline, scheduler=copy.deepcopy(pipeline.scheduler)
            )
        self.task = task
        self.pipeline = self._module.pipeline = pipeline

    def _remoteable_persistent_objects(self) -> dict:
        objects = super()._remoteable_persistent_objects()
        # The pipeline (and its light components) resolve to the server's live one;
        # its module components are already tagged by Envoy.__getstate__.
        if self.pipeline is not None:
            objects["Pipeline"] = self.pipeline
        return objects

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        # Reference the pipeline by persistent id instead of serializing it; the
        # server resolves it to its live object (see _remoteable_persistent_objects).
        if self.pipeline is not None:
            self.pipeline._persistent_id = "Pipeline"
        return state
