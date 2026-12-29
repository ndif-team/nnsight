"""Tests on a real ``DiffusionModel`` (a tiny stable-diffusion).

Covers the lazy meta build, the envoy tree over the pipeline's module components,
the two run modes (both run the whole pipeline; ``trace`` defaults to one denoising
step, ``generate`` to the pipeline's default), running a single component directly
(``model.unet.trace(...)``), reading and modifying activations, ``seed=``
reproducibility, multi-prompt batching via ``DiffusionBatcher``
(classifier-free-guidance doubling and ``num_images_per_prompt``),
``task=``, which loads the weights for a task other than the one the repo
declares, the load kwargs, and quantization names in ``dtype=``.
"""


import nnsight
import pytest
import torch

pytest.importorskip("diffusers")

import numpy
from diffusers import DDIMScheduler, StableDiffusionPipeline

from nnsight.modeling.diffusion import DiffusionModel

REPO = "hf-internal-testing/tiny-stable-diffusion-torch"
PROMPT = "a photo of a cat"
KWARGS = dict(num_inference_steps=2, output_type="np")

# Denoiser architectures beyond the UNet SD above: transformer-based (Flux, SD3)
# and a UNet with dual text encoders (SDXL), each a different pipeline/component set.
ARCHITECTURES = [
    ("hf-internal-testing/tiny-flux-pipe", "transformer"),
    ("hf-internal-testing/tiny-sd3-pipe", "transformer"),
    ("hf-internal-testing/tiny-sdxl-pipe", "unet"),
]


@pytest.fixture(scope="module")
def sd():
    return DiffusionModel(REPO)


@pytest.fixture(scope="module", params=ARCHITECTURES, ids=["flux", "sd3", "sdxl"])
def arch(request):
    repo, denoiser = request.param
    return DiffusionModel(repo), denoiser


def _grey(colour=(127, 127, 127)):
    """A plain input image, for the image-to-image pipelines."""
    from PIL import Image

    return Image.new("RGB", (64, 64), colour)


def _mask(box=(16, 16, 48, 48)):
    """A mask for the inpainting pipelines: a white square marks what to repaint."""
    from PIL import Image

    mask = Image.new("L", (64, 64), 0)
    mask.paste(255, box)
    return mask


def denoiser_inputs(model, batch=1):
    """Build one denoiser (unet) forward's inputs from its config."""
    unet = model.unet
    sample = torch.randn(
        batch, unet.config.in_channels, unet.config.sample_size, unet.config.sample_size
    )
    timestep = torch.tensor(1.0)
    encoder_hidden_states = torch.randn(batch, 4, unet.config.cross_attention_dim)
    return sample, timestep, encoder_hidden_states


class TestBuild:
    def test_lazy_meta_build(self):
        model = DiffusionModel(REPO)
        assert model.dispatched is False
        # Module components are on meta and exposed as envoys.
        assert next(model.unet.parameters()).device.type == "meta"
        for name in ("unet", "vae", "text_encoder"):
            assert hasattr(model, name)
        # The tree nests down to real leaf modules.
        assert isinstance(model.unet.conv_in._module, torch.nn.Module)

    def test_dispatch_loads_real_weights(self):
        model = DiffusionModel(REPO)
        model.dispatch()
        assert model.dispatched is True
        assert next(model.unet.parameters()).device.type != "meta"

    def test_the_pipeline_cannot_be_assigned(self, sd):
        # An assigned copy would hide the pipeline that runs.
        with pytest.raises(AttributeError):
            sd.pipeline = sd.pipeline


class TestGeneration:
    @torch.no_grad()
    def test_generate_output_is_images(self, sd):
        with sd.generate(PROMPT, **KWARGS):
            out = sd.output.save()
        assert out.images.shape == (1, 128, 128, 3)

    @torch.no_grad()
    def test_generate_dispatches_lazily(self):
        model = DiffusionModel(REPO)
        with model.generate(PROMPT, **KWARGS):
            model.output.save()
        assert model.dispatched is True

    @torch.no_grad()
    def test_eager_generate_without_block(self, sd):
        out = sd.generate(PROMPT, **KWARGS)
        assert out.images.shape == (1, 128, 128, 3)

    @torch.no_grad()
    def test_positional_inputs_after_the_prompt_reach_the_pipeline(self, sd):
        # StableDiffusionPipeline.__call__(prompt, height, width, ...)
        out = sd.generate(PROMPT, 64, 64, **KWARGS)
        assert out.images.shape == (1, 64, 64, 3)

    @torch.no_grad()
    def test_a_pipeline_that_hides_its_parameters_takes_the_prompt_first(self):
        class Hidden(StableDiffusionPipeline):
            def __call__(self, *args, **kwargs):
                return super().__call__(*args, **kwargs)

        model = DiffusionModel(Hidden.from_pretrained(REPO, safety_checker=None))
        out = model.generate(PROMPT, **KWARGS)
        assert out.images.shape == (1, 128, 128, 3)

    @torch.no_grad()
    def test_traced_generate_runs_the_pipeline_default_steps(self, sd):
        # The pipeline's default is 50 steps; PNDM calls the unet once more.
        with sd.generate(PROMPT, output_type="np") as tracer:
            steps = nnsight.save([])
            for _ in tracer.iter[:]:
                steps.append(sd.unet.output[0])
        assert len(steps) == 51


class TestTrace:
    @torch.no_grad()
    def test_trace_runs_pipeline(self, sd):
        # trace runs the whole pipeline; model.output is its image output.
        with sd.trace(PROMPT, output_type="np"):
            out = sd.output.save()
        assert out.images.shape == (1, 128, 128, 3)

    @torch.no_grad()
    def test_trace_defaults_to_one_step(self, sd):
        # No num_inference_steps -> a single denoising step (one unet call).
        with sd.trace(PROMPT, output_type="np") as tracer:
            steps = nnsight.save([])
            for _ in tracer.iter[:]:
                steps.append(sd.unet.output[0])
        assert len(steps) == 1

    @torch.no_grad()
    @pytest.mark.parametrize("kwargs", [{}, {"strength": 0.3}], ids=["default", "given"])
    def test_trace_default_leaves_a_step_whatever_the_strength(self, kwargs):
        # PNDM's extra timestep would hide a step count that leaves none.
        model = DiffusionModel(
            REPO, task="image-to-image", safety_checker=None, scheduler=DDIMScheduler()
        )
        with model.trace(PROMPT, image=_grey(), output_type="np", **kwargs):
            out = model.output.save()
        assert out.images.shape == (1, 64, 64, 3)


class TestScan:
    def test_scan_is_refused(self, sd):
        with pytest.raises(NotImplementedError, match="read shapes from model.trace"):
            sd.scan(PROMPT)


class TestComponentTrace:
    @torch.no_grad()
    def test_unet_trace_runs_denoiser(self, sd):
        # Run one forward of the denoiser on its own by tracing that envoy.
        sd.dispatch()  # a child-envoy trace doesn't dispatch the model itself
        sample, timestep, enc = denoiser_inputs(sd)
        with sd.unet.trace(sample, timestep, encoder_hidden_states=enc):
            out = sd.unet.output.save()
        assert out.sample.shape == sample.shape  # UNet2DConditionOutput


class TestInterventions:
    @torch.no_grad()
    def test_read_unet_activation(self, sd):
        with sd.generate(PROMPT, **KWARGS):
            # unet runs with return_dict=False, so its output is a tuple; under
            # classifier-free guidance it carries an uncond and a cond row.
            unet_out = sd.unet.output[0].save()
        assert isinstance(unet_out, torch.Tensor)
        assert unet_out.shape[0] == 2

    @torch.no_grad()
    def test_modify_unet_output_changes_image(self, sd):
        import numpy as np

        with sd.generate(PROMPT, **KWARGS):
            baseline = sd.output.save()
        with sd.generate(PROMPT, **KWARGS):
            sd.unet.output[0][:] = 0
            zeroed = sd.output.save()
        assert not np.allclose(baseline.images, zeroed.images)


class TestTask:
    @pytest.mark.parametrize(
        "task,loaded",
        [
            ("text-to-image", "StableDiffusionPipeline"),
            ("image-to-image", "StableDiffusionImg2ImgPipeline"),
            ("inpainting", "StableDiffusionInpaintPipeline"),
        ],
    )
    def test_dispatch_loads_the_task_class(self, task, loaded):
        model = DiffusionModel(REPO, task=task, dispatch=True, safety_checker=None)
        assert type(model.pipeline).__name__ == loaded

    @torch.no_grad()
    @pytest.mark.parametrize("repo,denoiser", ARCHITECTURES, ids=["flux", "sd3", "sdxl"])
    def test_image_to_image_keeps_the_declared_components(self, repo, denoiser):
        model = DiffusionModel(repo, task="image-to-image")
        components = set(model.pipeline.components)
        with model.trace(PROMPT, image=_grey(), strength=0.6, **KWARGS):
            denoised = getattr(model, denoiser).output[0].save()
        assert type(model.pipeline).__name__.endswith("Img2ImgPipeline")
        assert set(model.pipeline.components) == components
        assert isinstance(denoised, torch.Tensor)

    def test_an_unknown_task_raises(self):
        with pytest.raises(ValueError, match="image-to-image"):
            DiffusionModel(REPO, task="img2img")

    def test_set_env_switches_the_task_and_back(self):
        server = DiffusionModel(REPO, dispatch=True, safety_checker=None)
        loaded = server.pipeline

        client = DiffusionModel(REPO, task="inpainting")
        server._remoteable_set_env(client._remoteable_get_env())
        assert type(server.pipeline).__name__ == "StableDiffusionInpaintPipeline"
        for name, component in loaded.components.items():
            shared = server.pipeline.components[name] is component
            assert shared == (name != "scheduler")

        server._remoteable_set_env({"task": None})
        assert server.pipeline is loaded


class TestTheTaskInputsReachTheModel:
    """The image and the mask change the result.

    The class can be right while the task input is ignored. These are the
    assertions that fail if `image=` or `mask_image=` never reaches the model.

    The seed is pinned around each run so the input is the only thing that
    differs. The margins are small because the checkpoint is tiny and randomly
    initialised, and two denoising steps is not much; the point is that they are
    not zero.
    """

    @torch.no_grad()
    def test_image_to_image_depends_on_the_image(self):
        model = DiffusionModel(REPO, task="image-to-image", safety_checker=None)

        results = []
        for colour in ((0, 0, 0), (255, 255, 255)):
            torch.manual_seed(0)
            with model.trace(PROMPT, image=_grey(colour), strength=0.6, **KWARGS):
                out = model.output.save()
            results.append(numpy.asarray(out.images[0]))

        assert not numpy.allclose(*results)

    @torch.no_grad()
    def test_inpainting_depends_on_the_mask(self):
        model = DiffusionModel(REPO, task="inpainting", safety_checker=None)

        results = []
        for box in ((0, 0, 32, 32), (32, 32, 64, 64)):
            torch.manual_seed(0)
            with model.trace(PROMPT, image=_grey(), mask_image=_mask(box), **KWARGS):
                out = model.output.save()
            results.append(numpy.asarray(out.images[0]))

        assert not numpy.allclose(*results)


class TestLoadKwargs:
    @pytest.mark.parametrize(
        "kwargs,expected",
        [
            ({"dtype": "bfloat16"}, torch.bfloat16),
            ({"torch_dtype": "torch.float16"}, torch.float16),
        ],
    )
    def test_dtype(self, kwargs, expected):
        model = DiffusionModel(REPO, dispatch=True, **kwargs)
        assert model.unet.dtype == expected

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    @pytest.mark.parametrize("loaded", [False, True], ids=["repo", "pipeline"])
    def test_device_places_every_component(self, loaded):
        import diffusers

        source = diffusers.DiffusionPipeline.from_pretrained(REPO) if loaded else REPO
        model = DiffusionModel(source, dispatch=True, device=0)
        assert {p.device for p in model._module.parameters()} == {torch.device("cuda:0")}

    def test_the_lazy_build_fetches_with_the_hub_kwargs(self, tmp_path):
        DiffusionModel(REPO, cache_dir=str(tmp_path))
        assert any(tmp_path.rglob("model_index.json"))
        fetched = {path.parent.name for path in tmp_path.rglob("*.json")}
        components = {"unet", "vae", "text_encoder", "tokenizer", "scheduler", "feature_extractor"}
        assert components <= fetched

    def test_a_component_kwarg_is_used_by_the_lazy_build(self):
        model = DiffusionModel(REPO, text_encoder=None)
        lazy = set(model._module._modules)
        model.dispatch()
        assert set(model._module._modules) == lazy

    def test_a_loaded_pipeline_is_wrapped(self):
        import diffusers

        pipeline = diffusers.DiffusionPipeline.from_pretrained(REPO)
        model = DiffusionModel(pipeline)
        assert model.pipeline is pipeline and model.unet._module is pipeline.unet
        assert model.repo_id == REPO

    def test_a_loaded_pipeline_takes_the_task(self):
        import diffusers

        pipeline = diffusers.DiffusionPipeline.from_pretrained(REPO)
        model = DiffusionModel(pipeline, task="image-to-image")
        assert type(model.pipeline).__name__ == "StableDiffusionImg2ImgPipeline"
        assert model._module.loaded is pipeline

    def test_diffusers_below_the_floor_is_refused(self, monkeypatch):
        import diffusers

        monkeypatch.setattr(diffusers, "__version__", "0.39.1")
        with pytest.raises(RuntimeError, match="0.40.0"):
            DiffusionModel(REPO)


class TestQuantization:
    @torch.no_grad()
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_a_name_quantizes_every_component_but_the_vae(self):
        model = DiffusionModel(REPO, dispatch=True, dtype="nf4")

        def linears(envoy):
            return {type(m).__name__ for m in envoy._module.modules() if isinstance(m, torch.nn.Linear)}

        assert linears(model.unet) == linears(model.text_encoder) == {"Linear4bit"}
        assert linears(model.vae) == {"Linear"}
        with model.trace(PROMPT, **KWARGS):
            latents = model.unet.output[0].save()
        assert latents.dtype == torch.bfloat16

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_a_name_loads_with_a_device_map(self):
        # How an NDIF server loads a deployment across cards.
        model = DiffusionModel(REPO, dispatch=True, dtype="nf4", device_map="balanced")
        assert model.pipeline.hf_device_map

    def test_fp8_is_refused(self):
        with pytest.raises(ValueError, match="no backend"):
            DiffusionModel(REPO, dispatch=True, dtype="fp8")


class TestSeed:
    @torch.no_grad()
    def test_seed_is_reproducible(self, sd):
        import numpy as np

        a = sd.generate(PROMPT, seed=7, **KWARGS)
        b = sd.generate(PROMPT, seed=7, **KWARGS)
        assert np.allclose(a.images, b.images)

    @torch.no_grad()
    def test_different_seeds_differ(self, sd):
        import numpy as np

        a = sd.generate(PROMPT, seed=7, **KWARGS)
        b = sd.generate(PROMPT, seed=8, **KWARGS)
        assert not np.allclose(a.images, b.images)

    @torch.no_grad()
    def test_seed_gives_each_image_its_own(self, sd):
        # A single seed fans out to one generator per image (seed + i), so the two
        # images differ but the run as a whole stays reproducible.
        import numpy as np

        out = sd.generate(PROMPT, seed=7, num_images_per_prompt=2, **KWARGS)
        assert out.images.shape[0] == 2
        assert not np.allclose(out.images[0], out.images[1])
        again = sd.generate(PROMPT, seed=7, num_images_per_prompt=2, **KWARGS)
        assert np.allclose(out.images, again.images)


class TestBatching:
    @torch.no_grad()
    def test_multi_prompt_narrows_unet(self, sd):
        # Two prompts -> the denoiser sees 2 x guidance = 4 rows; each invoke's
        # view is narrowed to its own uncond + cond (2 rows).
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat"):
                a = sd.unet.output[0].save()
            with tracer.invoke("a dog"):
                b = sd.unet.output[0].save()
        assert a.shape[0] == 2 and b.shape[0] == 2

    @torch.no_grad()
    def test_num_images_per_prompt_scales_rows(self, sd):
        # With 2 images per prompt, each invoke's denoiser view is 2 images x
        # guidance = 4 rows.
        with sd.generate(num_images_per_prompt=2, **KWARGS) as tracer:
            with tracer.invoke("a cat"):
                a = sd.unet.output[0].save()
            with tracer.invoke("a dog"):
                b = sd.unet.output[0].save()
        assert a.shape[0] == 4 and b.shape[0] == 4

    @torch.no_grad()
    def test_num_images_per_prompt_given_in_the_invokes_scales_rows(self, sd):
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat", num_images_per_prompt=2):
                # An assignment is written back, which a read alone would not cover.
                sd.unet.output = (torch.zeros_like(sd.unet.output[0]),)
            with tracer.invoke("a dog", num_images_per_prompt=2):
                b = sd.unet.output[0].save()
        assert b.shape[0] == 4

    @torch.no_grad()
    def test_batched_edit_is_isolated(self, sd):
        # Zeroing one invoke's denoiser rows must not touch the other's.
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat"):
                sd.unet.output[0][:] = 0
            with tracer.invoke("a dog"):
                dog = sd.unet.output[0].save()
        assert bool((dog != 0).any())

    @pytest.mark.parametrize(
        "grad_mode, guidance_scale, images",
        [
            (torch.no_grad, 7.5, 1),
            (torch.no_grad, 7.5, 2),
            (torch.no_grad, 1.0, 2),
            (torch.inference_mode, 7.5, 1),
        ],
    )
    def test_in_place_edit_matches_assignment(self, sd, grad_mode, guidance_scale, images):
        # Guidance splits an invoke's rows in two, so they are served as a copy.
        def run(edit):
            with sd.generate(
                guidance_scale=guidance_scale,
                num_images_per_prompt=images,
                seed=0,
                **KWARGS,
            ) as tracer:
                with tracer.invoke("a cat"):
                    pass
                with tracer.invoke(["a dog", "a fox"]):
                    edit(sd.unet.mid_block)
                with tracer.invoke():
                    whole = sd.unet.mid_block.output.clone().save()
            return whole

        def in_place(module):
            module.output[:, :2] = 5

        def assign(module):
            edited = module.output.clone()
            edited[:, :2] = 5
            module.output = edited

        with grad_mode():
            unedited, edited, expected = run(lambda _: None), run(in_place), run(assign)
        assert not torch.equal(edited, unedited)
        assert torch.equal(edited, expected)

    @torch.no_grad()
    def test_in_place_edit_reaches_aliases_of_the_tensor(self, sd):
        # A down block returns its last hidden state twice: on its own, and among
        # the residuals the up blocks take. An edit of one is an edit of both.
        block = sd.unet.down_blocks[-1]
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat"):
                block.output[0][:] = 5
            with tracer.invoke("a dog"):
                pass
            with tracer.invoke():
                hidden, residuals = block.output
                hidden, residual = hidden.clone().save(), residuals[-1].clone().save()
        # Rows are cat, dog under each half of guidance.
        assert bool((hidden[::2] == 5).all()) and not bool((hidden[1::2] == 5).any())
        assert torch.equal(hidden, residual)

    @torch.no_grad()
    def test_reading_a_tensor_that_cannot_be_written_to(self, sd):
        # The timestep is expanded over the batch.
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat"):
                steps = sd.unet.time_proj.input.save()
            with tracer.invoke("a dog"):
                pass
        assert steps.shape == (2,)

    @torch.no_grad()
    def test_each_invoke_encodes_its_own_negative_prompt(self, sd):
        # The text encoder's second call encodes the negative prompts.
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat", negative_prompt="blurry"):
                for step in tracer.iter[1]:
                    cat = sd.text_encoder.input.save()
            with tracer.invoke(["a dog", "a fox"], negative_prompt="dark"):
                for step in tracer.iter[1]:
                    pair = sd.text_encoder.input.save()
        assert torch.equal(pair[0], pair[1])
        assert not torch.equal(cat[0], pair[0])

    @torch.no_grad()
    def test_prompt_embeds_reach_their_own_rows(self, sd):
        dim = sd.unet.config.cross_attention_dim
        embeds = torch.randn(2, 4, dim)
        attn = sd.unet.mid_block.attentions[0].transformer_blocks[0].attn2
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke(prompt_embeds=torch.randn(1, 4, dim)):
                pass
            with tracer.invoke(prompt_embeds=embeds):
                seen = attn.inputs[1]["encoder_hidden_states"].save()
        # Under guidance an invoke's unconditional rows come before its prompts'.
        assert torch.equal(seen[2:], embeds)

    def test_prompt_in_some_invokes_only_raises(self, sd):
        dim = sd.unet.config.cross_attention_dim
        with pytest.raises(ValueError, match="'prompt'"):
            with sd.generate(**KWARGS) as tracer:
                with tracer.invoke("a cat"):
                    pass
                with tracer.invoke(prompt_embeds=torch.randn(1, 4, dim)):
                    pass

    def test_a_list_without_one_entry_per_prompt_raises(self, sd):
        with pytest.raises(ValueError, match="'negative_prompt'"):
            with sd.generate(**KWARGS) as tracer:
                with tracer.invoke("a cat", negative_prompt=["n1", "n2"]):
                    pass
                with tracer.invoke(["a dog", "a fox"], negative_prompt=["z"]):
                    pass

    @torch.no_grad()
    def test_assigning_a_tensor_in_no_batch_layout_replaces_it(self, sd):
        # The position embedding is [1, seq, dim] whatever the batch size.
        embeddings = sd.text_encoder.embeddings
        with sd.generate(**KWARGS) as tracer:
            with tracer.invoke("a cat"):
                tokens = embeddings.token_embedding.output.save()
                embeddings.position_embedding.output = torch.zeros_like(
                    embeddings.position_embedding.output
                )
                summed = embeddings.output.save()
            with tracer.invoke("a dog"):
                pass
        assert torch.equal(summed, tokens)


# ---------------------------------------------------------------------------
# DiffusionModel behaviors these tests rely on:
#   * `trace` and `generate` both run the whole pipeline; `model.output` is its
#     image output. They differ only in the default num_inference_steps (trace 1).
#   * Run a single component's forward by tracing that envoy (`model.unet.trace`).
#   * `seed=` is turned into a reproducible `generator` (per-image for a batch).
#   * Reading a *batched* pipeline result object per-invoke isn't supported: a
#     required-field ModelOutput (StableDiffusionPipelineOutput) can't be rebuilt
#     by the row-narrowing walk. Batched interventions read component tensors.
#   * Op-level `.source` on the unet's forward is unavailable for this model (its
#     forward closes over free variables -> SourceNotAvailable), so there are no
#     diffusion-source tests here.
# ---------------------------------------------------------------------------


class TestIteration:
    @torch.no_grad()
    def test_iter_captures_each_denoiser_step(self, sd):
        with sd.generate(PROMPT, **KWARGS) as tracer:
            outs = nnsight.save([])
            for _ in tracer.iter[:]:
                outs.append(sd.unet.output[0])
        # The unet is invoked at least once per inference step.
        assert len(outs) >= KWARGS["num_inference_steps"]
        assert all(isinstance(o, torch.Tensor) for o in outs)


class TestSkip:
    @torch.no_grad()
    def test_skip_component_changes_image(self, sd):
        import numpy as np

        # Capture the conv_in output shape, then bypass conv_in with zeros.
        with sd.generate(PROMPT, num_inference_steps=1, output_type="np"):
            conv_in = sd.unet.conv_in.output.save()
        with sd.generate(PROMPT, **KWARGS):
            base = sd.output.save()
        with sd.generate(PROMPT, **KWARGS):
            sd.unet.conv_in.skip(torch.zeros_like(conv_in))
            skipped = sd.output.save()
        assert not np.allclose(base.images, skipped.images)


class TestCache:
    @torch.no_grad()
    def test_cache_unet(self, sd):
        with sd.generate(PROMPT, **KWARGS) as tracer:
            cache = tracer.cache(modules=[sd.unet]).save()
        keys = list(cache.keys())
        assert len(keys) >= 1
        assert cache[keys[0]].output is not None


class TestRename:
    @torch.no_grad()
    def test_rename_component(self):
        model = DiffusionModel(REPO, rename={"unet": "denoiser"})
        with model.generate(PROMPT, **KWARGS):
            denoised = model.denoiser.output[0].save()
        assert isinstance(denoised, torch.Tensor) and denoised.ndim == 4


class TestOutputTypes:
    @torch.no_grad()
    def test_default_output_is_pil(self, sd):
        import PIL

        out = sd.generate(PROMPT, num_inference_steps=2)  # default output_type
        assert isinstance(out.images[0], PIL.Image.Image)


class TestRemoteSimulation:
    """``remote="local"`` serializes the trace, deserializes it against local
    persistent objects, and runs it — the dry run of a real NDIF request."""

    def test_pipeline_is_a_persistent_object(self, sd):
        sd.dispatch()
        sd.__getstate__()
        assert sd.pipeline._persistent_id == "Pipeline"
        assert sd._remoteable_persistent_objects()["Pipeline"] is sd.pipeline

    @torch.no_grad()
    def test_generate_round_trips(self, sd):
        with sd.generate(PROMPT, remote="local", **KWARGS):
            unet_out = sd.unet.output[0].save()
        assert isinstance(unet_out, torch.Tensor) and unet_out.shape[0] == 2


class TestCheckpointSize:
    def test_the_size_counts_every_component(self):
        # The Hub's parameter count for this repo is its transformer's alone.
        model = DiffusionModel("hf-internal-testing/tiny-flux-pipe")
        module = model._module
        elements = sum(t.nelement() for t in (*module.parameters(), *module.buffers()))
        info = DiffusionModel.describe_checkpoint(model.to_model_key(), "float32")
        assert info.size_bytes == 4 * elements


class TestArchitectures:
    """DiffusionModel across denoiser architectures: transformer (Flux, SD3) and
    UNet (SDXL), each a different pipeline with a different component set."""

    def test_lazy_build_exposes_denoiser(self, arch):
        model, denoiser = arch
        # The meta build produced a tree with this pipeline's denoiser component.
        assert hasattr(model, denoiser)

    @torch.no_grad()
    def test_generate_produces_image(self, arch):
        model, denoiser = arch
        with model.generate("a cat", num_inference_steps=1, output_type="np"):
            out = model.output.save()
        assert out.images.ndim == 4

    @torch.no_grad()
    def test_denoiser_intervention_changes_image(self, arch):
        import numpy as np

        model, denoiser = arch
        with model.generate(
            "a cat", num_inference_steps=1, output_type="np",
            generator=torch.Generator().manual_seed(0),
        ):
            base = model.output.save()
        with model.generate(
            "a cat", num_inference_steps=1, output_type="np",
            generator=torch.Generator().manual_seed(0),
        ):
            getattr(model, denoiser).output[0][:] = 0
            edited = model.output.save()
        assert not np.allclose(base.images, edited.images)
