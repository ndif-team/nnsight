"""Trace interventions on a vLLM inference engine.

vLLM runs the model in its own worker process, so a trace cannot simply run
alongside it the way it does for a local ``nn.Module``: this process holds only a
meta-device copy of the module tree, with no weights to hook. The intervention
therefore travels *to* the model. Each invoke's worker is serialized into its
request's ``SamplingParams.extra_args`` and rides vLLM's own request pipeline into
the worker, where [`GPUModelRunner`][nnsight.modeling.vllm.model_runners.GPUModelRunner]
deserializes it, runs it against the real module, and ships saved values back.

Two consequences shape everything here. Interventions are scoped to a *request*,
so each invoke carries exactly one prompt — batching several prompts means several
``tracer.invoke(...)`` blocks, not a list. And because the engine decides when a
request runs, an activation arrives as a flat ``[total_tokens, hidden]`` slab of
whatever the scheduler packed into that step rather than a padded ``[batch, seq]``
stack; [`VLLMBatcher`][nnsight.modeling.vllm.batching.VLLMBatcher] is what maps a worker
onto its own tokens within it.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import keyword
import os
import re
import secrets
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from ...intervention.eproperty import eproperty
from ...intervention.errors import raise_deferred
from ...intervention.serialization import dumps
from ..mixins.remotable import Remotable
from .store import EXPORT_DIR, EXPORT_RUN

if TYPE_CHECKING:
    from torch.nn import Module

# How many traced and verified nnengine programs a model keeps (`VLLM._compiled_program`).
_COMPILED_CACHE_SIZE = 256

class VLLM(Remotable):
    """A vLLM engine whose internals can be traced.

    Interventions are written exactly as for any other model — the module tree
    mirrors the architecture vLLM loaded — but they run inside the engine's worker
    process. Sampling settings (``temperature``, ``max_tokens``, ``top_p``, ...)
    are passed to ``trace``/``invoke`` rather than configured on the model, since
    each invoke is its own vLLM request. Read generated tokens through
    ``model.logits`` / ``model.samples`` under ``tracer.iter``, or the whole
    finished request through ``tracer.result``.

    Examples:
        Single prompt, edit an activation, read the logits::

            >>> model = VLLM("gpt2", dispatch=True)
            >>> with model.trace("The Eiffel Tower is in", temperature=0.0):
            ...     model.transformer.h[8].output[:] = 0
            ...     logits = model.logits.save()
            >>> model.tokenizer.decode(logits.argmax(dim=-1))

        Several prompts is several ``invoke`` blocks (each is one request), not a
        list — a shared save escapes each into its own name::

            >>> with model.trace(temperature=0.0) as tracer:
            ...     with tracer.invoke("The Eiffel Tower is in"):
            ...         a = model.logits.save()
            ...     with tracer.invoke("The capital of Japan is"):
            ...         b = model.logits.save()

        Streaming with ``mode="async"`` — saves arrive on the finished output::

            >>> model = VLLM("gpt2", dispatch=True, mode="async")
            >>> with model.trace("Hello", max_tokens=5) as tracer:
            ...     logits = model.logits.save()
            >>> async for output in tracer.backend:  # doctest: +SKIP
            ...     last = output
            >>> last.saves["logits"]                 # doctest: +SKIP

        CUDA graphs on, at the cost of declaring up front which locations a
        trace may touch (see [`taps`][nnsight.modeling.vllm.interleaver])::

            >>> model = VLLM("gpt2", dispatch=True, taps=["transformer.h.*.output"])
            >>> with model.trace("The Eiffel Tower is in", temperature=0.0):
            ...     model.transformer.h[8].output[:] = 0          # in place
            ...     hidden = model.transformer.h[6].output.clone().save()

        A GPU-less client running a trace on a remote nnsight-serve engine — the
        client only builds a meta tree and never dispatches::

            >>> model = VLLM("gpt2")                                  # no GPU needed
            >>> with model.trace("Hello", serve="http://host:8000"):  # doctest: +SKIP
            ...     logits = model.logits.save()

    Attributes:
        vllm_entrypoint: The underlying ``vllm.LLM`` (sync) or ``AsyncLLM``
            (async), or None until dispatch.
        tokenizer: The tokenizer vLLM resolved for the checkpoint.
    """

    def __init__(
        self,
        *args: Any,
        mode: str = "sync",
        taps: Iterable[str] = (),
        export_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.vllm_entrypoint = None
        # The checkpoint's HF config, read when the meta tree is built; sizes `schema()`'s dims.
        self.hf_config = None
        # Where the workers write what a block hands to `store.export`; set in
        # the environment when this engine starts (`_load`).
        self._export_dir = os.path.abspath(export_dir) if export_dir is not None else None
        self.tokenizer = None
        # Locations a CUDA-graph engine serves, as patterns until dispatch
        # resolves them against the module tree (see `_resolve_taps`). Empty
        # means the engine runs eagerly and every location is served.
        self.taps: tuple[str, ...] = tuple(taps)
        # ``mode="async"`` builds vLLM's streaming ``AsyncLLM`` instead of the
        # synchronous ``LLM``; a trace then yields its outputs as they generate
        # through ``async for output in tracer.backend``.
        self._async_engine = mode == "async"
        # Whether this construction brought up the process group — so only then do we
        # tear it down (on dispatch and at exit), never a group nnsight found running.
        self._owns_distributed = False
        # Edits installed on the engine, so `clear_edits` can reach them; a
        # cleared one drops out (see registration.Registration.clear).
        self._installed_edits: list = []
        # The owner key this client sends to nnsight-serve. The server runs this
        # client's requests with the edits and modules installed under the same
        # key (and those the operator published), and with no one else's. Set
        # the same value in several processes to share them.
        self.owner: str = secrets.token_hex(16)
        # name -> (the name the engine holds it under, serve URL, api_key), per attach.
        self._attached: dict[str, tuple[str, str | None, str | None]] = {}
        # name -> a nonce drawn on each attach: a program's KV and checkpoint salts tell a re-attached name apart.
        self._attach_ids: dict[str, str] = {}
        # nnengine: the ModelSchema `schema()` built, and programs traced and verified against it,
        # keyed by (template, sorted compile-time kwargs, strict). An attach or detach drops both.
        self._nnengine_schema: Any = None
        self._nnengine_compiled: OrderedDict = OrderedDict()
        # nnengine programs installed on the workers (`register_program`), which plain `generate` requests run.
        self._program_registrations: list = []

        # A speculative step scores several draft tokens per request, so its logits
        # carry several rows per request where the runner scopes each block to one.
        # Refused before anything is built, since the meta build reads these kwargs too.
        if kwargs.get("speculative_config") is not None:
            raise NotImplementedError(
                "speculative_config is not supported on an nnsight engine: a "
                "speculative step scores several draft tokens per request, and "
                "interventions are scoped to one logits row and one sampled token "
                "per request. Drop speculative_config to trace, or use vLLM "
                "directly for that run."
            )
        # Each tensor-parallel rank then samples only the requests it owns, so
        # the logits its sampler is handed are not this step's rows.
        if kwargs.get("enable_batch_sharded_sampling"):
            raise NotImplementedError(
                "enable_batch_sharded_sampling is not supported on an nnsight "
                "engine: each rank samples a slice of the batch, and a block's "
                "logits are scoped to the whole of it. Drop it to trace."
            )
        # vLLM's data-parallel client sends a utility call to every engine but
        # returns only the first engine's reply, and the collect is one.
        if kwargs.get("data_parallel_size", 1) > 1:
            raise NotImplementedError(
                "data_parallel_size > 1 is not supported on an nnsight engine: vLLM "
                "returns only the first engine's reply to the call that brings a "
                "request's saved values back, so a request on any other engine "
                "would come back without them. Use tensor_parallel_size, or one "
                "VLLM per GPU."
            )

        # Model-parallel init has to happen before `Meta.__init__` opens its
        # meta-device context: vLLM builds real rank tensors here and later calls
        # `.tolist()` on them, which a meta tensor cannot serve.
        if not torch.distributed.is_initialized():
            self._init_distributed()
            self._owns_distributed = True
            # Tear down only the group nnsight brought up — not one already running,
            # and not once per construction (atexit does not dedupe).
            atexit.register(VLLM._cleanup_distributed)

        # A vLLM parallel layer called ad hoc — a logit lens — takes and returns
        # one rank's piece, where the caller is holding whole tensors.
        # `ParallelEnvoy` puts that right; a caller passing `envoys` of their own
        # replaces it wholesale.
        from .envoys import parallel_envoys

        kwargs.setdefault("envoys", parallel_envoys())

        super().__init__(*args, **kwargs)

    @staticmethod
    def _init_distributed() -> None:
        """Bring up a single-rank gloo process group on a free local port."""
        import socket

        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        init_distributed_environment(1, 0, f"tcp://127.0.0.1:{port}", 0, backend="gloo")
        with set_current_vllm_config(VllmConfig()):
            initialize_model_parallel(
                tensor_model_parallel_size=1, pipeline_model_parallel_size=1
            )

    @staticmethod
    def _cleanup_distributed() -> None:
        from vllm.distributed import (
            destroy_distributed_environment,
            destroy_model_parallel,
        )

        for teardown in (destroy_model_parallel, destroy_distributed_environment):
            try:
                teardown()
            except Exception:
                pass

    @eproperty(description="pre-sampling logits for this step")
    def logits(self, value: Any) -> Any:
        """The logits for this request's step, before sampling.

        A hookable run-level value like a module's ``.output`` — reading it parks the
        worker until the engine produces this step's logits; writing it swaps them.
        Under ``tracer.iter`` each pass sees the next decoded step's logits::

            with model.trace("Hello", temperature=0.0) as tracer:
                logits = model.logits.save()
        """
        return value

    @eproperty(description="token ids drawn from logits this step")
    def samples(self, value: Any) -> Any:
        """The token ids the sampler drew from [`logits`][nnsight.modeling.vllm.vllm.VLLM.logits] for this step.

        Read or edit them inside a trace; setting them replaces the tokens the engine
        continues generation from — force a token::

            with model.trace("Hello", temperature=0.0, max_tokens=3) as tracer:
                for _ in tracer.iter[:3]:
                    model.samples = torch.zeros_like(model.samples)  # feed token 0
        """
        return value

    @staticmethod
    @contextlib.contextmanager
    def _meta_device():
        """Let the meta tree build on a node with no GPU.

        Constructing the tree makes vLLM pick an attention backend, which probes
        the GPU's compute capability to choose a flash-attention version. The tree
        is only ever read for its structure — a client never runs a forward — so on
        a GPU-less node that probe is answered with a stand-in. A node with a real
        GPU (a server) answers it itself, so nothing is faked there. A truly
        CPU-only host (no CUDA at all) selects a CPU backend that never probes, so
        this is a no-op there too.
        """
        if torch.cuda.is_available():
            yield
            return
        from unittest import mock

        with mock.patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            yield

    @staticmethod
    @contextlib.contextmanager
    def _meta_values():
        """Let a constructor read back a tensor it just built, on a device that holds no values.

        The tree is built on meta, where a tensor has a shape and nothing in
        it. A few of vLLM's models compute a small table while constructing and
        read it straight back as a list: BLOOM, MPT and Falcon hand their ALiBi
        slopes to the attention layer that way. ``tolist`` on a meta tensor
        raises, which made those models unbuildable here; within this context it
        answers with zeros of the tensor's shape. The tree is only ever read for
        its structure, and the engine's worker builds the model for real and
        computes the real table.
        """
        from unittest import mock

        real = torch.Tensor.tolist

        def tolist(tensor: torch.Tensor) -> Any:
            if not tensor.is_meta:
                return real(tensor)
            zero = 0.0 if tensor.is_floating_point() else 0

            def zeros(shape: tuple) -> Any:
                return zero if not shape else [zeros(shape[1:]) for _ in range(shape[0])]

            return zeros(tuple(tensor.shape))

        with mock.patch.object(torch.Tensor, "tolist", tolist):
            yield

    @staticmethod
    @contextlib.contextmanager
    def _meta_weights() -> Iterator[None]:
        """Skip the loader's weight post-processing while it builds the meta tree.

        After loading, vLLM's loader converts weights to their kernels' formats
        (``process_weights_after_loading``) and, for online quantization such as
        ``quantization="fp8"``, first quantizes the layers it deferred
        (``finalize_layerwise_processing``). Both read values, which a meta tensor
        does not have: compressed-tensors FP8 requantization calls
        ``Tensor.item()``, and re-tying an ``lm_head`` the checkpoint ships for a
        config with tied embeddings copies both weights to the CPU to compare
        them. The steps rewrite, add or delete parameters and buffers and never
        change the module tree, and the engine's worker runs them on the real
        weights.

        Each patched step no-ops only for a meta build and calls through
        otherwise. ``finalize_layerwise_processing`` takes no device and runs
        outside ``with target_device:``, so a model with at least one parameter
        and every parameter on meta counts as a meta build; a real online load
        materializes at least its embeddings before this step.
        """
        from unittest import mock  # lazy: only needed while building a meta tree

        from vllm.model_executor.model_loader import (  # lazy: vLLM is optional
            base_loader,
        )

        process = base_loader.process_weights_after_loading
        finalize = base_loader.finalize_layerwise_processing

        def process_unless_meta(
            model: torch.nn.Module,
            model_config: Any,
            target_device: torch.device | str,
        ) -> None:
            if torch.device(target_device).type != "meta":
                process(model, model_config, target_device)

        def finalize_unless_meta(
            model: torch.nn.Module, model_config: Any
        ) -> None:
            params = list(model.parameters())
            if not params or not all(param.is_meta for param in params):
                finalize(model, model_config)

        with mock.patch.object(
            base_loader, "process_weights_after_loading", process_unless_meta
        ), mock.patch.object(
            base_loader, "finalize_layerwise_processing", finalize_unless_meta
        ):
            yield

    def _load_meta(self, repo_id: str, **kwargs: Any) -> "Module":
        from vllm.config import set_current_vllm_config
        from vllm.engine.arg_utils import EngineArgs
        from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
        from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader
        from vllm.tokenizers import cached_tokenizer_from_config

        # The meta tree only needs the architecture, so build it single-rank
        # regardless of the parallelism the real engine will use.
        kwargs = {
            **kwargs,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            # Sub-groups of the TP ranks; meaningless — and refused — at tp=1.
            "decode_context_parallel_size": 1,
        }

        with self._meta_device():
            vllm_config = EngineArgs(model=repo_id, **kwargs).create_engine_config()
            vllm_config.load_config.device = "meta"

            with set_current_vllm_config(vllm_config):
                loader = DummyModelLoader(vllm_config.load_config)
                # DummyModelLoader still fills its dummy weights; the tree is only
                # needed for its structure, so skip the fill entirely.
                loader.load_weights = lambda *args, **kwargs: None
                with self._meta_values(), self._meta_weights():
                    model = loader.load_model(vllm_config, vllm_config.model_config)

        # Rotary embeddings are cached globally by config, so a meta-built entry
        # would be handed to the real engine on dispatch.
        _ROPE_DICT.clear()

        self.hf_config = vllm_config.model_config.hf_config
        self.tokenizer = cached_tokenizer_from_config(vllm_config.model_config)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        return model

    # The worker class vLLM instantiates in each of its processes; it installs the
    # nnsight model runner, which is what deserializes and runs the blocks.
    _WORKER_CLS = "nnsight.modeling.vllm.workers.GPUWorker.NNsightGPUWorker"

    # A ready module (the worker-side runner wrapping the module vLLM already
    # loaded) takes the base `_wrap` path: nothing to build — no engine, no
    # meta tree; the caller sets the tokenizer.

    def _load(self, repo_id: str, **kwargs: Any) -> "Module":
        # A lazily built model already has its meta tree — `Meta.__init__` built one
        # to write interventions against — and `_update` is about to re-point the
        # envoy tree at whatever comes back. Building a second, structurally
        # identical tree here only costs a full architecture instantiation and
        # repopulates the global rope cache that `_load_meta` then has to clear
        # again. `dispatch=True` skips `__init__`'s build and arrives here with
        # nothing, so it still builds.
        meta_model = self.__dict__.get("_module")
        if meta_model is None:
            meta_model = self._load_meta(repo_id, **kwargs)

        # A traced prompt has to be prefilled in one forward: chunked prefill
        # would hand a block a slice of its prompt one step and the rest the
        # next, and vLLM discards the sample of every chunk but the last. Off
        # unless asked for; with it off a prompt that does not fit a step's token
        # budget waits for the next step rather than being split (vLLM raises
        # the budget to max_model_len so one prompt always fits). A caller who
        # turns it on is told, per request, when a prompt was chunked.
        kwargs.setdefault("enable_chunked_prefill", False)
        # A prefix-cached token is served from the KV cache without a forward
        # pass, so no hook fires for it and a block sees a short activation with
        # no error. A trace flags its own requests to be recomputed, but an
        # installed edit runs on every request, including ones nnsight never
        # submitted and cannot flag, and only the engine's scheduler decides. So
        # off unless asked for; editing an engine that has it on warns.
        kwargs.setdefault("enable_prefix_caching", False)

        if self.taps:
            # vLLM's breakable graphs are what let a Python callable run at a
            # point of every replay (see `.interleaver`). Without them a tap
            # records nothing and a graph engine would serve no location at all,
            # so refuse here rather than at the first trace.
            try:
                import vllm.compilation.breakable_cudagraph  # noqa: F401
            except ImportError as error:
                raise NotImplementedError(
                    "taps need vLLM's breakable CUDA graphs "
                    "(vllm.compilation.breakable_cudagraph), which this vLLM "
                    "does not have. Upgrade vLLM, or drop `taps` for the eager engine."
                ) from error
            self.taps = self._resolve_taps(meta_model)
            # The flag is read by the worker processes, which inherit the environment.
            os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
            # Breakable graphs are piecewise ones: a full graph is an ordinary
            # recording that no tap is registered in. A caller's own setting wins.
            compilation = kwargs.setdefault("compilation_config", {})
            if isinstance(compilation, dict):
                compilation.setdefault("cudagraph_mode", "PIECEWISE")
            kwargs["additional_config"] = {
                **(kwargs.get("additional_config") or {}),
                "nnsight_taps": list(self.taps),
            }

        # Graph replay is what `taps` buy, and what an eager engine forgoes, so
        # the engine's mode follows from whether there are taps; a caller who
        # asks for the opposite is told rather than crashed on a duplicate kwarg.
        asked = kwargs.pop("enforce_eager", None)
        if asked is not None and bool(asked) == bool(self.taps):
            raise ValueError(
                f"enforce_eager={asked!r} contradicts taps={list(self.taps)!r}: "
                "a tapped engine replays CUDA graphs, an untapped one runs eagerly "
                "so every location is served. Drop enforce_eager, or change taps."
            )

        # The real engine brings up its own process group; the one __init__ made
        # to build the meta tree would collide with it. Only tear down a group this
        # construction created — never one the caller already had running.
        if self._owns_distributed:
            self._cleanup_distributed()

        # The workers read these from the environment, which they inherit when
        # the engine below starts them. Set here rather than in `__init__`: a
        # worker wraps its loaded module in a `VLLM` of its own, which must not
        # change them, and a second engine built before this one starts must
        # not change them for this one. The run id names this engine's
        # tensor-parallel writes apart from another engine's in the same
        # directory (see `store.put`).
        if self._export_dir is not None:
            os.environ[EXPORT_DIR] = self._export_dir
        os.environ[EXPORT_RUN] = secrets.token_hex(8)
        # Ray starts a worker on another node with only the variables vLLM
        # copies, which are named by prefix; ours are not among them.
        copied = os.environ.get("VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", "")
        if "NNSIGHT_VLLM_" not in copied.split(","):
            os.environ["VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY"] = ",".join(filter(None, [copied, "NNSIGHT_VLLM_"]))

        if self._async_engine:
            self.vllm_entrypoint = self._load_async(repo_id, **kwargs)
        else:
            self.vllm_entrypoint = self._load_sync(repo_id, **kwargs)

        return meta_model

    def _resolve_taps(self, module: "Module") -> tuple[str, ...]:
        """Expand the tap patterns into full locations on the module tree.

        A pattern is a module path relative to the model with ``.input`` or
        ``.output`` on the end, ``*`` standing for one path segment:
        ``"model.layers.*.output"`` is every decoder layer's output. Resolved
        against the torch module rather than the envoy tree, which on
        ``dispatch=True`` is not built yet; the paths are the same.
        """
        names = [name for name, _ in module.named_modules() if name]
        taps = []
        for tap in self.taps:
            # A source op — "<module>.source.<op>.output" — is an operation inside
            # the module's forward. The module part resolves here; the op is
            # checked on the worker, which is where the forward's source is read.
            prefix, sourced, rest = tap.partition(".source.")
            if sourced:
                op, _, side = rest.rpartition(".")
            else:
                prefix, _, side = tap.rpartition(".")
                op = None
            pattern = re.escape(prefix).replace(r"\*", r"[^.]+")
            matched = [name for name in names if re.fullmatch(pattern, name)]
            sides = ("input", "output") if sourced else ("input", "output", "kernel")
            if side not in sides or not matched or (sourced and not op):
                raise ValueError(
                    f"Tap {tap!r} names no module. A tap is a module path ending in "
                    ".input or .output, where * stands for one path segment — "
                    "'model.layers.*.output' for every decoder layer's output — "
                    "an operation inside a module's forward, "
                    "'model.layers.10.self_attn.source.qkv_split_0.output', or a "
                    "module's kernel sites, 'model.layers.*.self_attn.attn.kernel'."
                )
            # Under the worker's root envoy, which is built with Envoy's default
            # path — the client's own is not set yet on `dispatch=True`.
            for name in matched:
                taps.append(f"model.{name}.source.{op}.{side}" if sourced else f"model.{name}.{side}")
        return tuple(taps)

    def _load_sync(self, repo_id: str, **kwargs: Any) -> Any:
        from vllm import LLM

        from .engines.engine import NNsightLLMEngine

        llm = LLM(
            repo_id,
            worker_cls=self._WORKER_CLS,
            # Hooks cannot fire inside a captured CUDA graph, which freezes the
            # ops it replays — unless the engine has taps, which are recorded
            # into the graph and replayed with it.
            enforce_eager=not self.taps,
            **kwargs,
        )
        # step() collects each finished request's saves; see NNsightLLMEngine.
        llm.llm_engine.__class__ = NNsightLLMEngine
        llm.llm_engine.nnsight_owed = set()
        llm.llm_engine.nnsight_edits = self._installed_edits
        return llm

    def _load_async(self, repo_id: str, **kwargs: Any) -> Any:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        # AsyncLLM runs its own output-handler loop rather than a synchronous
        # step(), so saves are collected by the streaming backend instead (see
        # nnsight.modeling.vllm.async_backend), and no engine subclass is needed.
        engine_args = AsyncEngineArgs(
            model=repo_id,
            worker_cls=self._WORKER_CLS,
            enforce_eager=not self.taps,
            **kwargs,
        )
        return AsyncLLM.from_engine_args(engine_args)

    def _batch_size(self, *inputs: Any, **kwargs: Any) -> int:
        """Number of batch rows an invoke contributes — one request, so one row.

        Keyword arguments are sampling settings rather than data, so an invoke with
        only kwargs contributes nothing and sees the whole batch.
        """
        return 1 if inputs else 0

    def _batch(self, invokes: list[tuple], fn: Any) -> tuple:
        """Turn each invoke into one vLLM request.

        Unlike a stacked-tensor model there is nothing to pad or combine: the
        engine batches requests itself, so this only converts each invoke's input
        into a prompt and its kwargs into that request's ``SamplingParams``.

        Returns:
            ``((prompts, params, lora_requests), {})`` for the traced call.
        """
        from vllm import SamplingParams

        prompts, params, lora_requests = [], [], []
        for inputs, kwargs in invokes:
            kwargs = dict(kwargs)
            # Noted before it is taken out: an adapter this invoke named, `None`
            # included, is not the trace's to fill in (see `_attach_mediators`).
            named_adapter = {"lora_request"} & kwargs.keys()
            lora_requests.append(kwargs.pop("lora_request", None))
            prompts.append(self._salted(self._prompt(*inputs)))
            # Which installed edits this request runs — nnsight's, not a sampling
            # setting; it rides `extra_args` (see `_attach_mediators`).
            edits = kwargs.pop("edits", None)
            param = SamplingParams(**kwargs)
            # Which settings this invoke named, for `_attach_mediators` to leave
            # alone. Recorded rather than inferred: the value a caller passed
            # cannot be told from the one it would have had by default, and half
            # of vLLM's defaults are the obvious thing to type.
            param.nnsight_named = frozenset(kwargs) | named_adapter | ({"edits"} if edits is not None else set())
            param.nnsight_edits = self._edit_names(edits)
            params.append(param)

        return (prompts, params, lora_requests), {}

    def _prompt(self, *inputs: Any) -> Any:
        """Convert one invoke's input into a vLLM prompt.

        Accepts a string, a list of token ids, a tokenizer's output, or one
        of vLLM's own prompt dicts (``TokensPrompt``, ``TextPrompt``, and the
        multimodal forms). A request is one sequence, so anything carrying several
        prompts is rejected here rather than silently generating from the first.
        """
        from vllm.inputs import TokensPrompt

        if len(inputs) != 1:
            raise ValueError(
                f"Each invoke takes exactly one prompt, got {len(inputs)}. "
                "Use a separate tracer.invoke(...) per prompt."
            )
        prompt = inputs[0]

        # `Mapping`, not `dict`: a tokenizer hands back a `BatchEncoding`, which is
        # a `UserDict` and so fails an `isinstance(..., dict)` test, which would put
        # the tokenizer-output path below out of an actual tokenizer's reach.
        if isinstance(prompt, Mapping):
            # That output is ours to convert. Anything else is one of vLLM's own
            # prompt dicts — `TypedDict`s, so plain dicts at runtime — and the
            # engine knows them better than we do. Taking one of those for tokenizer
            # output turns `TokensPrompt(...)` into `KeyError: 'input_ids'`.
            if "input_ids" in prompt:
                return self._tokenized_prompt(prompt)
            return prompt
        if isinstance(prompt, str):
            return prompt
        if isinstance(prompt, (list, tuple)):
            if not prompt:
                raise ValueError("Empty prompt")
            if isinstance(prompt[0], int):
                return TokensPrompt(prompt_token_ids=list(prompt))
            raise ValueError(
                "Multiple prompts per invoke are not supported. "
                "Use a separate tracer.invoke(...) per prompt."
            )
        return prompt

    @staticmethod
    def _salted(prompt: Any) -> Any:
        """``prompt`` with a random prefix-cache salt, unless it names its own.

        A block may edit activations, and the key/value blocks its request
        fills then hold the edited values. vLLM registers a request's blocks
        in the prefix cache under a hash of its tokens, so with prefix caching
        on, another request with the same prompt would be served them. vLLM
        mixes a prompt's ``cache_salt`` into that hash: with a salt no other
        request has, the blocks serve this request's own decode steps and no
        one else's prompt.
        """
        if isinstance(prompt, str):
            prompt = {"prompt": prompt}
        if isinstance(prompt, Mapping) and "cache_salt" not in prompt:
            prompt = {**prompt, "cache_salt": secrets.token_hex(16)}
        return prompt

    def _tokenized_prompt(self, inputs: Any) -> Any:
        """Convert a tokenizer's ``{input_ids, attention_mask}`` output to a prompt.

        vLLM has no padding to mask — a request is exactly its own tokens — so a
        mask, if given, selects which ids survive.
        """
        from vllm.inputs import TokensPrompt

        input_ids = inputs["input_ids"]
        mask = inputs.get("attention_mask")

        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        if isinstance(mask, torch.Tensor):
            mask = mask.tolist()

        if not input_ids:
            raise ValueError("Empty prompt")
        # A tokenizer emits [[ids]] for one prompt and [ids] when unbatched.
        if isinstance(input_ids[0], list):
            if len(input_ids) > 1:
                raise ValueError(
                    "Multiple prompts per invoke are not supported. "
                    "Use a separate tracer.invoke(...) per prompt."
                )
            input_ids = input_ids[0]
            mask = mask[0] if mask else None

        if mask is not None:
            input_ids = [i for i, m in zip(input_ids, mask) if m != 0]

        return TokensPrompt(prompt_token_ids=input_ids)

    @staticmethod
    def _sampling_kwargs(kwargs: dict) -> dict:
        """A copy of `kwargs` with generation length spelled the way vLLM spells it.

        vLLM's is ``max_tokens``; ``max_new_tokens`` is what the rest of nnsight
        spells it, and is accepted on trace and generate alike, rewritten before it
        reaches SamplingParams — where an unknown keyword raises rather than being
        quietly ignored. The copy is what lets a caller pass its own dict through
        twice (``generate`` hands one to ``trace`` and keeps the original).
        """
        kwargs = dict(kwargs)
        if "max_new_tokens" in kwargs and "max_tokens" not in kwargs:
            kwargs["max_tokens"] = kwargs.pop("max_new_tokens")
        return kwargs

    def trace(self, *inputs: Any, **kwargs: Any) -> Any:
        from .tracer import VLLMTracer

        kwargs = self._sampling_kwargs(kwargs)

        # `serve=url` runs the trace on a remote nnsight-serve engine; `api_key`
        # rides along with it. Pop both before they reach the base trace.
        serve = kwargs.pop("serve", None)
        api_key = kwargs.pop("api_key", None)

        # A tracer whose worker-building the async/serve backends can call without
        # running a forward (VLLMTracer.prepare). Keeps the base tracer untouched.
        kwargs.setdefault("tracer_cls", VLLMTracer)
        if serve is not None and kwargs.get("backend") is None:
            from .serve.backend import LocalServeBackend

            kwargs["backend"] = LocalServeBackend(self, serve, api_key=api_key)
        # On an async engine the trace streams its outputs; the backend submits the
        # request and yields them, in place of running the forward here.
        elif (
            self._async_engine
            and kwargs.get("backend") is None
            and not kwargs.get("remote")
        ):
            from .async_backend import AsyncVLLMBackend

            kwargs["backend"] = AsyncVLLMBackend(self)
        # The traced call is the engine request, not the meta module's forward:
        # the module here has no weights to run.
        kwargs.setdefault("fn", self._call)
        return super().trace(*inputs, **kwargs)

    def scan(self, *args: Any, **kwargs: Any) -> Any:
        """Refuse: there is no local forward for a fake-tensor pass to run.

        [`scan`][nnsight.modeling.mixins.meta.Meta.scan] reads shapes by running the
        model's own forward under a fake-tensor mode, on the meta module, with no
        weights. Here that module is a client-side shell: the forward runs in the
        engine's worker, on real weights, under ``torch.inference_mode``. Refused
        up front rather than at the engine, which would build itself and then ask
        a fake mode to run a request it can't fake.
        """
        raise NotImplementedError(
            "scan is unavailable on vLLM: it runs the model's forward under a "
            "fake-tensor mode to propagate shapes, and there is no forward here to "
            "run — the engine's worker runs the real one, under "
            "torch.inference_mode. Trace a prompt and read the shapes off the "
            "activations it serves."
        )

    def edit(
        self,
        *,
        name: str | None = None,
        cache: bool = True,
        inplace: bool = True,
        serve: str | None = None,
        api_key: str | None = None,
        backend: Any = None,
        _form: str = "auto",
    ) -> Any:
        """Install a block on the engine, to run for every request it handles.

        The vLLM form of [`Envoy.edit`][nnsight.intervention.envoy.Envoy.edit].
        An ordinary edit is replayed by the envoy that stores it, which here is
        the client — where there are no weights, so it would never run. This
        sends the block to the engine instead, where every request afterwards
        gets its own copy: requests you trace, and requests submitted by
        something that has never heard of nnsight.

        What the block saves comes back on that request's output, as
        ``output.saves`` — the same place a trace's values arrive. For a request
        you are tracing, read it through ``tracer.result.saves``.

        The block is written like a trace body against the same envoy tree. It
        belongs to no particular request, so there is nothing to
        ``tracer.invoke(...)``.

        Installing it runs it alone on three short prompts. A block in the
        vectorized form (see [`nnsight.modeling.vllm.vectorized`][nnsight.modeling.vllm.vectorized])
        then runs once per engine step for every request running it; any other
        block runs once per request and takes any Python, with a warning naming
        the line outside the form. Either way the block reads and writes the same
        values; the form changes only how many times it runs.

        Args:
            name: What requests may address this edit by. A request that passes
                ``edits=[...]`` (to ``trace``, ``invoke`` or a plain ``generate``)
                runs the named edits it lists **and every edit installed without
                a name**; a request that passes nothing runs every edit. A name
                is a tag rather than a key — two edits may share one, and both
                run when it is asked for. A request naming an edit nothing is
                installed under fails rather than quietly running nothing.
            cache: Only matters on an engine built with
                ``enable_prefix_caching=True``. A request is served cached
                key/value blocks only from requests that ran the same edits,
                and the block then sees only the rows after the cached prefix.
                That suits a block that reads the prompt's last token or the
                generated tokens and writes every token alike. Pass ``False``
                for one that reads earlier prompt positions or writes only at
                some positions or steps: a request running it recomputes its
                whole prompt and shares blocks with no other request. See
                [`nnsight.modeling.vllm.registration`][nnsight.modeling.vllm.registration].
                No effect with ``serve``, where every request is a trace and
                recomputes its prompt already.
            inplace: Only ``True``. An edit here lives on the engine every caller
                shares, so unlike the local form there is no copy to edit
                instead.
            serve: An nnsight-serve URL to install the block on, the counterpart
                of ``trace(..., serve=url)``. Without it the block goes to this
                process's own engine.
            api_key: Sent as the ``ndif-api-key`` header alongside ``serve``.
            backend: Optional backend for the underlying trace.
            _form: For measuring the forms apart, a key of
                [`FORMS`][nnsight.modeling.vllm.registration.FORMS]: ``"auto"``
                (the default, above), ``"request"`` (once per request, no check),
                ``"vectorized"`` (a block outside the form raises a
                ``RuntimeError`` naming `NotVectorizable` at the ``with`` exit), or
                ``"batched"`` (a block written over the whole step's group through
                ``tracer.batch``; see [`nnsight.modeling.vllm.batched`][nnsight.modeling.vllm.batched]).

        Returns:
            ``(tracer, edit)`` — the tracer, whose ``iter``/``all`` is what lets
            the block follow a request across its generated tokens rather than
            seeing only the prefill; and the handle to
            [`clear`][nnsight.modeling.vllm.registration.Registration.clear] it
            with. [`clear_edits`][nnsight.modeling.vllm.vllm.VLLM.clear_edits]
            clears every one still installed.

        Examples:
            Read one layer out of everything the engine runs::

                >>> with model.edit() as (tracer, edit):     # doctest: +SKIP
                ...     hidden = model.model.layers[16].output[0].save()
                >>> outputs = model.generate(prompts, max_tokens=5)  # doctest: +SKIP
                >>> outputs[3].saves["hidden"]               # doctest: +SKIP
                >>> edit.clear()                             # doctest: +SKIP

            Against a served engine, from a client with no GPU::

                >>> with model.edit(serve="http://host:8000") as (tracer, edit):
                ...     model.model.layers[16].output[0][:] = 0  # doctest: +SKIP

            Named, so a request can choose::

                >>> with model.edit(name="probe") as (tracer, edit):  # doctest: +SKIP
                ...     score = model.model.layers[16].output[0][-1].norm().save()
                >>> with model.edit(name="steer") as (tracer, edit2):  # doctest: +SKIP
                ...     model.model.layers[8].output[0][:] += v
                >>> outputs = model.generate(prompts, max_tokens=5, edits=["probe"])  # doctest: +SKIP
                >>> outputs[0].saves["score"]     # the probe ran; the steer did not
        """
        from .registration import FORMS, RegisteringTracer

        if not inplace:
            raise ValueError(
                "a vLLM edit is installed on the engine itself, which every "
                "caller shares — there is no copy to edit instead. Drop "
                "inplace=False, or trace the requests you want to change."
            )
        if name is not None and not isinstance(name, str):
            raise TypeError(f"edit name must be a string, got {type(name).__name__}")
        if _form not in FORMS:
            raise ValueError(f"_form={_form!r} is not one of {sorted(FORMS)}")
        return RegisteringTracer(
            self,
            backend=backend,
            serve=serve,
            api_key=api_key,
            name=name,
            cache=cache,
            form=_form,
        )

    @staticmethod
    def _edit_names(edits: Any) -> list[str] | None:
        """Normalize an ``edits=`` argument: ``None`` means every edit; else a list of names."""
        if edits is None:
            return None
        if isinstance(edits, str):
            raise TypeError(
                f"edits= takes a list of edit names, not a string; write edits=[{edits!r}]"
            )
        names = list(edits)
        for name in names:
            if not isinstance(name, str):
                raise TypeError(f"edit names are strings, got {type(name).__name__}: {name!r}")
        return names

    def _check_edit_names(self, edits: list[str] | None) -> None:
        """Raise ``ValueError`` for an unknown edit name when this process holds the engine.

        When ``self.vllm_entrypoint`` is present, ``self._installed_edits`` tracks
        every edit installed on the engine and unknown names fail before the
        request is submitted. On an undispatched meta model (such as a
        ``serve=url`` client, whose edits are installed on the server over HTTP),
        ``self.vllm_entrypoint`` is ``None`` and ``Requests.add`` in the worker
        validates ``extra_args["nnsight_edits"]`` when the request arrives.
        """
        if edits is None or self.vllm_entrypoint is None:
            return
        installed = {edit.name for edit in self._installed_edits if edit.name is not None}
        unknown = [name for name in edits if name not in installed]
        if unknown:
            raise ValueError(
                f"edits={edits!r} names {unknown!r}, but no edit is installed under "
                f"that name (installed: {sorted(installed)!r}). Install it with "
                "model.edit(name=...), or drop it from the list."
            )

    def clear_edits(self) -> None:
        """Clear every edit still installed on the engine.

        The local form drops a list held on the envoy; here each edit lives on
        the workers, so each is cleared through its own handle — which means this
        is synchronous-engine only, like `clear` itself. Use `aclear_edits` on an
        async engine, where it raises rather than half-clearing.
        """
        for edit in list(self._installed_edits):
            edit.clear()

    async def aclear_edits(self) -> None:
        """`clear_edits`, awaited — the async engine's form.

        A separate method rather than a `clear_edits` that returns something
        awaitable on an async engine: a coroutine nobody awaits never runs at
        all, so the sync-looking call would leave every edit installed and say
        nothing. That is the failure `registration.rpc` refuses, and it is worth
        refusing here too — `clear`/`aclear` already come in this pair.
        """
        for edit in list(self._installed_edits):
            await edit.aclear()

    def attach(
        self,
        name: str,
        module: torch.nn.Module,
        rows: str | None = None,
        serve: str | None = None,
        api_key: str | None = None,
    ) -> Any:
        """Add a module of your own to the engine's model, as ``model.<name>``.

        A module referenced from a block (a probe, an SAE) is copied into
        every request, so no two requests hold the same one and none of its
        calls can be shared. An attached module is sent to the engine once,
        with its weights, and is held in the model's tree on every worker; a
        block calls it as it calls any module of the model::

            >>> model.attach("probe", torch.nn.Linear(4096, 2))       # doctest: +SKIP
            >>> with model.trace(prompt):                             # doctest: +SKIP
            ...     out = model.model.layers[20].output
            ...     score = model.probe((out[0] + out[1])[-1:].float()).save()

        Synchronous-engine only, like `edit`'s plain ``with``; use `aattach` on
        an async engine. With ``serve``, the module goes to that nnsight-serve
        engine and this model, which needs no engine of its own, gets its envoy.
        There it is private to this client's `owner` key: the server holds it
        under a name of its own choosing, which only this owner's requests
        reach, and `detach`es it once the owner stops checking in. Attached
        with the server's ``--admin-key`` as ``api_key``, it is shared under
        ``name`` with every client instead.

        Args:
            name: The attribute it is reached by. Must be free on the model.
            module: The module. Each worker moves it to its device; its dtype
                is left as it is.
            rows: How its calls treat rows, for sharing one call between the
                requests of an engine step (see
                [`Coalescer.register`][nnsight.intervention.coalesce.Coalescer.register]).
                ``None``: nothing is stated. Its calls and its children's are
                shared only when the module's class is one the engine shares
                (``nn.Linear``, ``nn.LayerNorm``, ...), as the model's are.
                ``"token"``: every call of it computes each output row from its
                own input row, and is shared. ``"span"``: it reduces over each
                request's own rows; a block calls ``module(rows)`` and it is
                run as ``module(rows, sizes=[n_1, ..., n_K])``, returning one
                item per request.
            serve: An nnsight-serve URL to attach the module on, as for `edit`.
            api_key: Sent as the ``ndif-api-key`` header alongside ``serve``.

        Returns:
            The module's envoy, ``model.<name>``.
        """
        payload = self._attachable(name, module, rows, serve)
        if serve is None:
            from .registration import rpc

            try:
                rpc(self, "nnsight_attach", name, payload, rows)
            except BaseException:
                # Undone on the ranks where it went in, so no rank keeps it alone.
                with contextlib.suppress(Exception):
                    rpc(self, "nnsight_detach", name)
                raise
            return self._attached_as(name, name, module, None, None)
        from .serve import http

        http.keep_alive(serve, self.owner, api_key)
        reply = http.post(serve, _attach_path(name, rows), payload, api_key, self.owner)
        raise_deferred(reply["error"])
        return self._attached_as(name, reply["name"], module, serve, api_key)

    async def aattach(
        self,
        name: str,
        module: torch.nn.Module,
        rows: str | None = None,
        serve: str | None = None,
        api_key: str | None = None,
    ) -> Any:
        """`attach`, awaited: the async engine's form."""
        payload = self._attachable(name, module, rows, serve)
        if serve is None:
            from .registration import arpc

            try:
                await arpc(self, "nnsight_attach", name, payload, rows)
            except BaseException:
                with contextlib.suppress(Exception):
                    await arpc(self, "nnsight_detach", name)
                raise
            return self._attached_as(name, name, module, None, None)
        from .serve import http

        http.keep_alive(serve, self.owner, api_key)
        reply = await http.apost(serve, _attach_path(name, rows), payload, api_key, self.owner)
        raise_deferred(reply["error"])
        return self._attached_as(name, reply["name"], module, serve, api_key)

    def _attached_as(self, name: str, held: str, module: torch.nn.Module, serve: str | None, api_key: str | None) -> Any:
        """Add ``model.<name>`` for a module the engine holds as ``held``.

        An nnsight-serve server holds an owner's module under a name of its own
        and maps ``name`` to it for that owner's blocks (`GPUModelRunner.owned`).
        """
        self._attached[name] = (held, serve, api_key)
        self._attach_ids[name] = secrets.token_hex(8)
        envoy = self._add_envoy(name, module)
        self._forget_programs(name)
        return envoy

    def published(self, serve: str, api_key: str | None = None) -> list[str]:
        """Add the envoys of the modules an nnsight-serve operator published, and return their names.

        A published module is shared by every client of the server; a block
        calls it as ``model.<name>`` once this has run. Only its structure
        comes here, on the meta device: the weights stay on the server.
        """
        import base64

        from ...intervention.serialization import loads
        from .serve import http

        modules = http.post(serve, "/v1/nnsight/published", api_key=api_key, owner=self.owner)["modules"]
        added = []
        for name, payload in modules.items():
            if name not in self._attached:
                self._attached_as(name, name, loads(base64.b64decode(payload)), serve, api_key)
                added.append(name)
        return added

    def detach(self, name: str) -> None:
        """Take out a module `attach` added, on the engine and here.

        A request already running keeps the module it started with; a request
        submitted after this cannot reach it. Clear any edit that calls the
        module first: from then on its calls fail.
        """
        held, serve, api_key = self._attached[name]
        if serve is None:
            from .registration import rpc

            rpc(self, "nnsight_detach", held)
        else:
            from .serve import http

            http.post(serve, f"/v1/nnsight/attach/{held}/detach", api_key=api_key, owner=self.owner)
        self._detached(name)

    async def adetach(self, name: str) -> None:
        """`detach`, awaited: the async engine's form."""
        held, serve, api_key = self._attached[name]
        if serve is None:
            from .registration import arpc

            await arpc(self, "nnsight_detach", held)
        else:
            from .serve import http

            await http.apost(serve, f"/v1/nnsight/attach/{held}/detach", api_key=api_key, owner=self.owner)
        self._detached(name)

    def _detached(self, name: str) -> None:
        del self._attached[name]
        del self._attach_ids[name]
        self._remove_envoy(name)
        self._forget_programs(name)

    def _forget_programs(self, name: str) -> None:
        # The module tree changed at ``name``: drop the cached nnengine schema and compiled programs, and clear
        # every registration that binds ``name``, whose workers would otherwise resolve it to whichever module
        # holds the name when a request arrives.
        self._nnengine_schema = None
        self._nnengine_compiled.clear()
        for registration in [r for r in self._program_registrations if name in r.modules]:
            registration.clear()

    def _attachable(self, name: str, module: torch.nn.Module, rows: str | None, serve: str | None = None) -> bytes:
        """Check an `attach` call and serialize its module for the workers."""
        if rows not in (None, "token", "span"):
            raise ValueError(f"rows must be None, 'token' or 'span', got {rows!r}")
        if not isinstance(module, torch.nn.Module):
            raise TypeError(f"attach takes a torch.nn.Module, got {type(module).__name__}")
        # A serve client has no engine to build: the server holds it.
        if not self.dispatched and serve is None:
            self.dispatch()
        # Looked up on the class and the wrapped module: `hasattr(self, name)`
        # would run an envoy property such as `output`.
        taken = hasattr(type(self), name) or name in self.__dict__ or hasattr(self._module, name)
        if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_") or taken:
            raise ValueError(
                f"cannot attach a module as {name!r}: the name has to be an "
                "identifier the model does not already use."
            )
        for part in module.modules():
            if id(part) in self.interleaver.envoys:
                raise ValueError(
                    f"cannot attach a module as {name!r}: it is, or holds, a module "
                    "already in this model's tree. Attach a module of its own, and "
                    "call the model's modules from the block."
                )
            # The id an envoy tree left on a module it serialized would send the
            # module as a reference to that tree's path, without its weights.
            part.__dict__.pop("_persistent_id", None)
        return dumps(module)

    def generate(self, *inputs: Any, **kwargs: Any) -> Any:
        """Generate — as a trace when used as a ``with`` block, plainly when not.

        ``with model.generate(...)`` is `trace`: vLLM has no forward/generate
        split, so the two are the same thing and generation length is
        ``max_tokens`` (``max_new_tokens`` is accepted and rewritten). Read the
        generated tokens through ``model.logits``/``model.samples`` under
        ``tracer.iter``, or through ``tracer.result``.

        Called without a ``with`` block it just runs the engine and hands back
        vLLM's request outputs, so an edit's values — which arrive on the
        output — can be read without reaching past the model for
        ``model.vllm_entrypoint``::

            >>> with model.edit() as (tracer, edit):              # doctest: +SKIP
            ...     hidden = model.model.layers[16].output[0].save()
            >>> outputs = model.generate(prompts, max_tokens=5)   # doctest: +SKIP
            >>> outputs[5].saves["hidden"]                        # doctest: +SKIP

        Which of the two it is comes from the call site — the same test
        [`traceable`][nnsight.intervention.envoy.traceable] makes for a method
        used either way: capturing a block that is not there raises, and that is
        the signal to run plainly.
        """
        from ...tracing.tracer import WithBlockNotFoundError

        tracer = self.trace(*inputs, **kwargs)
        try:
            # Idempotent, and reads the caller's frame from the same depth
            # `__enter__` would — so this only asks the question, and entering
            # the block later still captures normally.
            tracer.capture()
        except WithBlockNotFoundError:
            return self._generate(*inputs, **kwargs)
        return tracer

    def _generate(self, *inputs: Any, **kwargs: Any) -> Any:
        """Run the engine with no block of this caller's own.

        Registered blocks still run — they belong to the engine, not to the
        caller — so their values come back on the outputs this returns.

        Args:
            *inputs: One prompt, or a list of them. Unlike a trace there is no
                invoke to be one-per-request, so a list is simply a batch.
            **kwargs: Sampling settings for the whole batch.
        """
        from vllm import SamplingParams

        if not self.dispatched:
            self.dispatch()

        kwargs = self._sampling_kwargs(kwargs)
        lora_request = kwargs.pop("lora_request", None)
        # Which installed edits these requests run; see `edit`. Rides the same
        # field a trace's block does, so the worker reads it the same way.
        edits = self._edit_names(kwargs.pop("edits", None))
        self._check_edit_names(edits)
        programs = kwargs.pop("programs", None)
        params = SamplingParams(**kwargs)
        if edits is not None:
            params.extra_args = {**(params.extra_args or {}), "nnsight_edits": edits}

        prompts = inputs[0] if len(inputs) == 1 else list(inputs)
        registration = self._registration_for(programs)
        if registration is not None:  # one (prompt, params) per prompt, each salted for the registered program
            bound = [registration.bind(self._prompt(prompt), params) for prompt in self._prompt_list(prompts)]
            prompts, params = [prompt for prompt, _ in bound], [params for _, params in bound]
        if self._async_engine:
            # An async engine has no call that runs to completion, so this cannot
            # hand back outputs — it hands back the await that will. Same shape
            # either way: `outputs = model.generate(...)` on a sync engine,
            # `outputs = await model.generate(...)` on an async one.
            return self._generate_async(prompts, params, lora_request)
        try:
            outputs = self.vllm_entrypoint.generate(
                prompts, params, lora_request=lora_request
            )
        except BaseException:
            self._abort_unfinished()
            raise
        return outputs if registration is None else self._program_outputs(outputs)

    def register_program(
        self, program: Any, *, name: str | None = None, bindings: dict[str, Any] | None = None, strict: bool = True
    ) -> Any:
        """Install an nnengine program on every worker; every plain `generate` request runs it until ``clear()``.

        ``program`` is traced and verified as in `run_program` (from the same
        cache), its ``bindings`` checked and packed once, and the payload
        installed with each worker's ``nnengine_register``, which verifies it
        again. Each request ``model.generate(prompts)`` then submits carries
        the returned `ProgramRegistration`'s id, is salted as the program's
        contract says, and comes back with ``saves``, ``exports`` and
        ``stopped`` as from `run_program`. With several registered, a request
        runs the one ``generate(programs=[name])`` names. Synchronous engine
        only (installing is a ``collective_rpc``).
        """
        from ...nnengine import TraceFallback
        from .nnengine import ProgramRegistration, prepare_registration
        from .registration import rpc

        if not self.dispatched:
            self.dispatch()
        compiled = self._compiled_program(program, strict=strict)
        if isinstance(compiled, TraceFallback):
            raise ValueError(f"Only a verified program can be registered; this one falls back: {compiled}")
        payload, binding_hash, modules = prepare_registration(compiled, bindings, schema=self.schema(), attach_ids=self._attach_ids)
        registration = ProgramRegistration(
            model=self, id=secrets.token_hex(8), name=name, contract=compiled.contract, binding_hash=binding_hash, modules=modules
        )
        rpc(self, "nnengine_register", registration.id, payload)
        self._program_registrations.append(registration)
        return registration

    def _registration_for(self, names: list[str] | None) -> Any:
        # The registered program a plain generate request runs: the named one, else the only one; None with none.
        held = self._program_registrations
        if names is None:
            if len(held) > 1:
                raise ValueError(f"{len(held)} registered programs match; a request runs one, so pass generate(programs=[name])")
            return held[0] if held else None
        if missing := sorted(set(names) - {r.name for r in held}):
            raise ValueError(f"No registered program is named {missing}")
        if len(names) > 1:
            raise ValueError(f"generate(programs={names}) names {len(names)} programs; a request runs one")
        chosen = [r for r in held if r.name in names]
        if len(chosen) > 1:
            raise ValueError(f"{len(chosen)} registered programs are named {names[0]!r}; clear all but one to run it")
        return chosen[0] if chosen else None

    @staticmethod
    def _prompt_list(prompts: Any) -> list:
        # One prompt (a string, a prompt dict, or one list of token ids) as a list of one; a batch as given.
        single = isinstance(prompts, (str, Mapping)) or (isinstance(prompts, list) and bool(prompts) and isinstance(prompts[0], int))
        return [prompts] if single else list(prompts)

    def schema(self) -> Any:
        """The nnengine ``ModelSchema`` of this model, which programs are verified against (see `nnengine.build_model_schema`).

        Built once; `attach` and `detach` change the module tree and drop it.
        """
        from .nnengine import build_model_schema

        if self._nnengine_schema is None:
            self._nnengine_schema = build_model_schema(self, config=self.hf_config)
        return self._nnengine_schema

    def _compiled_program(self, program: Any, *, strict: bool) -> Any:
        # `program` traced and verified against `schema`, from the cache when this model compiled it before.
        from ...nnengine.dsl import ProgramTemplate
        from .nnengine import compile_for

        template, static = (program, {}) if isinstance(program, ProgramTemplate) else (program.template, program.static)
        # Each kwarg's type is part of the key: 2, 2.0 and True are equal as dict keys but trace differently.
        # ponytail: types are tagged at the top level only; (1, 2) and (1.0, 2.0) share an entry.
        key = (template, tuple((name, type(value), value) for name, value in sorted(static.items())), strict)
        try:
            hash(key)
        except TypeError:  # an unhashable compile-time kwarg (a list): traced on every call
            return compile_for(self, program, schema=self.schema(), strict=strict)
        # ponytail: a tensor kwarg hashes by identity, so one edited in place keeps its stale program.
        cache = self._nnengine_compiled
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
        cache[key] = compile_for(self, program, schema=self.schema(), strict=strict)
        if len(cache) > _COMPILED_CACHE_SIZE:
            cache.popitem(last=False)
        return cache[key]

    def _program_requests(
        self, *, prompts: Any, program: Any, bindings: Any, sampling_params: Any, strict: bool, kwargs: dict
    ) -> tuple[Any, Callable[..., tuple] | None, int]:
        # (compiled, prepare, count) for run_program and arun_program: prepare(index, has_checkpoint=False) is
        # prompt `index`'s (prompt, params). A program that cannot run verified, with strict=False: (fallback, None, 0).
        from vllm import SamplingParams

        from ...nnengine import TraceFallback
        from .nnengine import prepare_program_request

        if not self.dispatched:
            self.dispatch()
        compiled = self._compiled_program(program, strict=strict)
        if isinstance(compiled, TraceFallback):
            return compiled, None, 0
        prompts = self._prompt_list(prompts)
        per_prompt = bindings if isinstance(bindings, (list, tuple)) else [bindings] * len(prompts)
        if len(per_prompt) != len(prompts):
            raise ValueError(f"{len(per_prompt)} bindings for {len(prompts)} prompts")
        params = sampling_params if sampling_params is not None else SamplingParams(**self._sampling_kwargs(kwargs))
        schema = self.schema()

        def prepare(index: int, has_checkpoint: bool = False) -> tuple:
            return prepare_program_request(
                self._prompt(prompts[index]), params, compiled=compiled, bindings=per_prompt[index],
                request_id="", schema=schema, has_checkpoint=has_checkpoint, attach_ids=self._attach_ids,
            )

        return compiled, prepare, len(prompts)

    @staticmethod
    def _program_outputs(outputs: list) -> list:
        # Raise the first program error, and put each request's nnengine values on its output.
        for output in outputs:
            raise_deferred(output.nnsight_error)
            # Beside what installed edits saved for the request, which `saves` already holds.
            output.saves = {**output.saves, **output.nnengine["saves"]}
            output.exports, output.stopped = output.nnengine["exports"], output.nnengine["stopped"]
        return outputs

    def run_program(
        self,
        prompts: Any,
        program: Any,
        *,
        bindings: Any = None,
        sampling_params: Any = None,
        strict: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Run an nnengine program on every prompt and return vLLM's outputs with its values on them.

        ``program`` is a bound program (``steer(layer=4)``) or a template with
        no compile-time kwargs; it is traced, its module paths resolved through
        this model's ``rename`` aliases, and verified against `schema`. A
        program that cannot run verified raises ``TraceFallbackError``, or with
        ``strict=False`` comes back as the ``TraceFallback``. ``bindings`` is
        one dict for every prompt or a list with one per prompt. Sampling is
        ``sampling_params`` or ``kwargs`` (``n`` must be 1). Each output gets
        ``saves`` and ``exports`` (name -> one entry per step that recorded
        it) and ``stopped`` (a ``stop_if`` ended it; the stopping step's token
        is the end-of-sequence id). A request whose program failed raises here.

        With prefix caching, a program whose prefill streams, observes or
        reads state reads a cached prefix only when the engine holds its
        ContinuationState there (`has_checkpoint`). A request that reached
        the engine to find it gone (``CheckpointEvictedError``) runs once
        more without reading the cache.

        A ``ModuleHandle`` binding is the name of a module `attach` added
        (``bindings={"sae": "my_sae"}``), attached with ``rows="token"`` for
        ``ModuleHandle["tokenwise"]`` and ``rows="span"`` for ``["span"]``.
        The engine resolves the name when it admits the request; a name it
        does not hold, or one attached with other ``rows``, fails the request.

        The traced and verified program is cached per model under its
        template, compile-time kwargs and ``strict`` (256 entries), so a
        repeat call does not trace it again.
        """
        from ...nnengine import needs_checkpoint
        from .nnengine import checkpoint_salt_of

        if self._async_engine:
            raise NotImplementedError("run_program drives the synchronous engine; build the VLLM with mode='sync', or await arun_program")
        compiled, prepare, count = self._program_requests(
            prompts=prompts, program=program, bindings=bindings, sampling_params=sampling_params, strict=strict, kwargs=kwargs
        )
        if prepare is None:
            return compiled
        cold = [prepare(index) for index in range(count)]
        requests = list(cold)
        if needs_checkpoint(compiled.contract):
            for index, (prompt, params) in enumerate(cold):
                if self.has_checkpoint(prompt, salt=checkpoint_salt_of(params)):
                    requests[index] = prepare(index, True)
        try:
            outputs = self.vllm_entrypoint.generate([p for p, _ in requests], sampling_params=[q for _, q in requests])
            missed = [i for i, out in enumerate(outputs) if (out.nnsight_error or {}).get("type_name") == "CheckpointEvictedError"]
            if missed:  # recompute from token 0, which stores the checkpoints again
                again = self.vllm_entrypoint.generate([cold[i][0] for i in missed], sampling_params=[cold[i][1] for i in missed])
                for index, output in zip(missed, again):
                    outputs[index] = output
        except BaseException:
            self._abort_unfinished()
            raise
        return self._program_outputs(outputs)

    async def arun_program(
        self,
        prompts: Any,
        program: Any,
        *,
        bindings: Any = None,
        sampling_params: Any = None,
        strict: bool = True,
        **kwargs: Any,
    ) -> Any:
        """`run_program` on an async engine (``mode="async"``), awaited.

        Each prompt is its own request, submitted together so the engine
        batches them, drained to its final ``RequestOutput`` and collected.
        A request that found its checkpoint gone runs once more without
        reading the cache, as in `run_program`.
        """
        import asyncio
        import uuid

        from ...nnengine import needs_checkpoint
        from .engines.engine import acollect, attach
        from .nnengine import checkpoint_salt_of
        from .registration import arpc, bind_edits

        if not self._async_engine:
            raise NotImplementedError("arun_program drives the async engine; build the VLLM with mode='async', or call run_program")
        compiled, prepare, count = self._program_requests(
            prompts=prompts, program=program, bindings=bindings, sampling_params=sampling_params, strict=strict, kwargs=kwargs
        )
        if prepare is None:
            return compiled
        engine = self.vllm_entrypoint
        cold = [prepare(index) for index in range(count)]  # every request's bindings are checked before any is submitted

        async def submit(prompt: Any, params: Any) -> Any:
            request_id = uuid.uuid4().hex
            prompt, params = bind_edits(prompt, params, self._installed_edits)
            output = None
            async for output in engine.generate(prompt, params, request_id):
                pass
            attach(output, await acollect(engine, request_id))
            return output

        async def run(index: int) -> Any:
            prompt, params = cold[index]
            if needs_checkpoint(compiled.contract):
                ids = self._token_ids(prompt)
                if ids is not None and all(await arpc(self, "nnengine_has_checkpoint", checkpoint_salt_of(params), ids)):
                    output = await submit(*prepare(index, True))
                    if (output.nnsight_error or {}).get("type_name") != "CheckpointEvictedError":
                        return output
            return await submit(prompt, params)

        return self._program_outputs(list(await asyncio.gather(*(run(index) for index in range(count)))))

    def _token_ids(self, prompt: Any) -> list[int] | None:
        # A prepared program request's prompt as token ids; None for one given as embeddings.
        if "prompt_token_ids" in prompt:
            return list(prompt["prompt_token_ids"])
        if "prompt" in prompt:
            return self.tokenizer.encode(prompt["prompt"])
        return None

    def has_checkpoint(self, prompt: Any, *, salt: str) -> bool:
        """Whether every worker holds an nnengine ContinuationState under ``salt`` for a cached prefix of ``prompt``.

        ``prompt`` is a prepared program request's prompt; one given as
        embeddings has no token ids to match and holds none.
        """
        ids = self._token_ids(prompt)
        if ids is None:
            return False
        return all(self.vllm_entrypoint.llm_engine.collective_rpc("nnengine_has_checkpoint", args=(salt, ids)))

    def clear_checkpoints(self) -> None:
        """Forget the nnengine prefix-cache checkpoints every worker holds; a later cached prefix then recomputes."""
        if self._async_engine:
            raise NotImplementedError("clear_checkpoints drives the synchronous engine; build the VLLM with mode='sync'")
        self.vllm_entrypoint.llm_engine.collective_rpc("nnengine_clear_checkpoints")

    async def _generate_async(self, prompts: Any, params: Any, lora_request: Any) -> list:
        """Drive the async engine to completion and collect, as the sync path does.

        Each prompt is its own request, submitted together so the engine batches
        them, and each is drained to its final output. The collect is done here
        because nothing else will: the streaming backend runs only for traces
        nnsight itself submitted, so without this a registered block's values
        would have no way onto these outputs.
        """
        import asyncio
        import uuid

        from .engines.engine import acollect, attach
        from .registration import bind_edits

        engine = self.vllm_entrypoint
        if not isinstance(prompts, (list, tuple)):
            prompts = [prompts]

        async def run(prompt: Any) -> Any:
            request_id = uuid.uuid4().hex
            output = None
            # Always, an empty set included: an edit installed while this request
            # waits to be scheduled must not run on it under a salt that names none.
            prompt, bound = bind_edits(prompt, params, self._installed_edits)
            async for output in engine.generate(
                prompt, bound, request_id, lora_request=lora_request
            ):
                pass
            # With no edit installed these requests carry no block, so there is
            # nothing to collect.
            if output is None or not self._installed_edits:
                return output
            # No output handed across: with no trace of its own the request has
            # no `tracer.result` to serve.
            entry = await acollect(engine, request_id)
            if entry is not None:
                attach(output, entry)
            return output

        return list(await asyncio.gather(*(run(prompt) for prompt in prompts)))

    def _call(
        self, prompts: list, params: list, lora_requests: list, **kwargs: Any
    ) -> Any:
        """Run the engine with this trace's workers attached to its requests."""
        mediators = self._attach_mediators(params, lora_requests, **kwargs)
        try:
            outputs = self.vllm_entrypoint.generate(
                prompts, sampling_params=params, lora_request=lora_requests
            )
        except BaseException:
            self._abort_unfinished()
            raise
        self._collect(mediators, outputs)
        return outputs

    def export_flush(self, serve: str | None = None, api_key: str | None = None) -> None:
        """Return once every tensor a block exported is in its file (see `store.export`).

        The synchronous engine's form; `aexport_flush` is the async engine's.
        With ``serve``, it returns once the exports of every request that
        nnsight-serve engine has finished are in its sink, readable with
        `export_read`.
        """
        if serve is not None:
            from .serve import http

            http.post(serve, "/v1/nnsight/export/flush", api_key=api_key, owner=self.owner)
            return
        if self._async_engine:
            raise NotImplementedError(
                "export_flush has to reach the engine's workers, and on an async engine "
                "(mode='async') that call is a coroutine; use `await model.aexport_flush()`."
            )
        self.vllm_entrypoint.llm_engine.collective_rpc("nnsight_export_flush")

    async def aexport_flush(self, serve: str | None = None, api_key: str | None = None) -> None:
        """`export_flush`, awaited: the async engine's form (see `aclear_edits` for why a pair)."""
        if serve is not None:
            from .serve import http

            await http.apost(serve, "/v1/nnsight/export/flush", api_key=api_key, owner=self.owner)
            return
        await self.vllm_entrypoint.collective_rpc("nnsight_export_flush")

    def export_read(self, where: Any, serve: str, api_key: str | None = None) -> Any:
        """The tensors that export handles from an nnsight-serve trace name, downloaded from the server's sink.

        ``where`` is what a served trace's ``module.export()`` returned: a
        handle, or a list of them. Each handle names one request's exports of
        this client's `owner` and a tensor in them. Every worker that wrote
        some of them uploaded an object of its own, so the tensor is looked up
        in each: the server gives a presigned URL for an object in an S3
        bucket, which is downloaded directly, or reads an object on its own
        disk itself. A tensor not found yet is looked up again once the
        server's uploads are done (`export_flush`). Each tensor is checked
        against the CRC32 written with it. A handle to another owner's
        exports is refused.
        """
        from ...sink import fetch_url, read_tensors
        from .serve import http

        handles = where if isinstance(where, list) else [where]
        wanted: dict[str, set] = {}
        for handle in handles:
            wanted.setdefault(handle["object"], set()).add(handle["tensor"])
        values: dict = {}

        def look() -> None:
            body = json.dumps({"objects": sorted(wanted)}).encode()
            located = http.post(serve, "/v1/nnsight/export/locate", body, api_key, self.owner)["objects"]
            for handle, objects in located.items():
                for key, url in objects:
                    names = sorted(wanted[handle] - {name for found, name in values if found == handle})
                    if not names:
                        break

                    def fetch(start: int, length: int, key: str = key, url: str | None = url) -> bytes:
                        if url is not None:
                            return fetch_url(url, start, length)
                        body = json.dumps({"object": key, "start": start, "length": length}).encode()
                        return http.post_bytes(serve, "/v1/nnsight/export/range", body, api_key, self.owner).content

                    for name, value in read_tensors(fetch, names, missing_ok=True).items():
                        values[handle, name] = value

        look()
        if len(values) < sum(len(names) for names in wanted.values()):
            self.export_flush(serve=serve, api_key=api_key)
            look()
        missing = [(handle, name) for handle, names in wanted.items() for name in names if (handle, name) not in values]
        if missing:
            raise KeyError(
                f"no exported tensor {missing[0][1]!r} under {missing[0][0]!r}: it expired or was acknowledged "
                "and deleted, or its request failed"
            )
        read = [values[handle["object"], handle["tensor"]] for handle in handles]
        return read if isinstance(where, list) else read[0]

    def export_ack(self, where: Any, serve: str, api_key: str | None = None) -> float:
        """Tell the nnsight-serve server that the objects behind these handles are downloaded.

        Each is deleted after the server's grace period (``--export-grace``),
        which this returns in seconds; read nothing more from them after that.
        An object nobody acknowledges is deleted at the server's
        ``--export-expiry``.
        """
        from .serve import http

        handles = where if isinstance(where, list) else [where]
        keys = sorted({handle["object"] for handle in handles})
        return http.post(serve, "/v1/nnsight/export/ack", json.dumps({"objects": keys}).encode(), api_key, self.owner)["grace"]

    def _abort_unfinished(self) -> None:
        """Abort what a run that raised part-way left in the synchronous engine.

        `LLM.generate` returns every output its engine finishes, so a request left
        behind by an interrupted run (a ``KeyboardInterrupt`` in a notebook) would
        come back as part of the next run's, and its values would land in the next
        trace's variables. Nothing else runs on a synchronous engine, so all of it
        is the interrupted run's.
        """
        engine = self.vllm_entrypoint.llm_engine
        with contextlib.suppress(Exception):  # an engine that died is its own error
            engine.abort_request(list(engine.output_processor.request_states), internal=True)

    @staticmethod
    def _collect(mediators: list, outputs: list) -> None:
        """Bring each request's saved values home to the worker that asked for them.

        The workers ran in another process, so the values here are new objects: mark
        them saved in *this* process, and write them into the worker's scope, which
        is where the tracer reads a block's results from once the run is over. A
        worker that raised carries its error back too; re-raise the first real one
        (a ``tracer.stop()`` is control flow and stays silent).

        A name can come back more than once — one invoke per request, and one
        sampled sequence per ``n`` within each — because the block ran once for
        each; [`merge_run_saves`][nnsight.modeling.vllm.collect.merge_run_saves]
        decides what such a name reads as.
        """
        from ...intervention.errors import raise_deferred
        from ...tracing.tracer import mark
        from .collect import merge_run_saves, merge_shared_saves

        per_request_saves = []
        runs = []
        for output in outputs:
            # The trace's own names only. `output.saves` also carries whatever a
            # registered block saved for this request, and those must not be
            # pushed into the trace's variables.
            sequences = getattr(output, "nnsight_sequences", None)
            if not sequences:
                sequences = [getattr(output, "nnsight_saves", {})]
            per_request_saves.append(sequences[0])
            runs.extend(sequences)

        # A name bound and saved above the invoke blocks is one object locally,
        # and ships back once per request with that request's writes; merge those
        # copies element-wise so the result reads as it would locally. The merged
        # containers are new objects; mark them so the result push keeps them.
        shared = merge_shared_saves(mediators, per_request_saves)
        for value in shared.values():
            mark(value)

        # Marked after the run, so there is no trace to guard. A list of several
        # runs' values is new, and is what gets pushed.
        for saves in runs:
            for value in saves.values():
                mark(value)
        for name, value in merge_run_saves(runs).items():
            if name in shared:
                continue
            mark(value)
            for mediator in mediators:
                mediator.lcls[name] = value

        for output in outputs:
            raise_deferred(getattr(output, "nnsight_error", None))

    def _attach_mediators(self, params: list, lora_requests: list, **kwargs: Any) -> list:
        """Serialize each invoke's worker into its request's ``extra_args``.

        ``extra_args`` is a stock ``SamplingParams`` field that vLLM already carries
        through to the worker, so the worker needs no transport of its own. Sampling
        settings given to ``trace`` itself fill in for any request that did not set
        them on its own invoke, and so does its ``lora_request``: vLLM takes adapters
        beside the params, so that one is filled into ``lora_requests``.

        A worker with no batch group is an invoke with no prompt — it has no vLLM
        request to ride, since each invoke *is* one request. An empty ``tracer.invoke()``
        with a do-nothing body is a harmless no-op and is dropped, but one carrying
        interventions would vanish silently, so that is refused. Unknown ``trace``
        keyword arguments (a typo'd sampling setting) are refused too, rather than
        silently ignored the way the fill loop otherwise would.

        "Did not set them" is what the invoke recorded in `_batch`, not "still
        equals vLLM's default". The two are not the same: ``temperature=1.0`` and
        ``max_tokens=16`` *are* the defaults, so inferring it from the value would
        let the trace-level setting overwrite an invoke that asked for one of them
        while honouring a neighbouring ``temperature=0.99``.

        Returns:
            The workers that were attached, in request order.
        """
        from vllm import SamplingParams

        from ...tracing.tracer import skippable

        attached = []
        for mediator in self.interleaver.mediators:
            if mediator.batch_group is not None:
                attached.append(mediator)
            elif mediator.node is not None and skippable(mediator.node):
                raise ValueError(
                    "A `tracer.invoke(...)` with no prompt has no vLLM request to run "
                    "on, so its interventions would be silently dropped. Each invoke is "
                    "one request — give every invoke a prompt, or remove the empty invoke."
                )

        # `edits=` on the trace: the installed edits every invoke runs unless it
        # named its own. Not a SamplingParams field, so it is taken out before
        # the check below and rides `extra_args` beside the block.
        kwargs = dict(kwargs)
        trace_edits = self._edit_names(kwargs.pop("edits", None))
        trace_adapter = kwargs.pop("lora_request", None)
        self._check_edit_names(trace_edits)
        for param in params:
            self._check_edit_names(getattr(param, "nnsight_edits", None))

        default = SamplingParams()
        for attr in kwargs:
            if not hasattr(default, attr):
                raise TypeError(
                    f"unexpected trace argument {attr!r}: not a vLLM SamplingParams "
                    "field. trace()/invoke() keyword arguments are sampling settings "
                    "(temperature, top_p, max_tokens, ...)."
                )

        for index, (mediator, param) in enumerate(zip(attached, params)):
            # Pass `tree=self` so envoys captured by each invoke's mediator serialize
            # as `Envoy:<path>` persistent IDs resolved on the worker's model tree.
            param.extra_args = {"nnsight_mediator": dumps(mediator, tree=self)}
            named = getattr(param, "nnsight_named", frozenset())
            if "lora_request" not in named:
                lora_requests[index] = trace_adapter
            edits = getattr(param, "nnsight_edits", None) if "edits" in named else trace_edits
            if edits is not None:
                param.extra_args["nnsight_edits"] = edits
            # A prefix-cached token is served from the KV cache without a forward
            # pass, so no hook fires for it and the intervention silently sees a
            # short activation — the trace reads only the tokens that were
            # recomputed. That is invisible at the call site (no error, just fewer
            # rows), and it bites exactly when a prompt repeats or shares a prefix
            # with an earlier one, which is the normal case for a dataset sweep.
            # Interventions are worth more than the cache hit, so force the
            # recompute. Older vLLM has no such field; there the cache is not
            # consulted this way and the read is whole anyway.
            if hasattr(param, "skip_reading_prefix_cache"):
                param.skip_reading_prefix_cache = True
            for attr, value in kwargs.items():
                if attr not in named:
                    setattr(param, attr, value)

        return attached

    def interleave(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        """Dispatch the trace to the engine instead of running it here.

        Overrides [`interleave`][nnsight.intervention.envoy.Envoy.interleave], which starts
        each worker in this process alongside the model's forward. There is no
        forward to run here — the weights live in the engine's worker — so the
        workers are not started; they are serialized onto the requests by
        `_call` and started by the model runner on the other side.
        """
        if not self.dispatched:
            self.dispatch()
        # The caller (VLLMTracer.execute) cancels the interleaver in its own finally,
        # covering both this normal return and a failure before it — so no cancel here.
        return fn(*args, **kwargs)

    def _remoteable_model_key(self) -> str:
        return self.args[0]

    @classmethod
    def _remoteable_from_model_key(cls, model_key: str, **kwargs: Any) -> "VLLM":
        return cls(model_key, **kwargs)

    def _persistent_attachments(self) -> dict[str, Any]:
        objects = super()._persistent_attachments()
        if self.tokenizer is not None:
            objects["Tokenizer"] = self.tokenizer
        return objects

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        # The engine is a live process handle; the far side has its own.
        state["vllm_entrypoint"] = None
        return state


def _attach_path(name: str, rows: str | None) -> str:
    """The nnsight-serve route that attaches a module as ``name``."""
    return f"/v1/nnsight/attach/{name}" + (f"?rows={rows}" if rows is not None else "")
