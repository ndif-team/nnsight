"""Pipeline-parallel ownership for the vLLM integration.

Under PP each rank holds only its stage's layers; vLLM replaces the rest with
``PPMissingLayer`` stubs. A trace, though, is written against the whole model,
and every rank runs every block — so each rank must know, per module path,
whether the value lives here or on another stage. This module provides that
resolution: :func:`is_pp_missing` detects the stubs, and :class:`PPModuleMap`
maps a path to its owning stage, derived from the load-time meta exchange
(each rank allgathers which modules are real for it) rather than guessed from
layer names.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

import torch.nn as nn


def pipeline_columns(gathered: list) -> list:
    """The distinct pipeline groups of the whole world, each a tuple of global
    ranks, in a fixed order every rank agrees on.

    ``gathered`` is every rank's own ``get_pp_group().ranks``, collected with
    one all-gather over the default world group. Under data parallelism the
    world holds several engine replicas, each with its own pipeline groups,
    and their ranks do not start at zero; reading the groups off vLLM instead
    of counting ranks keeps the link's groups right for every replica.
    """
    return sorted({tuple(int(rank) for rank in column) for column in gathered})


def derive_owners(per_rank_meta: list) -> dict:
    """Reduce per-rank real-module lists to a ``path → owning stage`` map.

    ``per_rank_meta`` holds one dict per PP stage, keyed by the module paths
    that are real (non-``PPMissingLayer``) on that stage; this is what the
    load-time allgather collects. A path real on exactly one stage is owned by
    it. A path real on several stages (containers, modules vLLM builds on
    every rank) is ambiguous and dropped, so it resolves to ``None`` and
    :meth:`PPModuleMap.is_local` treats it as local.
    """
    owners: dict = {}
    ambiguous = set()
    for pp_rank, rank_meta in enumerate(per_rank_meta):
        for name in rank_meta:
            if name in owners and owners[name] != pp_rank:
                ambiguous.add(name)
            else:
                owners[name] = pp_rank
    for name in ambiguous:
        owners.pop(name, None)
    return owners


def stub_rank_gated_modules(local: nn.Module, meta: nn.Module) -> list[str]:
    """Stub modules the architecture builds only on some ranks.

    An architecture may construct a module on one rank only (vLLM gates e.g.
    ``logits_processor`` behind ``is_last_rank``). The client's meta tree has
    every module, and a request serialized against it names each one by path,
    so every module the meta tree has and ``local`` does not gets a
    ``PPMissingLayer`` in its place: the path resolves at request
    deserialization, and the forward never calls it on this rank. Modules
    under a stage's ``PPMissingLayer`` are not stubbed; the meta-envoy graft
    provides those. Returns the stubbed names.
    """
    from vllm.model_executor.models.utils import PPMissingLayer

    modules = dict(local.named_modules())
    stubbed = []
    for name, _ in meta.named_modules():
        if not name or name in modules:
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = modules.get(parent_name)
        if parent is None or is_pp_missing(parent):
            continue
        stub = PPMissingLayer()
        setattr(parent, attr, stub)
        modules[name] = stub
        stubbed.append(name)
    return stubbed


def is_pp_missing(module: nn.Module) -> bool:
    """Whether *module* stands for a layer this stage does not hold (vLLM's ``PPMissingLayer``, or a shell over one)."""
    from vllm.model_executor.models.utils import PPMissingLayer

    return isinstance(module, PPMissingLayer)


def shared_modules(per_stage: list, owners: dict) -> set:
    """The module paths several stages hold whole: real on more than one stage, with nothing under them one stage owns alone.

    vLLM builds such a module on every stage that needs its weights and calls
    it on one of them (the token embedding of a model with tied embeddings is
    built on the first and the last stage, and called on the first). Which
    stage calls it is not visible in the structure, so the stage whose forward
    does serves it to the others (see `PPInterleaver`). A module real on
    several stages that has an owned module under it is a container around the
    split, which every stage runs for its own part.
    """
    counts: dict = {}
    for held in per_stage:
        for name in held:
            counts[name] = counts.get(name, 0) + 1
    return {name for name, count in counts.items() if count > 1 and not any(owned.startswith(f"{name}.") for owned in owners)}


class PPModuleMap:
    """Maps module attribute paths to the PP rank that owns them.

    Ownership is DERIVED, not guessed from naming conventions: the load-time
    meta exchange (``NNsightGPUModelRunner``) reports which modules are real
    (non-``PPMissingLayer``) on which stage, and the runner installs the result
    via :meth:`set_derived_owners` — adding explicit last-rank entries for the
    build-on-every-rank, fire-on-last modules (``logits``/``samples``/
    ``logits_processor``), which the exchange cannot attribute. A module's
    stage is wherever it is real, regardless of what the architecture calls it.

    Args:
        pp_world_size: Number of pipeline-parallel stages.
        root_path: The root envoy's path. Every envoy path is, by
            construction, this single component followed by the module's raw
            ``named_modules()`` name — so lookups strip exactly one known
            component instead of guessing.
    """

    def __init__(self, pp_world_size: int, root_path: str = "model"):
        self.pp_world_size = pp_world_size
        self.root_path = root_path

        # Owning rank per REAL module path, from the load-time meta exchange.
        # Empty until ``set_derived_owners`` runs (no trace executes before
        # model load completes), in which case every path resolves to ``None``
        # — the safe treated-as-local default.
        self._derived_owners: dict[str, int] = {}
        # Paths several stages hold whole (see `shared_modules`).
        self._shared: dict[str, bool] = {}
        self._shared_memo: dict[str, bool] = {}
        # Ownership is constant for the model's life; memoize per lookup path
        # (``get_owning_rank`` runs on every cross-stage access).
        self._owner_memo: dict[str, Optional[int]] = {}

    def set_derived_owners(self, owners: dict, shared: Iterable[str] = ()) -> None:
        """Install the per-module owning-rank map derived from the meta exchange.

        Keys are vLLM ``named_modules()`` names (e.g. ``"model.layers.5"``,
        ``"model.word_embeddings"``) plus the runner's structural last-rank
        claims; values are PP stage indices.
        """
        self._derived_owners = dict(owners)
        self._owner_memo = {}
        self._shared = dict.fromkeys(shared, True)
        self._shared_memo = {}

    def _derived_owner(self, parts: list) -> Optional[int]:
        return self._nearest(parts, self._derived_owners)

    def is_shared(self, module_path: str) -> bool:
        """Whether *module_path* is, or is under, a module several stages hold whole."""
        if module_path not in self._shared_memo:
            self._shared_memo[module_path] = bool(self._nearest(module_path.split("."), self._shared))
        return self._shared_memo[module_path]

    def _nearest(self, parts: list, table: dict) -> Any:
        """``table``'s entry for the longest ancestor of ``parts`` it has.

        A submodule (``…layers.5.mlp``) inherits the stage of its nearest
        owned ancestor (``…layers.5``). The root-stripped form (envoy path →
        raw ``named_modules`` name) is tried first — the common case; the
        as-given form second (raw-name callers, e.g. error paths and tests).
        """
        if not table:
            return None
        stripped = parts[1:] if parts and parts[0] == self.root_path else None
        for candidate in (stripped, parts):
            if not candidate:
                continue
            walk = list(candidate)
            while walk:
                found = table.get(".".join(walk))
                if found is not None:
                    return found
                walk.pop()
        return None

    def get_owning_rank(self, module_path: str) -> Optional[int]:
        """Return the PP rank that owns *module_path*, or ``None`` if unknown.

        ``None`` is treated as local by :meth:`is_local` (safe default); a
        genuine cross-stage consume of an unresolvable path raises a
        descriptive error at pull time.
        """
        if module_path not in self._owner_memo:
            self._owner_memo[module_path] = self._derived_owner(module_path.split("."))
        return self._owner_memo[module_path]

    def is_local(self, module_path: str, local_rank: int) -> bool:
        """Return whether *module_path* is owned by *local_rank*."""
        owner = self.get_owning_rank(module_path)
        if owner is None:
            # Unknown module — assume local (safe default).
            return True
        return owner == local_rank


class _SoleStage:
    """What vLLM's model constructors read off the pipeline group, for a
    build that holds every layer: one stage, first and last."""

    rank = 0
    rank_in_group = 0
    world_size = 1
    ranks = [0]
    first_rank = 0
    last_rank = 0
    is_first_rank = True
    is_last_rank = True


def build_meta_tree(vllm_config: Any) -> nn.Module:
    """The whole architecture on the meta device, at this stage's tensor-parallel
    size and with every layer present.

    Runs after the real groups exist, so each parallel layer is built with the
    shard shapes this rank's own layers have. The pipeline group is stood in
    for by a single stage for the duration of the build, so the layer loop,
    the embeddings, the final norm and the head are all constructed. The
    rotary cache the build leaves behind is cleared, as it is keyed by
    parameters that only exist on the meta device.
    """
    import copy

    from vllm.distributed import parallel_state
    from vllm.model_executor.layers.rotary_embedding import _ROPE_DICT
    from vllm.model_executor.model_loader.dummy_loader import DummyModelLoader

    from .vllm import VLLM

    config = copy.deepcopy(vllm_config)
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.world_size = config.parallel_config.tensor_parallel_size
    config.load_config.device = "meta"
    # The attention layers register themselves by name in the config's forward
    # context, which a deep copy shares with the original; the meta build
    # registers into a context of its own.
    config.compilation_config.static_forward_context = {}
    loader = DummyModelLoader(config.load_config)
    loader.load_weights = lambda *args, **kwargs: None
    real_pp = parallel_state._PP
    parallel_state._PP = _SoleStage()
    try:
        with VLLM._meta_values():
            model = loader.load_model(config, config.model_config)
    finally:
        parallel_state._PP = real_pp
        _ROPE_DICT.clear()
    return model
