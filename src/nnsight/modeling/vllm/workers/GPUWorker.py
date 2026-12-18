"""The one place nnsight gets into a vLLM worker process.

vLLM's worker builds its model runner in ``_make_model_runner``, which it leaves
for a subclass to override; this one builds nnsight's runner there. `_load` names
this class as vLLM's ``worker_cls``, a supported engine argument, so no part of
vLLM's own startup is patched.
"""

from __future__ import annotations

import pickle
from typing import Any, Optional

from vllm.v1.worker.gpu_worker import Worker

from ..model_runners.GPUModelRunner import NNsightGPUModelRunner


class NNsightGPUWorker(Worker):
    """A vLLM GPU worker whose model runner interleaves interventions."""

    def _make_model_runner(self) -> NNsightGPUModelRunner:
        # vLLM 0.33 still has its older runner, and falls back to it when told to
        # or for an option only that one supports. The scheduler then speaks the
        # older runner's protocol, which nnsight's does not.
        if not self.use_v2_model_runner:
            raise NotImplementedError(
                "vLLM chose its V1 model runner for this engine, which nnsight "
                "does not instrument. Unset VLLM_USE_V2_MODEL_RUNNER, or drop the "
                "option vLLM's log names as unsupported by Model Runner V2."
            )
        return NNsightGPUModelRunner(self.vllm_config, self.device)

    def collect_nnsight(
        self,
        request_ids: list[str],
        finished_request_ids: Optional[list[str]] = None,
        outputs: Optional[Any] = None,
    ) -> Optional[dict]:
        """Return this worker's saved values, as ``collective_rpc`` reaches it here.

        ``outputs`` arrives pickled (see ``NNsightLLMEngine.step``): the RPC is
        msgpack-encoded on the way in, and bytes are what it carries natively.
        """
        if isinstance(outputs, bytes):
            outputs = pickle.loads(outputs)
        return self.model_runner.collect_nnsight(
            request_ids, finished_request_ids, outputs
        )

    def nnsight_export_flush(self) -> None:
        """Wait for this worker's exports to reach disk, and its finished requests' to reach the sink, via ``collective_rpc``."""
        from ..store import flush

        flush()

    def nnsight_export_start(self) -> str:
        """Upload what a previous run on this host left listed, and name the host, via ``collective_rpc`` (``store.recover``)."""
        from ..store import recover

        return recover()

    def nnengine_has_checkpoint(self, salt: str, token_ids: list[int]) -> bool:
        """Whether this worker holds an nnengine checkpoint for a cached prefix of ``token_ids``, via ``collective_rpc``."""
        return self.model_runner.nnengine_has_checkpoint(salt, token_ids)

    def nnengine_clear_checkpoints(self) -> None:
        """Forget this worker's nnengine prefix-cache checkpoints, via ``collective_rpc``."""
        self.model_runner.nnengine_clear_checkpoints()

    def nnengine_register(self, registration_id: str, payload: bytes) -> None:
        """Install a registered nnengine program on this worker, via ``collective_rpc``."""
        self.model_runner.nnengine_register(registration_id, payload)

    def nnengine_unregister(self, registration_id: str) -> None:
        """Remove a registered nnengine program from this worker, via ``collective_rpc``."""
        self.model_runner.nnengine_unregister(registration_id)

    def nnsight_request_count(self) -> int:
        """How many requests this worker's runner still tracks, via ``collective_rpc``."""
        return self.model_runner.nnsight_request_count()

    def nnsight_pipeline_filed(self) -> int:
        """How many workers this stage still holds other stages' values for, via ``collective_rpc``."""
        return self.model_runner.nnsight_pipeline_filed()

    def nnsight_register(
        self,
        registration_id: str,
        payload: bytes,
        name: str | None = None,
        batched: bool = False,
        vectorized: bool = False,
        aliases: dict | None = None,
    ) -> None:
        """Install a block this worker runs for every request (``collective_rpc``).

        ``name`` is what requests may address it by (``edits=[...]``).
        ``batched`` runs it once per step over all its requests; ``vectorized``
        does too, for a block written for one request.
        """
        return self.model_runner.nnsight_register(
            registration_id, payload, name=name, batched=batched, vectorized=vectorized, aliases=aliases
        )

    def nnsight_attach(self, name: str, payload: bytes, rows: str | None) -> None:
        """Add a module to this worker's model tree (``collective_rpc``)."""
        return self.model_runner.nnsight_attach(name, payload, rows)

    def nnsight_detach(self, name: str) -> None:
        """Take a module `nnsight_attach` added out of this worker's model tree (``collective_rpc``)."""
        return self.model_runner.nnsight_detach(name)

    def nnsight_clear_registered(self, registration_id: str) -> None:
        """Remove a registration from this worker (``collective_rpc``)."""
        return self.model_runner.nnsight_clear_registered(registration_id)
