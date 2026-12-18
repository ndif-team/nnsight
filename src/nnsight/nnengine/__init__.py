"""NNEngine: a Python DSL for batched interventions, traced into a declarative IR, verified, and run batched.

``@program`` classes, or single-phase ``@step_program``/``@prefill_program``/
``@decode_program`` functions, trace symbolically (``trace``) into a
``ProgramIR`` (``ir``), which the static verifier checks against eight rules (``verify``).
From a verified IR, ``policy`` derives the engine's execution contract,
``chunk_lower`` the streaming chunked-prefill plan, and ``executor`` runs it
batched on a PyTorch model with per-request ``ContinuationState``.
"""

from .chunk_lower import ChunkedPhasePlan, MonoidSpec, lower_chunked_prefill
from .continuation import (
    CheckpointEvictedError,
    CheckpointKey,
    CheckpointStore,
    ContinuationState,
    LRUCheckpointStore,
    deserialize_continuation,
    fork_continuation,
    prefix_hash,
    prefix_hashes,
    serialize_continuation,
)
from .dsl import (
    CompiledProgram,
    ModelSchema,
    ModuleHandle,
    Scalar,
    State,
    Tensor,
    TokenTensor,
    TraceFallback,
    TraceFallbackError,
    backward,
    backward_root,
    decode,
    decode_program,
    export,
    keep_for_backward,
    prefill,
    prefill_program,
    program,
    save,
    step,
    step_program,
    stop_if,
)
from .executor import (
    BatchLayout,
    OpenStep,
    RequestOutput,
    StepExecutor,
    StepResult,
    is_linearized_backward,
    linearized_mode,
    run_module_calls,
    run_program_on_model,
    validate_request_bindings,
)
from .ir import BindingSpec, IRNode, PhaseGraph, ProgramIR, SiteRef, StateSpec, ValueKind, compute_ir_hash, decode_ir, encode_ir
from .policy import ExecutionContract, Factorizability, KVEffect, derive_contract, needs_checkpoint, resolve_cache_salt
from .sandbox import SandboxReqRecord, SandboxReqStatus, SandboxSuspensionManager
from .sandbox_worker import MixedRun, SandboxProgram, SandboxWorkerClient, run_mixed_with_sandbox
from .trace import trace_program
from .verify import VerificationResult, verify_program

__all__ = [
    "BatchLayout", "BindingSpec", "CheckpointEvictedError", "CheckpointKey", "CheckpointStore", "ChunkedPhasePlan", "CompiledProgram", "ContinuationState", "ExecutionContract",
    "Factorizability", "IRNode", "KVEffect", "LRUCheckpointStore", "ModelSchema", "ModuleHandle", "MonoidSpec", "OpenStep", "PhaseGraph", "ProgramIR",
    "MixedRun", "RequestOutput", "SandboxProgram", "SandboxReqRecord", "SandboxReqStatus", "SandboxSuspensionManager", "SandboxWorkerClient", "Scalar", "SiteRef", "State",
    "StateSpec", "StepExecutor", "StepResult", "Tensor", "TokenTensor", "TraceFallback", "TraceFallbackError", "ValueKind",
    "VerificationResult", "backward", "backward_root", "compute_ir_hash", "decode", "decode_ir", "decode_program", "derive_contract",
    "deserialize_continuation", "encode_ir", "export", "fork_continuation", "is_linearized_backward", "keep_for_backward",
    "linearized_mode", "lower_chunked_prefill", "needs_checkpoint", "prefix_hash", "prefix_hashes",
    "prefill", "prefill_program", "program", "resolve_cache_salt", "run_mixed_with_sandbox", "run_module_calls", "run_program_on_model", "save", "serialize_continuation", "step",
    "step_program", "stop_if",
    "trace_program", "validate_request_bindings", "verify_program",
]
