"""``model.edit(vectorized=True)``: a block in the fixed form gives every request what it gets alone.

Each test installs the same source twice on the engine of
``test_batched_edit``: once as an ordinary edit (a worker per request) and once
vectorized (one worker per step). Prompts have different lengths, one request
finishes early, and one schedule admits a request mid-way.
"""

import itertools
import re
from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from test_batched_edit import DECODE, PREFILL, D, Engine, registered  # noqa: I001 — imports vllm or skips the module first

import nnsight
from nnsight.intervention.interleaver import Event, Mediator, Pending
from nnsight.modeling.vllm import store
from nnsight.modeling.vllm import vectorized as vectorized_module
from nnsight.modeling.vllm.pp import PPModuleMap
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver
from nnsight.modeling.vllm.pp_transport import Kept
from nnsight.modeling.vllm.vectorized import NotVectorizable, Requests, Tokens, VectorMediator, split

TOGETHER = [PREFILL, *DECODE]
# "d" arrives when "a" and "b" are decoding, so one step holds a prefill and decodes.
STAGGERED = [[("a", 3), ("b", 5)], [("a", 1), ("b", 1), ("d", 4)], [("a", 1), ("b", 1), ("d", 1)], [("b", 1), ("d", 1)]]


def run(monkeypatch, source, schedule=TOGETHER, modes=(False, True), inputs=None, without=(), expect_error=False, **lcls):
    """Run ``schedule`` with ``source`` installed per request, then vectorized; return ``(outputs, saves)`` for each mode.

    Requests in ``without`` do not run the edit. With ``expect_error`` a request's error message stands in for its saves.
    """
    torch.manual_seed(1)
    inputs = inputs or [torch.randn(sum(n for _, n in spans), D) for spans in schedule]
    results = []
    for is_vectorized in modes:
        engine = Engine(monkeypatch)
        block = Mediator(compile(source, "<edit>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": engine.model, "tracer": engine.tracer, **lcls})
        engine.requests.register("edit", block, {}, vectorized=is_vectorized)
        engine.groups_per_step = []
        seen, outputs = [], []
        for spans, x in zip(schedule, inputs):
            for req_id, _ in spans:
                if req_id not in seen:
                    seen.append(req_id)
                    engine.arrive(req_id, edits=[] if req_id in without else ["edit"])
            outputs.append(engine.step(spans, x.clone()))
            engine.groups_per_step.append(len(engine.requests.groups))
        finished = {}
        for req_id in seen:
            finished.update(engine.finish(req_id))
        saves = {}
        for rid, request in finished.items():
            if expect_error:
                saves[rid] = [taken["error"]["message"] for taken in request.harvested.values() if taken["error"] is not None]
            else:
                saves[rid] = registered(request)
        results.append((outputs, saves, engine.groups_per_step))
    return results


def rows_of(schedule, outputs, rid):
    """Request ``rid``'s rows of each step's model output."""
    rows = []
    for spans, out in zip(schedule, outputs):
        start = 0
        for req_id, n in spans:
            if req_id == rid:
                rows.append(out[start : start + n])
            start += n
    return rows


def assert_close(left, right):
    if isinstance(left, torch.Tensor):
        assert left.shape == right.shape and left.dtype == right.dtype, (left.shape, right.shape, left.dtype, right.dtype)
        assert torch.allclose(left.float(), right.float(), atol=1e-5), (left, right)
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), (len(left), len(right))
        for a, b in zip(left, right):
            assert_close(a, b)
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), (left.keys(), right.keys())
        for key in left:
            assert_close(left[key], right[key])
    else:
        assert left == right


H = "h = model.decoder_blocks[1].output\n"


def loop(body):
    return "for step in tracer.all():\n" + "".join("    " + line + "\n" for line in (H + body).strip().splitlines())


# Blocks in the fixed form: each must give every request what it gets alone.
ACCEPTED = {
    "token_norm_steering": loop("h[:] += 0.5 * h.norm(dim=-1, keepdim=True) * direction"),
    "mean_norm_steering": loop("scale = h.norm(dim=-1).mean()\nh[:] += (0.5 * scale) * direction"),
    "add_in_place": loop("h.add_(direction)\nh += direction"),
    "replace_the_output": loop("model.decoder_blocks[1].output = h + direction"),
    "columns": loop("h[:, :4] *= 0.5\nh[..., 0] = 0"),
    "mean_ablation": loop("h[:] = h.mean(dim=0)"),
    "project_out": loop("h[:] -= (h @ direction).unsqueeze(-1) * direction"),
    "clamp_and_where": loop("h.clamp_(-1, 1)\nh[:] = torch.where(h > 0, h, 0.1 * h)"),
    "softmax_last_dim": loop("h[:] = h.softmax(-1)"),
    "matmul_constant": loop("h[:] = h @ matrix"),
    "max_over_last_dim": loop("h[:] = h - h.max(dim=-1, keepdim=True).values"),
    "largest_over_tokens": loop("h[:] = h - h.amax(dim=0)"),
    "last_token": loop("h[-1] += direction\nh[-1:] += direction"),
    "first_token": loop("h[0] = h[0] * 2 + h[-1]"),
    "selection_is_a_view": "seen = nnsight.save(list())\n" + loop("last = h[-1]\nh[:] += 1\nseen.append(last.clone())\nlast += 2\nlast.mul_(0.5)"),
    "patch_from_another_layer": loop("late = model.decoder_blocks[3].output\nlate[:] = h\nlate[-1] = h[0]"),
    "cat_along_features": loop("late = model.decoder_blocks[3].output\nlate[:] = torch.cat([h[:, :4], late[:, 4:]], dim=-1)"),
    "module_call_on_tokens": loop("h[:] = model.decoder_blocks[0].mix(h)"),
    "logit_lens": "lens = nnsight.save(list())\n"
    + "for step in tracer.all():\n"
    + "    rows = [model.decoder_blocks[i].output[-1:] for i in range(4)]\n"
    + "    lens.append(torch.cat([model.output_projection(torch.cat(rows[c:c + 2])) for c in (0, 2)]).argmax(-1, keepdim=True))\n",
    "monitor_with_where": "log = nnsight.save(list())\n"
    + loop(
        "score = (h[-1:].float() @ probe)\n"
        "late = model.decoder_blocks[3].output\n"
        "steered = late[-1:] + 2.0 * late[-1:].norm(dim=-1, keepdim=True) * direction\n"
        "late[-1:] = torch.where(score.unsqueeze(-1) > 0, steered, late[-1:])\n"
        "log.append(score)"
    ),
    "step_number": loop("h[:] += (step >= 1) * 1.0 * step * direction"),
    "prefill_readout": H + "last = nnsight.save(h[-1].clone())\nmean = nnsight.save(h.float().mean(dim=0))\n",
    "harvest": "acts = nnsight.save([(model.decoder_blocks[i].output * 2).cpu() for i in range(4)])\n",
    "save_dict_and_token_count": loop("x = nnsight.save({'last': h[-1].clone(), 'tokens': h.shape[0] * 1})"),
    "first_step_only": H + "h[:] += direction\n",
    # On [T, D], a leading `...` spans no dimension: the next entry is the token position.
    "ellipsis_spanning_no_dimension": loop("h[..., 0, 0] = 0.0\nh[-1] += (h @ direction)[..., 0]"),
    "number_per_request_into_one_token": loop("h[-1] = (h @ direction)[0]"),
    # A list saved inside the loop is that step's, as any other value saved there.
    "list_saved_inside_the_loop": loop("xs = nnsight.save([h[-1].clone()])"),
}

# Blocks outside the form: each is refused, with a message that names what.
REFUSED = {
    "python_if": (loop("if h[-1].sum() > 0:\n    h[:] += 1"), "A Python value of a request's data"),
    "python_float": (loop("x = float(h[-1].sum())"), "A Python value of a request's data"),
    "item_then_branch": (loop("if h[-1].sum().item() > 0:\n    h[:] += 1"), "A Python value of a request's data"),
    "assert": (loop("assert torch.isfinite(h[-1]).all()"), "A Python value of a request's data"),
    "third_token": (loop("h[2] += direction"), "other than the first or the last"),
    "all_but_first": (loop("h[1:] += direction"), "other than the first or the last"),
    "boolean_mask": (loop("h[h > 1] = 1.0"), "Indexing a request's tokens with a value computed from them"),
    "len": (loop("h[:] = h / len(h)"), "len() of a request's tokens"),
    "cumsum_over_tokens": (loop("h[:] = h.cumsum(0)"), "`cumsum` on a request's tokens"),
    "softmax_over_tokens": (loop("h[:] = h.softmax(0)"), "`softmax` on a request's tokens"),
    "sort_over_tokens": (loop("h[:] = h.sort(dim=0).values"), "`sort` on a request's tokens"),
    "forgot_keepdim": (loop("h[:] = h * h.norm(dim=-1)"), "different numbers of dimensions"),
    "constant_with_token_axis": (loop("h[:] = h + table"), "a token axis of its own"),
    "whole_block_call": (loop("h[:] = model.decoder_blocks[0](h)"), "not declared token-wise"),
    "running_total": ("total = 0\n" + loop("total = total + h[-1]"), "Keeping `total` from one step to the next"),
    "counter": ("n = 0\n" + loop("n += 1"), "Keeping `n` from one step to the next"),
    "cached_constant": ("d = None\n" + loop("d = direction if d is None else d"), "Keeping `d` from one step to the next"),
    "plain_list": ("xs = []\n" + loop("xs.append(1)"), "Keeping `xs` from one step to the next"),
    "saved_list_read_back": ("xs = nnsight.save(list())\n" + loop("xs.append(h[-1])\ny = torch.stack(xs)"), "Reading a saved list back"),
    "captured_tensor_written": (loop("table.add_(1.0)"), "Writing in place to `table`"),
    "read_above_the_loop": (H + "for step in tracer.all():\n    late = model.decoder_blocks[3].output\n    late[:] += h[-1]\n", "above the step loop"),
    "step_range": ("for step in tracer.iter[:2]:\n    h = model.decoder_blocks[1].output\n", "A range of steps"),
    "write_to_a_view_of_a_selection": (loop("x = h[-1][:3]\nx += 1"), "view of a selection"),
    # The tracer a block holds has the step loop only; every other entry point of nnsight is refused by default.
    "cache": ("c = tracer.cache()\n" + loop("h[:] += 1"), "`tracer.cache`"),
    "group_object": (loop("b = tracer.batch"), "`tracer.batch`"),
    "stop": (loop("h[:] += 1\ntracer.stop()"), "`tracer.stop`"),
    "model_level_loop": ("for step in model.all():\n    h = model.decoder_blocks[1].output\n    h[:] += 1\n", "A step loop other than"),
    "with_form_of_the_loop": ("with tracer.all():\n    h = model.decoder_blocks[1].output\n", "The `with tracer.all():` form"),
    "replace_with_a_per_request_value": (loop("model.decoder_blocks[1].output = h[-1]"), "one entry per request"),
    "running_total_over_a_callers_name": (loop("direction = direction + h[-1]"), "Keeping `direction`"),
    "out_keyword": (loop("torch.add(h, 1, out=table)"), "with out="),
    "constant_with_a_row_per_request_into_one_token": (loop("h[-1] = table[:3]"), "Storing a constant of shape (3, 8)"),
    "cat_with_a_constant": (loop("h[:] = torch.cat([h, table], dim=-1)"), "`cat` on a request's tokens"),
    "saved_list_copied": ("xs = nnsight.save(list())\n" + loop("xs.append(h[-1])\nys = xs.copy()"), "Reading a saved list back"),
    "saved_list_concatenated": ("xs = nnsight.save(list())\n" + loop("xs.append(h[-1])\nys = xs + []"), "Reading a saved list back"),
    "dict_slot_written": ("stats = {'n': 0}\n" + loop("stats['n'] = stats['n'] + 1"), "Keeping `stats` from one step to the next"),
    "caller_dict_slot_written": (loop("cfg['k'] = cfg['k'] * 2"), "Keeping `cfg` from one step to the next"),
    "list_slot_written": ("acc = [0.0]\n" + loop("acc[0] = acc[0] + 1.0"), "Keeping `acc` from one step to the next"),
    "object_attr_written": ("obj = SimpleNamespace(v=0.0)\n" + loop("obj.v = obj.v + 1.0"), "Keeping `obj` from one step to the next"),
    "nested_global_write": ("t = 0.0\ndef bump():\n    global t\n    t = t + 1.0\n" + loop("bump()"), "Keeping `t` from one step to the next"),
}


def constants():
    torch.manual_seed(3)
    return dict(
        direction=torch.randn(D),
        probe=torch.randn(D),
        matrix=torch.randn(D, D),
        table=torch.randn(10, D),
        cfg={"k": 1.0},
        SimpleNamespace=SimpleNamespace,
    )


@torch.no_grad()
@pytest.mark.parametrize("name", ACCEPTED)
@pytest.mark.parametrize("schedule", [TOGETHER, STAGGERED], ids=["together", "staggered"])
def test_an_accepted_block_gives_each_request_what_it_gets_alone(monkeypatch, name, schedule):
    (ref_out, ref_saves, _), (out, saves, groups) = run(monkeypatch, ACCEPTED[name], schedule, **constants())
    assert_close(ref_out, out)
    assert_close(ref_saves, saves)
    # One worker for the edit in a step, whatever step of its own each request is at.
    assert max(groups) == 1


@torch.no_grad()
@pytest.mark.parametrize("name", REFUSED)
def test_a_block_outside_the_form_is_refused_and_says_why(monkeypatch, name):
    source, message = REFUSED[name]
    ((_, errors, _),) = run(monkeypatch, source, modes=(True,), expect_error=True, **constants())
    for rid, messages in errors.items():
        assert messages and message in messages[0] and "without vectorized=True" in messages[0], (rid, messages)


def test_a_module_value_that_is_not_one_row_per_token_is_refused():
    # A batch dimension in front, or a scalar: handed over whole, a block could compute across requests.
    lengths = [3, 5, 2]
    batch = SimpleNamespace(size=3, spans=[(0, 3), (3, 5), (8, 2)], token_to_req=torch.repeat_interleave(torch.arange(3), torch.tensor(lengths)))
    worker = SimpleNamespace(batch=batch, batch_group=[0, 10], rows=[0, 3], pending=None)
    assert isinstance(VectorMediator._lift(worker, (torch.randn(10, D), None))[0], Tokens)
    for value in (torch.randn(1, 10, D), torch.tensor(2.0), (torch.randn(10, D), torch.randn(3, D))):
        with pytest.raises(NotVectorizable, match="does not have one row per token"):
            VectorMediator._lift(worker, value)


@torch.no_grad()
@pytest.mark.parametrize("name", ["token_norm_steering", "mean_norm_steering", "last_token", "monitor_with_where", "logit_lens", "step_number"])
def test_one_requests_tokens_do_not_reach_another_requests_results(monkeypatch, name):
    torch.manual_seed(5)
    inputs = [torch.randn(sum(n for _, n in spans), D) for spans in TOGETHER]
    changed = [x.clone() for x in inputs]
    changed[0][3:8] += 1.0  # request "b"'s prompt rows
    ((out, saves, _),) = run(monkeypatch, ACCEPTED[name], modes=(True,), inputs=inputs, **constants())
    ((out2, saves2, _),) = run(monkeypatch, ACCEPTED[name], modes=(True,), inputs=changed, **constants())
    for rid in "ac":
        assert_close(rows_of(TOGETHER, out, rid), rows_of(TOGETHER, out2, rid))
        assert_close(saves.get(rid, {}), saves2.get(rid, {}))
    assert not torch.equal(out[0][3:8], out2[0][3:8])


@torch.no_grad()
def test_a_request_without_the_edit_is_untouched(monkeypatch):
    ((out, _, _),) = run(monkeypatch, ACCEPTED["last_token"], modes=(True,), without=("b",), **constants())
    ((clean, _, _),) = run(monkeypatch, "pass", modes=(True,))
    assert_close(rows_of(TOGETHER, clean, "b"), rows_of(TOGETHER, out, "b"))
    assert not torch.equal(rows_of(TOGETHER, clean, "a")[0], rows_of(TOGETHER, out, "a")[0])


@torch.no_grad()
def test_a_block_without_a_loop_runs_a_requests_first_step_only(monkeypatch):
    source = "seen = nnsight.save(list())\nseen.append(model.decoder_blocks[0].output[-1].clone())\n"
    (_, ref_saves, _), (_, saves, _) = run(monkeypatch, source, STAGGERED)
    assert_close(ref_saves, saves)
    assert [len(saves[rid]["seen"]) for rid in "abd"] == [1, 1, 1]


@torch.no_grad()
@pytest.mark.parametrize("schedule", [TOGETHER, STAGGERED], ids=["together", "staggered"])
def test_the_loop_body_runs_once_per_step(monkeypatch, schedule):
    # Statements above the body's first read use the step number, and run once for each step a request runs.
    source = (
        "seen = nnsight.save(list())\n"
        "for step in tracer.all():\n"
        "    w = step * 1.0\n"
        "    seen.append(step)\n"
        "    " + H + "    h[:] += w * direction\n"
    )
    (ref_out, _, _), (out, saves, _) = run(monkeypatch, source, schedule, **constants())
    assert_close(ref_out, out)
    ran = {}
    for spans in schedule:
        for rid, _ in spans:
            ran[rid] = ran.get(rid, 0) + 1
    assert {rid: [int(step) for step in got["seen"]] for rid, got in saves.items()} == {rid: list(range(n)) for rid, n in ran.items()}


@torch.no_grad()
def test_names_the_callers_frame_binds_are_not_kept_state_when_the_body_binds_them_first(monkeypatch):
    # The edit is written in a function that has its own `h` and `step`.
    source = "last = nnsight.save(list())\n" + loop("h[:] += step * direction\nlast.append(h[-1].clone())")
    (ref_out, ref_saves, _), (out, saves, _) = run(monkeypatch, source, STAGGERED, h=torch.zeros(1), step=99, **constants())
    assert_close(ref_out, out)
    assert_close(ref_saves, saves)


def test_a_sum_over_the_tokens_of_integers_or_booleans_is_an_int64_and_their_mean_is_refused_as_pytorch_does():
    spans = [(0, 3), (3, 1), (4, 2)]
    batch = SimpleNamespace(size=3, spans=spans, token_to_req=torch.tensor([0, 0, 0, 1, 2, 2]))
    torch.manual_seed(0)
    x = torch.randint(-3, 4, (6, D), dtype=torch.int32)
    for call in (lambda t: (t > 0).sum(), lambda t: (t > 0).sum(dim=0), lambda t: t.sum(), lambda t: t.sum(0)):
        got = split(call(Tokens(x.clone(), batch)), batch)
        for part, (start, n) in zip(got, spans):
            alone = call(x[start : start + n])
            assert part.dtype == alone.dtype and torch.equal(part, alone), (part, alone)
    for call in (lambda t: t.mean(), lambda t: t.mean(dim=0)):
        with pytest.raises(RuntimeError) as alone:
            call(x[:3])
        with pytest.raises(RuntimeError, match=re.escape(str(alone.value))):
            call(Tokens(x.clone(), batch))


def test_a_named_tuple_is_split_into_one_named_tuple_per_request():
    Pair = namedtuple("Pair", "last count")
    batch = SimpleNamespace(size=2, spans=[(0, 3), (3, 1)])
    parts = split(Pair(Requests(torch.arange(2), batch), Tokens(torch.arange(4), batch)), batch)
    assert [type(part) for part in parts] == [Pair, Pair]
    assert [(int(part.last), part.count.tolist()) for part in parts] == [(0, [0, 1, 2]), (1, [3])]


@torch.no_grad()
def test_export_inside_a_vectorized_edit_writes_once_per_step_and_gives_each_request_its_rows(monkeypatch, tmp_path):
    writes = []

    def put(packed, shapes, **tags):
        path = tmp_path / f"{len(writes)}.bin"
        path.write_bytes(packed.contiguous().numpy().tobytes())
        writes.append(packed.clone())
        return [{"file": str(path), "offset": 0, "shape": list(shapes[0]), "dtype": str(packed.dtype), **tags}]

    monkeypatch.setattr(store, "put", put)
    source = (
        "records = nnsight.save(list())\n"
        "rows = nnsight.save(list())\n"
        "for step in tracer.all():\n"
        "    records.append(model.decoder_blocks[2].export())\n"
        "    rows.append(model.decoder_blocks[2].output.clone())\n"
    )
    ((_, saves, _),) = run(monkeypatch, source, STAGGERED, modes=(True,))
    assert len(writes) == len(STAGGERED)
    for rid, got in saves.items():
        assert len(got["records"]) == len(got["rows"]) > 0
        for record, rows in zip(got["records"], got["rows"]):
            assert torch.equal(store.read(record), rows)


def test_install_check_runs_the_edit_alone_and_past_an_end_of_sequence_token():
    from vllm import SamplingParams

    from nnsight.modeling.vllm.registration import Registration, bind_edits

    unrelated = Registration(SimpleNamespace(), "unrelated")
    submitted = []

    def generate(prompts, **kwargs):
        params = SamplingParams(**kwargs)
        submitted.append(bind_edits(prompts[0], params, [unrelated, edit])[1])
        return [SimpleNamespace(nnsight_error=None) for _ in prompts]

    edit = Registration(SimpleNamespace(generate=generate), "vectorized", vectorized=True)
    edit.check()
    (params,) = submitted
    assert params.extra_args["nnsight_registrations"] == ["vectorized"]
    assert params.ignore_eos and params.max_tokens == 2


def test_every_call_the_flat_rows_take_is_the_call_on_each_requests_own_rows():
    # Every Tensor method, over many argument patterns and four layouts of
    # request lengths, is refused or gives each request what the same call
    # gives on its own rows: what stands behind the name-based rules in `apply`.
    torch.manual_seed(0)
    patterns = [(), (0,), (1,), (-1,), (2,), (0, 1), (1, 0), (-1, 2, 4), (0.5,), ("tokens",), ("column",), ("request",), ("vector",), ("cube",), (0, True), (1, True), (-1, True), ((0, 1),), (2, -1)]
    keywords = [{}, {"dim": 0}, {"dim": 1}, {"dim": -1}, {"dim": 0, "keepdim": True}, {"dim": -1, "keepdim": True}]
    # Not Tensor calls a block makes, or not functions of the values: hooks, storage, sparse layouts, uninitialized memory, random draws.
    skipped = {"backward", "register_hook", "register_post_accumulate_grad_hook", "share_memory", "pin_memory", "storage", "untyped_storage", "numpy", "tolist", "item", "retain_grad", "save", "data_ptr", "element_size", "apply", "map", "new", "resize", "set", "is_shared", "to_dense", "dlpack", "stft", "istft", "refine_names", "rename", "align_to", "align_as", "random", "normal", "uniform", "bernoulli", "multinomial", "cauchy", "exponential", "geometric", "log_normal", "new_empty", "slice_inverse", "storage_offset", "size", "dim", "shape"}
    names = [n for n in dir(torch.Tensor) if not n.startswith("_") and not n.endswith("_") and callable(getattr(torch.Tensor, n)) and n not in skipped and not n.startswith("to_sparse")]

    def same(a, b):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            return a.shape == b.shape and a.dtype == b.dtype and torch.allclose(a.double(), b.double(), atol=1e-5, equal_nan=True)
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            return len(a) == len(b) and all(same(p, q) for p, q in zip(a, b))
        return type(a) is type(b) and bool(a == b)

    accepted, wrong, taken = 0, [], set()
    for lengths in ([3, 1, 5, 3], [1, 1, 1, 1], [2, 1, 4, 1], [3, 3, 3, 3]):  # mixed; all one token; as many rows as the width; equal
        spans = [(sum(lengths[:i]), n) for i, n in enumerate(lengths)]
        total = sum(lengths)
        x, y, vector, cube, per_request = torch.randn(total, D), torch.randn(total, D), torch.randn(D), torch.randn(2, D, D), torch.randn(4, D)

        def batch():
            ends = torch.tensor([start + n - 1 for start, n in spans])
            return SimpleNamespace(size=4, spans=spans, ends=ends, token_to_req=torch.repeat_interleave(torch.arange(4), torch.tensor(lengths)))

        def operand(a, group, rows=None, member=None):
            if a == "tokens":
                return Tokens(y.clone(), group) if group else y[rows]
            if a == "column":  # one number per token
                return Tokens(y[:, 0].clone(), group) if group else y[rows, 0]
            if a == "request":
                return Requests(per_request.clone(), group) if group else per_request[member]
            return {"vector": vector, "cube": cube}.get(a, a) if isinstance(a, str) else a

        for name, args, kw in itertools.product(names, patterns, keywords):
            if kw and args not in ((), ("tokens",)):
                continue
            member = getattr(torch.Tensor, name)
            group = batch()
            try:
                got = getattr(Tokens(x.clone(), group), name)(*[operand(a, group) for a in args], **kw)
            except Exception:
                continue  # refused, or not a call of this method at all
            alone = []
            try:
                for i, (start, n) in enumerate(spans):
                    alone.append(member(x[start : start + n].clone(), *[operand(a, None, slice(start, start + n), i) for a in args], **kw))
            except Exception:
                wrong.append((name, args, kw, lengths, "accepted a call that raises on a request's own rows"))
                continue
            accepted += 1
            taken.add(name)
            parts = split(got, group) if isinstance(got, (vectorized_module.Value, list, tuple)) else [got] * 4
            if not all(same(a, b) for a, b in zip(parts, alone)):
                wrong.append((name, args, kw, lengths, "differs from the call on a request's own rows"))
    assert not wrong, wrong[:10]
    assert accepted > 1500  # the check ran on a real share of the calls
    # The Tensor methods a block may call on a request's tokens, written down: a
    # PyTorch release that changes what `apply` infers from its tags fails here.
    # `cuda` is a conversion, and runs only where there is a device to move to.
    assert sorted(taken) == sorted(ACCEPTED_ON_TOKENS + ["cuda"] * torch.cuda.is_available()), sorted(taken)


@torch.no_grad()
def test_requests_running_several_edits_share_each_edits_one_worker(monkeypatch):
    # Two edits over overlapping sets of requests, and a request with a trace
    # of its own; the second edit reads what the first wrote.
    first = loop("h[:] += direction\nh[-1] += 1.0")
    second = "seen = nnsight.save(list())\n" + loop("seen.append(h[-1].clone())\nmodel.decoder_blocks[1].output = h * 2")
    trace = "t = nnsight.save(model.decoder_blocks[1].output.clone())\n"
    edits = {"a": ["first", "second"], "b": ["first"], "c": ["second"]}
    torch.manual_seed(1)
    inputs = [torch.randn(sum(n for _, n in spans), D) for spans in TOGETHER]
    results = []
    for is_vectorized in (False, True):
        engine = Engine(monkeypatch)
        for name, source in (("first", first), ("second", second)):
            block = Mediator(compile(source, "<edit>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": engine.model, "tracer": engine.tracer, **constants()})
            engine.requests.register(name, block, {}, vectorized=is_vectorized)
        for rid in "abc":
            engine.arrive(rid, edits=edits[rid], trace=trace if rid == "b" else None)
        outputs, groups = [], []
        for spans, x in zip(TOGETHER, inputs):
            outputs.append(engine.step(spans, x.clone()))
            groups.append(len(engine.requests.groups))
        finished = engine.finish("a", "b", "c")
        results.append((outputs, {rid: registered(request) for rid, request in finished.items()}, groups))
    (ref_out, ref_saves, _), (out, saves, groups) = results
    assert_close(ref_out, out)
    assert_close(ref_saves, saves)
    assert max(groups) == 2  # one worker for each edit


# Every place in nnsight that acts for the running block, file -> how many, and what a vectorized block gets there.
ENTRY_POINTS = {
    "intervention/eproperty.py": 1,  # a module's value read or replaced: a request the worker converts (`_lower`, `_lift`)
    "intervention/sites.py": 1,  # the same, for a site inside a module
    "intervention/envoy.py": 1,  # a module call: a request the worker converts (`_call`)
    "intervention/iterator.py": 2,  # an ordinary step loop: refused by the worker's `iteration`
    "intervention/tracer.py": 1,  # tracer.cache: not on `BlockTracer`
    "intervention/barrier.py": 1,  # tracer.barrier: not on `BlockTracer`
    "modeling/vllm/tracer.py": 1,  # tracer.batch: not on `BlockTracer`
    "modeling/vllm/batched.py": 1,  # tracer.batch.export: behind tracer.batch
    "modeling/vllm/store.py": 1,  # export: one write for the group (`exported`)
    "modeling/vllm/pp_interleaver.py": 1,  # Envoy.export on a pipeline stage: per-token values only
    "modeling/vllm/pp_envoys.py": 1,  # a parameter fetched from another stage: a constant
}


@pytest.mark.parametrize("without", [(), ("b",)])
def test_sampled_logits_and_samples_match_per_request(monkeypatch, without):
    class SampledNet(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.decoder_blocks = nn.ModuleList([nn.Linear(D, D) for _ in range(2)])
            self.logits = nn.Identity()
            self.samples = nn.Identity()

        def forward(self, x):
            for block in self.decoder_blocks:
                x = torch.tanh(block(x))
            return x

    def run_sampled(source):
        torch.manual_seed(7)
        inputs = [torch.randn(sum(n for _, n in spans), D) for spans in TOGETHER]
        results = []
        for is_vectorized in (False, True):
            engine = Engine(monkeypatch)
            engine.interleaver.shared = False
            engine.model = nnsight.NNsight(SampledNet(), interleaver=engine.interleaver)
            engine.interleaver.shared = True
            block = Mediator(
                compile(source, "<edit>", "exec"),
                {"torch": torch, "nnsight": nnsight},
                {"model": engine.model, "tracer": engine.tracer},
            )
            engine.requests.register("edit", block, {}, vectorized=is_vectorized)
            seen, logit_outs, sample_outs = [], [], []
            for spans, x in zip(TOGETHER, inputs):
                for req_id, _ in spans:
                    if req_id not in seen:
                        seen.append(req_id)
                        engine.arrive(req_id, edits=[] if req_id in without else ["edit"])
                engine.interleaver.mediators = []
                with engine.interleaver:
                    engine.requests.scope(engine.model, spans)
                    hidden = engine.model._module(x.clone())
                    ends = []
                    pos = 0
                    for _, n in spans:
                        ends.append(pos + n - 1)
                        pos += n
                    engine.requests.unflatten(engine.model)
                    logits_in = hidden[ends]  # [nrows, D]
                    logits_out = engine.model._module.logits(logits_in)
                    samples_out = engine.model._module.samples(logits_out.argmax(-1))
                logit_outs.append(logits_out)
                sample_outs.append(samples_out)
            finished = {}
            for req_id in seen:
                finished.update(engine.finish(req_id))
            results.append((logit_outs, sample_outs, {rid: registered(req) for rid, req in finished.items()}))
        return results

    # Reads of the last row, the first row, the whole value, and the sampled ids.
    read_src = (
        "last_l = nnsight.save(list())\n"
        "row0_l = nnsight.save(list())\n"
        "full_l = nnsight.save(list())\n"
        "samps = nnsight.save(list())\n"
        "for _ in tracer.all():\n"
        "    lg = model.logits.output\n"
        "    last_l.append(lg[-1:].clone())\n"
        "    row0_l.append(lg[0].clone())\n"
        "    full_l.append(lg.clone())\n"
        "    samps.append(model.samples.output.clone())\n"
    )
    (ref_lg, ref_sp, ref_s), (vec_lg, vec_sp, vec_s) = run_sampled(read_src)
    assert_close(ref_lg, vec_lg)
    assert_close(ref_sp, vec_sp)
    assert_close(ref_s, vec_s)
    for rid in ("a", "c"):
        assert vec_s[rid]["last_l"][0].shape == (1, D)
        assert vec_s[rid]["row0_l"][0].shape == (D,)
        assert vec_s[rid]["full_l"][0].shape == (1, D)
        assert vec_s[rid]["samps"][0].shape == (1,)

    inplace_src = "for _ in tracer.all():\n    model.logits.output[:] += 0.25\n"
    (ref_lg, ref_sp, _), (vec_lg, vec_sp, _) = run_sampled(inplace_src)
    assert_close(ref_lg, vec_lg)
    assert_close(ref_sp, vec_sp)

    swap_src = (
        "for _ in tracer.all():\n"
        "    model.logits.output = model.logits.output * 2.0 + 0.1\n"
        "    model.samples.output = model.samples.output * 0 + 3\n"
    )
    (ref_lg, ref_sp, _), (vec_lg, vec_sp, _) = run_sampled(swap_src)
    assert_close(ref_lg, vec_lg)
    assert_close(ref_sp, vec_sp)


def test_a_sampled_value_is_one_row_per_request_before_unflatten_and_on_an_earlier_pipeline_stage():
    lengths = [3, 5, 2]
    batch = SimpleNamespace(size=3, spans=[(0, 3), (3, 5), (8, 2)], token_to_req=torch.repeat_interleave(torch.arange(3), torch.tensor(lengths)))
    # The batch group is still the token span: `Requests.unflatten` has not run.
    worker = SimpleNamespace(
        batch=batch,
        batch_group=[0, 10],
        rows=[0, 3],
        interleaver=SimpleNamespace(root=lambda: SimpleNamespace(path="engine")),
        pending=Pending(Event.VALUE, "engine.logits"),
    )
    lifted = VectorMediator._lift(worker, torch.randn(3, D))
    assert isinstance(lifted, Requests) and lifted.shape == (1, D)
    worker.pending = Pending(Event.VALUE, "engine.decoder_blocks.3.output")
    assert isinstance(VectorMediator._lift(worker, torch.randn(10, D)), Tokens)

    assert VectorMediator._whole(Requests(torch.randn(3, 1, D), batch), sampled=True).shape == (3, D)
    assert VectorMediator._whole(Requests(torch.zeros(3, 1, dtype=torch.long), batch), sampled=True).shape == (3,)
    for bad in (Tokens(torch.randn(10, D), batch), Requests(torch.randn(3), batch), Requests(torch.randn(3, 2, D), batch)):
        with pytest.raises(NotVectorizable):
            VectorMediator._whole(bad, sampled=True)


class AttachedProbe(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(11)
        self.w = nn.Parameter(torch.randn(D, D))

    def forward(self, x):
        return x @ self.w


def no_coalescer(monkeypatch, **kwargs):
    engine = Engine(monkeypatch, **kwargs)
    engine.interleaver.coalescer = None
    return engine


def install(engine, name, source, vectorized=True):
    block = Mediator(compile(source, "<edit>", "exec"), {"torch": torch, "nnsight": nnsight}, {"model": engine.model, "tracer": engine.tracer})
    engine.requests.register(name, block, {}, vectorized=vectorized)


@torch.no_grad()
def test_token_wise_and_attached_token_wise_calls_run_without_a_coalescer(monkeypatch):
    source = "logits = nnsight.save(list())\n" + loop(
        "h[:] = model.decoder_blocks[0].mix(h)\n"
        "h[:] = model.probe(h)\n"
        "logits.append(model.output_projection(h[-1:]).clone())\n"
    )
    torch.manual_seed(3)
    inputs = [torch.randn(sum(n for _, n in spans), D) for spans in TOGETHER]
    results = []
    for is_vectorized in (False, True):
        engine = no_coalescer(monkeypatch)
        probe = AttachedProbe()
        engine.interleaver.shared = False
        engine.model._add_envoy("probe", probe)
        engine.interleaver.shared = True
        engine.interleaver.tokenwise.add(probe)  # as `nnsight_attach(..., rows="token")` does
        install(engine, "edit", source, vectorized=is_vectorized)
        for rid in "abc":
            engine.arrive(rid, edits=["edit"])
        outputs = [engine.step(spans, x.clone()) for spans, x in zip(TOGETHER, inputs)]
        finished = engine.finish("a", "b", "c")
        results.append((outputs, {rid: registered(request) for rid, request in finished.items()}))
    (ref_out, ref_saves), (out, saves) = results
    assert_close(ref_out, out)
    assert_close(ref_saves, saves)


@torch.no_grad()
def test_a_pipeline_stage_without_a_coalescer_runs_a_vectorized_module_call(monkeypatch):
    module_map = PPModuleMap(1)
    module_map.set_derived_owners({f"decoder_blocks.{i}": 0 for i in range(4)})
    link = SimpleNamespace(world=1, peers=[], drop=lambda req: None, kept=Kept())
    engine = no_coalescer(monkeypatch, interleaver=PPInterleaver(module_map, link, local_rank=0, device=torch.device("cpu")), pp=True)
    install(engine, "edit", loop("h[:] = model.decoder_blocks[0].mix(h)"))
    for rid in "abc":
        engine.arrive(rid, edits=["edit"])
    x = torch.randn(10, D)
    out = engine.step(PREFILL, x.clone())
    (group,) = engine.requests.groups
    assert group.exception is None and group.looped
    assert not torch.equal(out, Engine(monkeypatch).step(PREFILL, x.clone()))
    engine.finish("a", "b", "c")


def test_a_call_that_is_not_token_wise_is_refused_without_a_coalescer(monkeypatch):
    engine = no_coalescer(monkeypatch)
    install(engine, "edit", loop("h[:] = model.decoder_blocks[0](h)"))
    for rid in "abc":
        engine.arrive(rid, edits=["edit"])
    engine.step(PREFILL, torch.randn(10, D))
    (taken,) = engine.finish("a", "b", "c")["a"].harvested.values()
    assert "not declared token-wise" in taken["error"]["message"]


@torch.no_grad()
def test_a_vectorized_edit_on_a_live_engine_matches_per_request(vllm_gpt2_uncached):
    model = vllm_gpt2_uncached
    prompts = ["The Eiffel Tower is in", "Hello world", "A long time ago in a galaxy far away"]
    steps = 4

    def generate():
        outputs = model.generate(prompts, max_tokens=steps, temperature=0.0, ignore_eos=True)
        return outputs, [list(output.outputs[0].token_ids) for output in outputs]

    runs = []
    for vectorized in (False, True):
        with model.edit(vectorized=vectorized) as (tracer, edit):
            last = nnsight.save([])
            for step in tracer.all():
                h = model.transformer.h[5].output
                h[:] = h * 0.5
                last.append(model.transformer.h[8].output[-1].clone())
        try:
            runs.append(generate())
        finally:
            edit.clear()

    (reference, ref_tokens), (outputs, tokens) = runs
    assert tokens == ref_tokens
    assert tokens != generate()[1]  # the edit changed the generation
    for ref, out in zip(reference, outputs):
        assert len(out.saves["last"]) == steps
        for a, b in zip(ref.saves["last"], out.saves["last"]):
            assert torch.allclose(a, b, atol=1e-3)


def test_a_block_outside_the_form_is_refused_when_installed_and_taken_off(vllm_gpt2_uncached):
    model = vllm_gpt2_uncached
    with pytest.raises(RuntimeError, match="NotVectorizable: A Python value"):
        with model.edit(vectorized=True) as (tracer, edit):
            for step in tracer.all():
                h = model.transformer.h[5].output
                if h[-1].sum() > 0:
                    h[:] += 1
    assert edit.cleared and edit not in model._installed_edits


@torch.no_grad()
def test_installing_runs_the_edit_alone_beside_an_installed_edit_that_fails_on_its_prompts(vllm_gpt2_uncached):
    model = vllm_gpt2_uncached
    with model.edit() as (tracer, unrelated):
        third = model.transformer.h[0].output[2]  # a one-token prompt has no third token
    try:
        h, step = torch.zeros(1), 99  # names the block binds before it reads them
        with model.edit(vectorized=True) as (tracer, edit):
            for step in tracer.all():
                h = model.transformer.h[5].output
                h[:] = h * 0.5
        assert not edit.cleared and edit in model._installed_edits
        edit.clear()
    finally:
        unrelated.clear()


@torch.no_grad()
@pytest.mark.parametrize("vectorized", [False, True])
def test_a_stage_that_does_not_report_sends_no_registered_saves(monkeypatch, vectorized):
    def sent(reports):
        engine = Engine(monkeypatch)
        engine.requests.reports = reports  # a pipeline stage's `_reports_saves`
        install(engine, "edit", "seen = nnsight.save(list())\n" + loop("seen.append(h[-1].clone())"), vectorized=vectorized)
        for rid in "abc":
            engine.arrive(rid, edits=["edit"])
        for spans in TOGETHER:
            engine.step(spans, torch.randn(sum(n for _, n in spans), D))
        return {rid: registered(request) for rid, request in engine.finish("a", "b", "c").items()}

    assert {rid: len(saves["seen"]) for rid, saves in sent(lambda worker: True).items()} == {"a": 3, "b": 3, "c": 2}
    assert sent(lambda worker: False) == {}


def test_vectorized_is_refused_with_batched_or_serve():
    from nnsight.modeling.vllm import VLLM

    with pytest.raises(NotImplementedError, match="serve="):
        VLLM.edit(SimpleNamespace(), vectorized=True, serve="http://localhost:1")
    with pytest.raises(ValueError, match="not both"):
        VLLM.edit(SimpleNamespace(), vectorized=True, batched=True)


def test_every_place_nnsight_acts_for_the_running_block_has_a_decision():
    # A new entry point fails here until someone decides what a vectorized block gets there.
    import pathlib
    import re

    import nnsight as package

    root = pathlib.Path(package.__file__).parent
    asks = re.compile(r"Mediator\.current\(|Mediator\.running\(\)|getcurrent\(\)\.mediator\(\)")
    found = {}
    for path in root.rglob("*.py"):
        name = path.relative_to(root).as_posix()
        if name in ("modeling/vllm/vectorized.py", "intervention/interleaver.py"):  # the worker itself, and the definitions
            continue
        count = sum(1 for line in path.read_text().splitlines() if asks.search(line) and not line.lstrip().startswith("#"))
        if count:
            found[name] = count
    assert found == ENTRY_POINTS


ACCEPTED_ON_TOKENS = [
    'abs', 'acos', 'acosh', 'add', 'all', 'amax', 'amin', 'aminmax', 'angle', 'any', 'argmax', 'argmin', 'asin', 'asinh', 'atan', 'atan2', 'atanh',
    'bfloat16', 'bool', 'ceil', 'clamp', 'clamp_max', 'clamp_min', 'clip', 'clone', 'conj', 'conj_physical', 'contiguous', 'copysign', 'cos', 'cosh',
    'count_nonzero', 'cpu', 'deg2rad', 'dequantize', 'detach', 'digamma', 'div', 'double', 'eq', 'erf', 'erfc', 'erfinv', 'exp', 'exp2', 'expm1',
    'flatten', 'float', 'float_power', 'floor', 'fmax', 'fmin', 'fmod', 'frac', 'frexp', 'ge', 'gt', 'half', 'hardshrink', 'heaviside', 'hypot', 'i0',
    'igamma', 'igammac', 'index', 'int', 'isfinite', 'isinf', 'isnan', 'isneginf', 'isposinf', 'ldexp', 'le', 'lgamma', 'log', 'log10', 'log1p',
    'log2', 'log_softmax', 'logaddexp', 'logaddexp2', 'logical_and', 'logical_not', 'logical_or', 'logical_xor', 'logit', 'logsumexp', 'long', 'lt',
    'matmul', 'max', 'maximum', 'mean', 'min', 'minimum', 'module_load', 'mul', 'mvlgamma', 'nan_to_num', 'nansum', 'narrow', 'ne', 'neg',
    'nextafter', 'norm', 'permute', 'polygamma', 'positive', 'pow', 'prod', 'rad2deg', 'reciprocal', 'relu', 'remainder', 'reshape', 'resolve_conj',
    'resolve_neg', 'round', 'rsqrt', 'select', 'sgn', 'sigmoid', 'sign', 'signbit', 'sin', 'sinc', 'sinh', 'softmax', 'sqrt', 'square', 'squeeze',
    'std', 'sub', 'sum', 'tan', 'tanh', 'to', 'true_divide', 'trunc', 'unfold', 'unsqueeze', 'var', 'view', 'xlogy',
]
