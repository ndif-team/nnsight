
import gc
import threading
import weakref

import pytest
import torch
import nnsight
import torch.nn as nn

from nnsight.intervention.envoy import Envoy
from nnsight.intervention.interleaver import OutOfOrderError


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 8)
        self.fc2 = nn.Linear(8, 8)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


@pytest.fixture
def x():
    return torch.randn(2, 8)


def reference_grad(model, x):
    """The gradient flowing into fc1's output, computed with plain autograd."""
    a1 = model.fc1(x)
    a1.retain_grad()
    model.fc2(torch.relu(a1)).sum().backward()
    return a1.grad


class TestBackward:
    def test_grad_matches_reference(self, x):
        torch.manual_seed(0)
        model = MLP()
        envoy = Envoy(model)
        captured = {}
        with envoy.trace(x):
            a1 = envoy.fc1.output
            loss = envoy.output.sum()
            with loss.backward():
                captured["g"] = a1.grad.clone()
        assert torch.allclose(captured["g"], reference_grad(model, x))

    def test_grad_edit_is_visible(self, x):
        model = MLP()
        envoy = Envoy(model)
        captured = {}
        with envoy.trace(x):
            a1 = envoy.fc1.output
            loss = envoy.output.sum()
            with loss.backward():
                captured["g1"] = a1.grad.clone()
                a1.grad = a1.grad * 2
                captured["g2"] = a1.grad.clone()
        assert torch.equal(captured["g2"], captured["g1"] * 2)

    def test_grad_edit_propagates_downstream(self, x):
        # Doubling fc1's output gradient doubles fc1's weight gradient.
        model = MLP()
        envoy = Envoy(model)
        with envoy.trace(x):
            a1 = envoy.fc1.output
            loss = envoy.output.sum()
            with loss.backward():
                a1.grad = a1.grad * 2
        edited = model.fc1.weight.grad.clone()

        model.zero_grad()
        a1 = model.fc1(x)
        model.fc2(torch.relu(a1)).sum().backward()
        reference = model.fc1.weight.grad

        assert torch.allclose(edited, 2 * reference)

    def test_multiple_grads_in_backward_order(self, x):
        model = MLP()
        envoy = Envoy(model)
        captured = {}
        with envoy.trace(x):
            a1 = envoy.fc1.output
            a2 = envoy.fc2.output
            loss = envoy.output.sum()
            with loss.backward():
                # fc2's gradient flows first, then fc1's.
                captured["g2"] = a2.grad.clone()
                captured["g1"] = a1.grad.clone()
        assert captured["g1"].shape == (2, 8)
        assert captured["g2"].shape == (2, 8)

    def test_out_of_order_grad_raises(self, x):
        model = MLP()
        envoy = Envoy(model)
        with pytest.raises(OutOfOrderError):
            with envoy.trace(x):
                a1 = envoy.fc1.output
                a2 = envoy.fc2.output
                loss = envoy.output.sum()
                with loss.backward():
                    a1.grad  # fc1's gradient flows last...
                    a2.grad  # ...so requesting fc2's now is out of order

    def test_grad_escapes_via_variable(self, x):
        # Values assigned in the (nested) backward block reach the caller.
        model = MLP()
        envoy = Envoy(model)
        with envoy.trace(x):
            a1 = envoy.fc1.output
            loss = envoy.output.sum()
            with loss.backward():
                g = nnsight.save(a1.grad.clone())
        assert torch.allclose(g, reference_grad(model, x))


class _RaiseInBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        raise RuntimeError("boom in backward")


class RaisesInBackward(MLP):
    """An MLP whose backward fails between fc2 and fc1, before fc1's gradient."""

    def forward(self, x):
        return self.fc2(_RaiseInBackward.apply(torch.relu(self.fc1(x))))


class TestFailedBackward:
    def test_parked_block_is_unwound(self, x):
        # The block waits for fc1's gradient and the backward fails first. A block
        # left parked keeps its frame, and with it the forward's tensors and graph;
        # once the thread that ran it has exited, nothing can free them. So the
        # trace runs on a thread of its own, as a server runs each request.
        envoy = Envoy(RaisesInBackward())
        refs = []
        errors = []

        def run():
            try:
                with envoy.trace(x):
                    a1 = envoy.fc1.output
                    loss = envoy.output.sum()
                    with loss.backward():
                        refs.append(weakref.ref(a1))
                        a1.grad
            except RuntimeError as error:
                errors.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()

        assert [str(e) for e in errors] == ["boom in backward"]
        errors.clear()
        gc.collect()
        assert refs and refs[0]() is None


class TestBareBackward:
    def test_backward_without_with_block_is_untouched(self):
        t = torch.tensor([2.0], requires_grad=True)
        (t * 3).sum().backward()
        assert torch.equal(t.grad, torch.tensor([3.0]))


class _BatchEnvoy(Envoy):
    """An Envoy that stacks each invoke's tensor input into one batch."""

    def _batch_size(self, *inputs, **kwargs):
        return inputs[0].shape[0] if inputs else 0

    def _batch(self, invokes, fn):
        return (torch.cat([inputs[0] for inputs, _ in invokes]),), {}


class PatchEmbedding(nn.Module):
    """A ViT's patches: the gradient reaches `first` transposed."""

    shape = (3, 8, 8)

    def __init__(self):
        super().__init__()
        self.first = nn.Conv2d(3, 6, kernel_size=2, stride=2)
        self.last = nn.Linear(6, 3)

    def forward(self, x):
        return self.last(self.first(x).flatten(2).transpose(1, 2))


class Summed(nn.Module):
    """The gradient reaches `first` expanded over the summed dimension."""

    shape = (5, 4)

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 6)

    def forward(self, x):
        return self.first(x).sum(-1)


class ExtraRows(nn.Module):
    """The gradient reaches `first` as the end of a larger one."""

    shape = (5, 4)

    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 6)
        self.last = nn.Linear(6, 3)

    def forward(self, x):
        rows = self.first(x)
        return self.last(torch.cat([torch.ones_like(rows), rows]))[len(rows) :]


class TestBatchedGradientLayout:
    """An invoke's gradient is right whatever memory layout autograd gives it."""

    @pytest.fixture(params=[PatchEmbedding, Summed, ExtraRows])
    def model(self, request):
        torch.manual_seed(0)
        return request.param()

    @staticmethod
    def solo(model, x, scale=1):
        """Plain autograd: the gradient at `first`, and at its weight with that scaled."""
        a = model.first(x)
        a.register_hook(lambda grad: grad * scale)
        model.zero_grad()
        seen = []
        a.register_hook(lambda grad: seen.append(grad / scale))
        handle = model.first.register_forward_hook(lambda *_: a)
        model(x).square().sum().backward()
        handle.remove()
        return seen[0], model.first.weight.grad.clone()

    @pytest.mark.parametrize("target", [0, 1])
    def test_read(self, model, target):
        xs = [torch.randn(2, *model.shape), torch.randn(1, *model.shape)]
        expected, _ = self.solo(model, xs[target])

        envoy = _BatchEnvoy(model)
        captured = {}
        with envoy.trace() as tracer:
            for index, x in enumerate(xs):
                with tracer.invoke(x):
                    if index == target:
                        a = envoy.first.output
                        with envoy.output.square().sum().backward():
                            captured["grad"] = nnsight.save(a.grad.clone())

        assert torch.allclose(captured["grad"], expected, atol=1e-5)

    @pytest.mark.parametrize("target", [0, 1])
    def test_edit(self, model, target):
        xs = [torch.randn(2, *model.shape), torch.randn(1, *model.shape)]
        _, expected = self.solo(model, xs[target], scale=3)

        model.zero_grad()
        envoy = _BatchEnvoy(model)
        with envoy.trace() as tracer:
            for index, x in enumerate(xs):
                with tracer.invoke(x):
                    if index == target:
                        a = envoy.first.output
                        with envoy.output.square().sum().backward():
                            a.grad = a.grad * 3

        assert torch.allclose(model.first.weight.grad, expected, rtol=1e-4, atol=1e-5)
