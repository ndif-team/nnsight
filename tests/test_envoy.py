
import abc
import typing
import weakref

import pytest
import torch
import nnsight
import torch.nn as nn

from nnsight import NNsightDeprecationWarning

from nnsight.intervention.envoy import Envoy, traceable


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)
        self.act = nn.ReLU()


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(8, 8)
        self.mlp = MLP()


class Model(nn.Module):
    def __init__(self, n_layers=3):
        super().__init__()
        self.embed = nn.Linear(8, 8)
        self.layers = nn.ModuleList([Block() for _ in range(n_layers)])
        self.head = nn.Linear(8, 8)


_SCALE = 3


def module_paths(module):
    return {"model" if name == "" else f"model.{name}" for name, _ in module.named_modules()}


@pytest.fixture
def module():
    return Model()


@pytest.fixture
def envoy(module):
    return Envoy(module)


class TestOutsideInterleaving:
    def test_output_outside_a_trace(self, envoy):
        # Reading an activation with no run to read it from names the location and
        # the reason. Not an AttributeError: raised from a property, that is taken
        # for "no such attribute" and comes back out of __getattr__ naming `output`.
        with pytest.raises(ValueError, match="outside of interleaving"):
            envoy.embed.output

    def test_input_outside_a_trace(self, envoy):
        with pytest.raises(ValueError, match="outside of interleaving"):
            envoy.embed.input


class TestTree:
    def test_root_path(self, envoy):
        assert envoy.path == "model"

    def test_mirrors_module_tree(self, envoy, module):
        paths = {node.path for node in envoy.modules()}
        assert paths == module_paths(module)

    @pytest.mark.parametrize(
        "expected",
        [
            "model.embed",
            "model.layers",
            "model.layers.0",
            "model.layers.0.mlp",
            "model.layers.0.mlp.fc",
            "model.head",
        ],
    )
    def test_known_paths_present(self, envoy, expected):
        paths = {node.path for node in envoy.modules()}
        assert expected in paths

    def test_attribute_access(self, envoy):
        assert isinstance(envoy.embed, Envoy)
        assert isinstance(envoy.layers, Envoy)
        assert envoy.embed.path == "model.embed"

    def test_modulelist_children_indexed(self, envoy):
        layer0 = getattr(envoy.layers, "0")
        assert isinstance(layer0, Envoy)
        assert layer0.path == "model.layers.0"
        assert layer0.mlp.fc.path == "model.layers.0.mlp.fc"

    def test_iter_yields_direct_children(self, envoy, module):
        # __iter__ is direct children only, not the whole subtree.
        assert [e._module for e in envoy] == [m for _, m in module.named_children()]

    def test_iter_modulelist_yields_layers(self, envoy, module):
        # `for layer in model.layers:` yields each block, not the ModuleList
        # itself or nested submodules.
        layers = list(envoy.layers)
        assert [layer._module for layer in layers] == list(module.layers)
        assert [layer.path for layer in layers] == [
            f"model.layers.{i}" for i in range(len(module.layers))
        ]

    def test_modules_matches_module_count(self, envoy, module):
        # modules() is the recursive walk over the whole tree.
        assert len(envoy.modules()) == len(list(module.named_modules()))

    def test_envoy_wraps_correct_module(self, envoy, module):
        assert envoy.embed._module is module.embed
        assert getattr(envoy.layers, "0")._module is module.layers[0]


class WithExtras(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 8)
        self.config = "cfg"

    def forward(self, x):
        return self.fc(x)

    def describe(self):
        return "hello"


class TestAttributePassthrough:
    def test_non_module_attr(self):
        envoy = Envoy(WithExtras())
        assert envoy.config == "cfg"

    def test_method_passthrough(self):
        envoy = Envoy(WithExtras())
        assert envoy.describe() == "hello"

    def test_child_resolves_without_passthrough(self):
        envoy = Envoy(WithExtras())
        assert isinstance(envoy.fc, Envoy)

    def test_missing_attr_raises(self):
        envoy = Envoy(WithExtras())
        with pytest.raises(AttributeError):
            envoy.does_not_exist

    def test_unregistered_module_is_wrapped(self):
        model = WithExtras()
        envoy = Envoy(model)
        # a module reachable on the torch module but not mirrored as a child
        object.__setattr__(model, "extra", nn.Linear(4, 4))
        wrapped = envoy.extra
        assert isinstance(wrapped, Envoy)
        assert wrapped.path == "model.extra"
        assert wrapped._module is model.extra


class TestRepr:
    def test_matches_torch_repr(self, envoy, module):
        assert repr(envoy) == repr(module)

    def test_modulelist_compression(self, envoy):
        assert "(0-2): 3 x Block(" in repr(envoy)

    def test_leaf_repr(self, envoy):
        assert repr(envoy.embed) == "Linear(in_features=8, out_features=8, bias=True)"

    def test_repr_tracks_added_module(self, envoy, module):
        envoy.extra = nn.Linear(4, 2)
        assert repr(envoy) == repr(module)
        assert "(extra): Linear(in_features=4, out_features=2, bias=True)" in repr(envoy)

    def test_repr_tracks_replaced_module(self, envoy, module):
        envoy.head = nn.Linear(8, 16)
        assert repr(envoy) == repr(module)


class TestSetattr:
    def test_added_module_becomes_envoy(self, envoy):
        envoy.extra = nn.Linear(8, 8)
        assert isinstance(envoy.extra, Envoy)
        assert envoy.extra.path == "model.extra"

    def test_added_module_registered_on_torch_module(self, envoy, module):
        layer = nn.Linear(8, 8)
        envoy.extra = layer
        assert module.extra is layer
        assert "model.extra" in {node.path for node in envoy.modules()}

    def test_added_nested_module_builds_subtree(self, envoy):
        envoy.extra = Block()
        paths = {node.path for node in envoy.modules()}
        assert "model.extra.mlp.fc" in paths

    def test_a_child_refuses_a_new_attribute(self, envoy):
        # A payload names a child by path on a receiver whose envoy has no such
        # attribute.
        child = envoy.head
        with pytest.raises(AttributeError, match="takes no new attributes"):
            child.label = "tag"
        assert "label" not in child.__dict__
        # A private name and a name it was built with are accepted, and a root
        # stays open for its wrapper's own attributes.
        child._note = "tag"
        child.path = child.path
        envoy.label = "tag"
        assert envoy.label == "tag"

    def test_a_subclass_can_combine_with_a_metaclass(self, module):
        class Described(typing.Protocol):
            def describe(self) -> str: ...

        class Abstract(Envoy, abc.ABC):
            pass

        class Typed(Envoy, Described):
            pass

        class Registered(type):
            pass

        class Mixin(metaclass=Registered):
            pass

        class Combined(Registered, type(Envoy)):
            pass

        class Mixed(Envoy, Mixin, metaclass=Combined):
            pass

        for cls in (Abstract, Typed, Mixed):
            assert cls(module).path == "model"

    def test_a_subclass_defined_in_a_script_pickles_by_source(self, module):
        # A subclass the receiver cannot import travels by source, and its
        # __init__ keeps this module's globals, so the name below resolves there.
        from nnsight.intervention.serialization import dumps, loads

        class Scaled(Envoy):
            def __init__(self, module, **kwargs):
                Envoy.__init__(self, module, **kwargs)
                self.scale = _SCALE

        received = loads(dumps(Scaled))
        envoy = received(module)
        assert envoy.scale == _SCALE

    def test_replace_dedupes_children(self, envoy, module):
        before = len(list(envoy))
        new_head = nn.Linear(8, 8)
        envoy.head = new_head
        assert len(list(envoy)) == before
        assert envoy.head._module is new_head
        assert module.head is new_head

    def test_replace_no_duplicate_paths(self, envoy):
        envoy.head = nn.Linear(8, 8)
        paths = [node.path for node in envoy.modules()]
        assert len(paths) == len(set(paths))


class Stack(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(n)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class SharedStack(nn.Module):
    """A ModuleList holding one module twice — torch still indexes three entries."""

    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(8, 8)
        self.layers = nn.ModuleList([self.shared, nn.Linear(8, 8), self.shared])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TestSharedEntries:
    @pytest.fixture
    def shared(self):
        return Envoy(SharedStack())

    def test_every_entry_is_indexable(self, shared):
        # `named_children()` deduplicates by identity, so entry 2 used to be
        # missing entirely and `layers[2]` raised IndexError.
        assert len(list(shared.layers)) == 3
        assert shared.layers[1]._module is shared._module.layers[1]
        assert shared.layers[2]._module is shared._module.shared

    def test_a_shared_entry_is_the_one_envoy(self, shared):
        assert shared.layers[0] is shared.shared
        assert shared.layers[2] is shared.shared

    def test_a_shared_module_is_listed_once(self, shared):
        # The same rule torch's named_modules() follows.
        assert len(shared.modules()) == len(list(shared._module.named_modules()))

    def test_the_repr_shows_every_entry(self, shared):
        assert "(0-2): 3 x Linear" in repr(shared.layers)

    def test_a_shared_list_traces(self, shared):
        x = torch.randn(1, 8)
        with shared.trace(x):
            middle = shared.layers[1].output.save()
        module = shared._module
        assert torch.allclose(middle, module.layers[1](module.shared(x)))


class AdapterLayer(nn.Module):
    """A layer holding the module it replaced, as an adapter's layer does."""

    def __init__(self, inner):
        super().__init__()
        self.base_layer = inner
        self.extra = nn.Linear(8, 8)

    def forward(self, x):
        return self.base_layer(x) + self.extra(x)


class TestUpdate:
    """`_update` re-points the tree at a module whose structure may have changed."""

    def test_entries_the_module_gained_and_lost_follow_it(self):
        stack = Envoy(Stack())
        kept = stack.layers[1]
        # Wrap one layer in place and add a sibling; the module changed, the tree did not.
        module = stack._module
        module.layers[1] = AdapterLayer(module.layers[1])
        module.tail = nn.Linear(8, 8)
        stack._update(module)

        assert {node.path for node in stack.modules()} == module_paths(module)
        # The envoy of a module still in the tree is the same object, re-pointed.
        assert stack.layers[1] is kept and kept._module is module.layers[1]
        assert stack.layers[1].base_layer.path == "model.layers.1.base_layer"
        assert stack.tail.path == "model.tail"
        assert [child.path for child in stack._children] == [
            f"model.{name}" for name, _ in module.named_children()
        ]

        # Take the wrapper out again: its children go, the held module is back.
        module.layers[1] = module.layers[1].base_layer
        del module.tail
        stack._update(module)
        assert {node.path for node in stack.modules()} == module_paths(module)
        assert stack.layers[1] is kept and kept._module is module.layers[1]
        assert "base_layer" not in kept.__dict__ and "tail" not in stack.__dict__
        assert stack.interleaver.envoys[id(module.layers[1])] is kept

    def test_a_dropped_entry_that_shares_its_module_keeps_the_other_entry(self):
        shared = Envoy(SharedStack())
        module = shared._module
        first = shared.layers[0]
        assert shared.layers[2] is first
        # Entry 2 goes; the module stays, under entry 0 and `shared`.
        module.layers = nn.ModuleList(list(module.layers)[:2])
        shared._update(module)
        assert {node.path for node in shared.modules()} == module_paths(module)
        assert shared.layers[0] is first and shared.shared is first
        assert len(list(shared.layers)) == 2
        assert shared.interleaver.envoys[id(module.shared)] is first

    def test_aliases_of_a_dropped_entry_go_with_it(self):
        stack = Envoy(Stack(), rename={"layers": "blocks", "layers.1": "second"})
        module = stack._module
        assert stack.blocks is stack.layers and stack.second is stack.layers[1]
        del module.layers
        module.tail = nn.Linear(8, 8)
        stack._update(module)
        assert "layers" not in stack.__dict__ and "blocks" not in stack.__dict__
        assert "second" not in stack.__dict__ and not stack._aliases
        assert {node.path for node in stack.modules()} == module_paths(module)

    def test_the_same_structure_is_only_re_pointed(self):
        # Swapping meta weights for real ones: every envoy is the same object,
        # in the same order, re-pointed at the new module's entry.
        stack = Envoy(Stack())
        before = [node for node in stack.modules()]
        fresh = Stack()
        stack._update(fresh)
        assert [node for node in stack.modules()] == before
        assert all(node._module is fresh.get_submodule(node.path.removeprefix("model.")) for node in before if node.path != "model")
        assert stack._module is fresh

    def test_the_updated_tree_traces(self):
        stack = Envoy(Stack())
        module = stack._module
        module.layers[1] = AdapterLayer(module.layers[1])
        stack._update(module)
        x = torch.randn(1, 8)
        with stack.trace(x):
            into = stack.layers[1].input.save()
            held = stack.layers[1].base_layer.output.save()
            whole = stack.layers[1].output.save()
        assert torch.allclose(held, module.layers[1].base_layer(into))
        assert torch.allclose(whole, held + module.layers[1].extra(into))


class TestRebuiltContainer:
    """A container rebuilt from modules the tree already wraps — truncating layers."""

    @pytest.fixture
    def stack(self):
        return Envoy(Stack())

    def test_the_entries_are_kept(self, stack):
        stack.layers = nn.ModuleList(list(stack._module.layers)[:2])
        assert len(list(stack.layers)) == 2
        assert [layer.path for layer in stack.layers] == [
            "model.layers.0",
            "model.layers.1",
        ]

    def test_the_tree_still_mirrors_the_module(self, stack):
        stack.layers = nn.ModuleList(list(stack._module.layers)[:2])
        assert {node.path for node in stack.modules()} == module_paths(stack._module)

    def test_a_truncated_stack_traces(self, stack):
        stack.layers = nn.ModuleList(list(stack._module.layers)[:2])
        x = torch.randn(1, 8)
        with stack.trace(x):
            last = stack.layers[1].output.save()
        assert torch.allclose(last, stack._module(x))

    def test_gpt2_truncated_blocks(self):
        # Keeping the first four blocks of a real model is the ordinary way a
        # user hits this; every block is already wrapped, so the new ModuleList
        # used to end up with no children at all.
        from nnsight.modeling.transformers import TransformersModel

        model = TransformersModel(
            "openai-community/gpt2", task="text-generation", dispatch=True
        )
        model.transformer.h = nn.ModuleList(list(model.transformer._module.h)[:4])
        assert len(list(model.transformer.h)) == 4
        with model.trace("Hello"):
            hidden = model.transformer.h[3].output.save()
        assert hidden.shape[-1] == model._module.config.n_embd


class TestReplacement:
    def test_a_replacement_keeps_its_index(self):
        # Remove-then-append put the new child last, shifting every index after
        # it, so `envoy[2]` named the module the wrapped module holds at 3.
        net = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8), nn.Tanh())
        sequential = Envoy(net)
        setattr(sequential, "1", nn.Identity())  # `sequential[1] = ...` is not a thing
        assert [type(child._module) for child in sequential] == [type(m) for m in net]
        assert isinstance(sequential[1]._module, nn.Identity)
        assert isinstance(sequential[3]._module, nn.Tanh)

    def test_a_replaced_module_is_deregistered(self, envoy, module):
        # Left registered, the replaced module would come back as an alias of
        # its replacement and serve the replacement's values.
        old_module = module.head
        old_envoy = envoy.head  # held, so the registry entry can't just be collected
        envoy.head = nn.Identity()
        assert id(old_module) not in envoy.interleaver.envoys
        envoy.spare = old_module
        assert envoy.spare is not old_envoy
        assert envoy.spare.path == "model.spare"


class SelfNaming(nn.Module):
    """A property returning the module itself, as `base_model` does on a base model."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(8, 8)

    @property
    def base_model(self):
        return self

    def forward(self, x):
        return self.layer(x)


class TestSelfNamingAttribute:
    def test_it_resolves_to_this_envoy(self):
        envoy = Envoy(SelfNaming())
        assert envoy.base_model is envoy
        assert envoy.interleaver.envoys[id(envoy._module)] is envoy

    def test_it_adds_no_path_to_the_tree(self):
        envoy = Envoy(SelfNaming())
        before = {node.path for node in envoy.modules()}
        envoy.base_model
        assert {node.path for node in envoy.modules()} == before

    def test_a_rename_through_it_resolves(self):
        # A duplicate envoy re-ran `aliasing.bind` on the same module: RecursionError.
        envoy = Envoy(SelfNaming(), rename={"base_model.layer": "inner"})
        assert envoy.inner is envoy.layer


class TestTraceable:
    def _model(self):
        ran = []

        class Decorated(Envoy):
            @traceable
            def run(self, value):
                ran.append(value)
                return value

        return Decorated(nn.Linear(8, 8)), ran

    def test_direct_call_runs(self):
        model, ran = self._model()
        out = model.run(5)  # not a with block -> just runs
        assert out == 5
        assert ran == [5]

    def test_with_block_traces(self):
        model, ran = self._model()
        escaped = None
        with model.run(7):
            escaped = nnsight.save("body")
        assert ran == [7]  # the method ran via interleave
        assert escaped == "body"  # the block body ran too

    def test_called_while_interleaving_runs(self):
        model, ran = self._model()
        # Calling a traceable method from inside a trace just runs it.
        with model.trace(torch.randn(1, 8)):
            model.run(9)
        assert 9 in ran


class TestLookup:
    def test_getitem_indexes_children(self, envoy):
        assert envoy.layers[0].path == "model.layers.0"
        assert envoy.layers[2].path == "model.layers.2"

    def test_len_of_modulelist(self, envoy):
        assert len(envoy.layers) == 3

    # -- truthiness ------------------------------------------------------
    #
    # `__bool__` mirrors the wrapped module rather than falling back to
    # `__len__`, which a module that is not a container does not have.

    @pytest.mark.parametrize(
        "path",
        [
            pytest.param("", id="root"),
            pytest.param("layers.0", id="block"),
            pytest.param("layers.0.mlp.fc", id="linear"),
            pytest.param("layers", id="modulelist"),
        ],
    )
    def test_an_envoy_is_truthy(self, envoy, path):
        assert bool(envoy.get(path) if path else envoy) is True

    def test_if_envoy_does_not_raise(self, envoy):
        # The idiom that hit it, rather than `bool()` spelled out.
        if envoy.layers[0].mlp.fc:
            reached = True
        assert reached
        assert (envoy.head or None) is envoy.head

    def test_an_empty_container_is_falsy_like_the_module(self, module):
        # Mirroring the module keeps a container's emptiness meaningful:
        # torch says an empty ModuleList is falsy, so this does too.
        module.spare = nn.ModuleList()
        envoy = Envoy(module)

        assert bool(module.spare) is False
        assert bool(envoy.spare) is False
        assert len(envoy.spare) == 0

    def test_get_dotted_path_to_envoy(self, envoy):
        assert envoy.get("layers.0.mlp").path == "model.layers.0.mlp"

    def test_get_reaches_parameter(self, envoy):
        assert envoy.get("head.weight").shape == (8, 8)

    def test_modules_children_first_then_self(self, envoy):
        result = envoy.modules()
        assert result[-1] is envoy  # self comes last
        assert all(isinstance(node, Envoy) for node in result)

    def test_modules_matches_full_tree(self, envoy, module):
        assert {node.path for node in envoy.modules()} == module_paths(module)

    def test_modules_include_fn_filters(self, envoy):
        linears = envoy.modules(include_fn=lambda e: isinstance(e._module, nn.Linear))
        assert linears
        assert all(isinstance(e._module, nn.Linear) for e in linears)

    def test_named_modules_pairs_path_and_envoy(self, envoy, module):
        named = dict(envoy.named_modules())
        assert set(named) == module_paths(module)
        assert named["model.head"].path == "model.head"


def assert_parents(root):
    """Every envoy's `parent` is the envoy whose `_children` holds it."""
    assert root.parent is None
    for node in root.modules():
        for child in node._children:
            assert child.parent is node, (child.path, node.path)


class TestParent:
    def test_each_child_points_at_its_parent(self, envoy):
        assert_parents(envoy)
        assert envoy.layers[1].mlp.parent is envoy.layers[1]
        assert envoy.layers.parent is envoy

    def test_root_walks_up_to_the_model(self, envoy):
        assert envoy.layers[2].mlp.fc.root is envoy
        assert envoy.root is envoy

    def test_the_link_is_weak(self, envoy):
        assert isinstance(envoy.layers[0].__dict__["_parent"], weakref.ref)

    def test_an_alias_does_not_change_the_parent(self, module):
        # `first_mlp` binds on the root, but the envoy it names is still layer 0's.
        model = Envoy(module, rename={"mlp": "block_mlp", "layers.0.mlp": "first_mlp"})
        assert_parents(model)
        assert model.layers[0].block_mlp.parent is model.layers[0]
        assert model.first_mlp is model.layers[0].mlp
        assert model.first_mlp.parent is model.layers[0]

    def test_a_shared_module_keeps_its_first_parent(self):
        shared = Envoy(SharedStack())
        assert_parents(shared)
        # `shared` comes first in the module, so the root is its parent; the
        # container's two entries naming it are aliases of that one envoy.
        assert shared.layers[0] is shared.shared
        assert shared.shared.parent is shared
        assert shared.layers[1].parent is shared.layers

    def test_a_replaced_child_takes_its_new_parent(self, envoy):
        envoy.layers[0].mlp = nn.Linear(8, 8)
        assert envoy.layers[0].mlp.parent is envoy.layers[0]
        assert_parents(envoy)

    def test_links_survive_update(self, envoy):
        kept = envoy.layers[1].mlp
        module = Model(n_layers=4)
        envoy._update(module)
        assert_parents(envoy)
        assert envoy.layers[1].mlp is kept and kept.parent is envoy.layers[1]
        # An entry the new module gained is built under its own parent.
        assert envoy.layers[3].parent is envoy.layers
        assert envoy.layers[3].attn.root is envoy


class TestRename:
    def test_name_alias_binds_everywhere(self, module):
        # A single-component alias binds wherever that name resolves.
        envoy = Envoy(module, rename={"mlp": "block_mlp"})
        for i in range(len(envoy.layers)):
            assert envoy.layers[i].block_mlp is envoy.layers[i].mlp

    def test_original_name_still_works(self, module):
        envoy = Envoy(module, rename={"mlp": "block_mlp"})
        assert envoy.layers[0].mlp is envoy.layers[0].block_mlp

    def test_deep_path_mounts_on_root(self, module):
        envoy = Envoy(module, rename={"layers.0.mlp": "first_mlp"})
        assert envoy.first_mlp is envoy.layers[0].mlp
        # ...and only on the root (not on a block, which can't resolve the path).
        assert not hasattr(envoy.layers[1], "first_mlp")

    def test_modulelist_mount(self, module):
        envoy = Envoy(module, rename={"layers": "blocks"})
        assert envoy.blocks[0] is envoy.layers[0]

    def test_relative_path_alias(self, module):
        envoy = Envoy(module, rename={"layers.1": "second"})
        assert envoy.second is envoy.layers[1]

    def test_numeric_index_alias(self, module):
        envoy = Envoy(module, rename={"0": "zero"})
        assert envoy.layers.zero is envoy.layers[0]

    def test_multiple_aliases(self, module):
        envoy = Envoy(module, rename={"embed": ["e", "emb"]})
        assert envoy.e is envoy.embed
        assert envoy.emb is envoy.embed

    def test_leading_dot_is_noop(self, module):
        envoy = Envoy(module, rename={".mlp": "m"})
        assert envoy.layers[0].m is envoy.layers[0].mlp

    def test_aliases_do_not_double_count_tree(self, module):
        # Aliases are extra references, not new children.
        plain = {node.path for node in Envoy(module).modules()}
        aliased = {node.path for node in Envoy(module, rename={"mlp": "block_mlp"}).modules()}
        assert plain == aliased

    def test_repr_shows_direct_and_mounted_aliases(self, module):
        envoy = Envoy(module, rename={"embed": ["e", "emb"], "layers.0.mlp": "first_mlp"})
        r = repr(envoy)
        assert "e/emb/embed" in r  # direct child, decorated
        assert "(first_mlp):" in r  # deep mount, own line

    def test_get_resolves_alias(self, module):
        envoy = Envoy(module, rename={"layers": "blocks"})
        assert envoy.get("blocks.0.mlp") is envoy.layers[0].mlp

    # -- collisions ------------------------------------------------------
    #
    # Aliases bind with `object.__setattr__`, so before these checks anything
    # already under the name was overwritten in silence.

    def test_alias_shadowing_envoy_state_raises(self, module):
        # `path`, `interleaver` and the rest are set in `__init__`, so they are
        # instance attributes rather than class ones — the class-namespace scan
        # never saw them, and an alias overwrote them in silence.
        for state in ("path", "interleaver", "_module"):
            with pytest.raises(ValueError, match="would shadow"):
                Envoy(module, rename={"head": state})

    def test_alias_shadowing_a_module_attribute_raises(self, module):
        # An alias lands in the envoy's `__dict__`, which wins over the
        # `__getattr__` fallthrough — so it hides the wrapped model's own name
        # with nothing said. `eval` is `nn.Module`'s; `training` is its state.
        for owned in ("eval", "training", "parameters"):
            with pytest.raises(ValueError, match="would shadow"):
                Envoy(module, rename={"head": owned})

    def test_a_name_the_module_does_not_have_is_fine(self, module):
        # The check is the module's own surface, not a blocklist: a name it
        # never answered to is still a usable alias.
        envoy = Envoy(module, rename={"head": "readout"})
        assert envoy.readout.path == "model.head"

    def test_alias_shadowing_a_sibling_child_raises(self, module):
        # `head` and `embed` both exist; aliasing one to the other's name would
        # leave the original in the tree but unreachable by name, so an
        # intervention written against it would land on the wrong module.
        with pytest.raises(ValueError) as info:
            Envoy(module, rename={"head": "embed"})

        message = str(info.value)
        assert "rename" in message
        assert "'embed'" in message
        assert "child module" in message

    def test_alias_shadowing_an_envoy_attribute_raises(self, module):
        # Shadowing `trace` used to break `model.trace(...)` itself, surfacing
        # much later as a TypeError about the context manager protocol.
        with pytest.raises(ValueError) as info:
            Envoy(module, rename={"head": "trace"})

        assert "Envoy.trace" in str(info.value)

    @pytest.mark.parametrize("alias", ["output", "input", "inputs", "source"])
    def test_alias_shadowing_an_eproperty_raises(self, module, alias):
        # These are data descriptors whose __get__ raises outside interleaving,
        # so the conflict has to be found without reading them. Previously
        # `output` failed with "Cannot access `model.output` outside of
        # interleaving", which never mentions `rename`.
        with pytest.raises(ValueError) as info:
            Envoy(module, rename={"head": alias})

        assert "rename" in str(info.value)

    def test_two_paths_claiming_one_alias_raises(self, module):
        # Self-contradictory: one silently won by dict insertion order.
        with pytest.raises(ValueError) as info:
            Envoy(module, rename={"embed": "dup", "head": "dup"})

        assert "already bound" in str(info.value)

    # -- collisions that are not collisions ------------------------------

    def test_alias_equal_to_its_own_name_is_a_noop(self, module):
        # One `rename` is meant to be reusable across architectures that spell
        # the same module differently. Pairing `{"attn": "attn"}` with an alias
        # for the other spelling is the normal way to write that, so a key
        # aliased to its own name must stay harmless.
        envoy = Envoy(module, rename={"attn": "attn", "self_attn": "attn"})

        assert envoy.layers[0].attn is envoy.layers[0]._module.attn or isinstance(
            envoy.layers[0].attn, Envoy
        )

    def test_unresolvable_key_is_still_skipped(self, module):
        # The cross-architecture case: a key that names nothing here is skipped,
        # not an error.
        envoy = Envoy(module, rename={"layers": "blocks", "decoder.layers": "blocks"})

        assert envoy.blocks[0] is envoy.layers[0]

    def test_two_paths_to_the_same_module_share_an_alias(self, module):
        # Tied weights: two keys reaching one module bind the same object, so
        # the second is a no-op rather than a conflict.
        module.tied = module.head
        envoy = Envoy(module, rename={"head": "out", "tied": "out"})

        assert envoy.out is envoy.head


class TestDevice:
    def test_device_of_parameters(self, envoy):
        assert envoy.device == torch.device("cpu")

    def test_devices_set(self, envoy):
        assert envoy.devices == {torch.device("cpu")}

    def test_device_none_when_parameterless(self):
        assert Envoy(nn.ReLU()).device is None

    def test_devices_empty_when_parameterless(self):
        assert Envoy(nn.ReLU()).devices == set()

    def test_to_returns_self_for_chaining(self, envoy):
        assert envoy.to("cpu") is envoy

    def test_cpu_returns_self(self, envoy):
        assert envoy.cpu() is envoy


class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(8, 8)
        self.b = nn.Linear(8, 8)

    def forward(self, x):
        return self.b(self.a(x))


class TestResult:
    def test_result_is_the_forward_output(self):
        model = Envoy(nn.Linear(8, 8))
        x = torch.randn(2, 8)
        expected = model._module(x)
        with model.trace(x) as tracer:
            out = nnsight.save(tracer.result)
        assert torch.equal(out, expected)

    def test_result_after_a_module_output(self):
        model = Envoy(TwoLayer())
        x = torch.randn(2, 8)
        expected = model._module(x)
        with model.trace(x) as tracer:
            _ = model.a.output  # advance the run partway first
            out = nnsight.save(tracer.result)
        assert torch.equal(out, expected)

    def test_result_before_earlier_location_is_out_of_order(self):
        from nnsight.intervention.interleaver import OutOfOrderError

        model = Envoy(TwoLayer())
        x = torch.randn(2, 8)
        # Asking for the result first parks the worker on "result" for the whole
        # run, so a later request for an already-passed location is out of order.
        with pytest.raises(OutOfOrderError):
            with model.trace(x) as tracer:
                _ = tracer.result
                _ = model.a.output


class TestTracerCls:
    def test_trace_uses_custom_tracer_class(self):
        from nnsight.intervention.tracer import InterleavingTracer

        seen = []

        class MyTracer(InterleavingTracer):
            def execute(self, code):
                seen.append("trace")
                super().execute(code)

        envoy = Envoy(nn.Linear(8, 8))
        with envoy.trace(torch.randn(1, 8), tracer_cls=MyTracer) as tracer:
            out = envoy.output.save()
        assert isinstance(tracer, MyTracer)
        assert seen == ["trace"]
        assert out.shape[-1] == 8

    def test_session_uses_custom_tracer_class(self):
        from nnsight.tracing.tracer import Tracer

        seen = []

        class MySession(Tracer):
            def execute(self, code):
                seen.append("session")
                super().execute(code)

        envoy = Envoy(nn.Linear(8, 8))
        with envoy.session(tracer_cls=MySession) as session:
            _ = 1 + 1
        assert isinstance(session, MySession)
        assert seen == ["session"]


class TestDeprecatedIterAliases:
    def test_model_iter_warns_and_returns_iterations(self, envoy):
        from nnsight.intervention.iterator import Iterations

        with pytest.warns(NNsightDeprecationWarning, match="model.iter"):
            iterations = envoy.iter
        assert isinstance(iterations, Iterations)

    def test_model_all_warns_and_returns_iterations(self, envoy):
        from nnsight.intervention.iterator import Iterations

        with pytest.warns(NNsightDeprecationWarning, match=r"model\.all\(\)"):
            iterations = envoy.all()
        assert isinstance(iterations, Iterations)

    def test_all_warns_once(self, envoy):
        # all() builds the range directly, so only model.all() warns (not model.iter).
        with pytest.warns(NNsightDeprecationWarning) as record:
            envoy.all()
        assert sum("deprecated" in str(w.message) for w in record) == 1


class TestTraceBypass:
    def test_trace_false_returns_output(self):
        # trace=False bypasses tracing: run the module and return its output.
        envoy = Envoy(nn.Linear(8, 4))
        out = envoy.trace(torch.randn(2, 8), trace=False)
        assert isinstance(out, torch.Tensor)
        assert tuple(out.shape) == (2, 4)

    def test_trace_true_returns_tracer(self):
        from nnsight.intervention.tracer import InterleavingTracer

        envoy = Envoy(nn.Linear(8, 4))
        assert isinstance(envoy.trace(torch.randn(2, 8)), InterleavingTracer)


class TestMultipleWrappers:
    """Several independent Envoys (each its own Interleaver) over the SAME module."""

    def test_two_wrappers_agree(self):
        model = TwoLayer()
        w1, w2 = Envoy(model), Envoy(model)
        x = torch.randn(2, 8)
        with w1.trace(x) as t1:
            o1 = nnsight.save(t1.result)
        with w2.trace(x) as t2:
            o2 = nnsight.save(t2.result)
        assert torch.allclose(o1, o2)

    def test_modifications_are_independent(self):
        model = TwoLayer()
        w1, w2 = Envoy(model), Envoy(model)
        x = torch.randn(2, 8)
        with w1.trace(x) as t:
            baseline = nnsight.save(t.result)
        with w1.trace(x) as t:
            w1.a.output[:] = 0
            edited = nnsight.save(t.result)
        with w2.trace(x) as t:
            clean = nnsight.save(t.result)
        assert not torch.allclose(edited, baseline)
        assert torch.allclose(clean, baseline)

    def test_three_wrappers_agree(self):
        model = TwoLayer()
        x = torch.randn(2, 8)
        outs = []
        for _ in range(3):
            w = Envoy(model)
            with w.trace(x) as t:
                outs.append(nnsight.save(t.result))
        assert torch.allclose(outs[0], outs[1]) and torch.allclose(outs[1], outs[2])

    def test_intermediate_saves_match_across_wrappers(self):
        model = TwoLayer()
        w1, w2 = Envoy(model), Envoy(model)
        x = torch.randn(2, 8)
        with w1.trace(x):
            a1 = w1.a.output.save()
        with w2.trace(x):
            a2 = w2.a.output.save()
        assert torch.allclose(a1, a2)


class Scan(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        return self.proj(x)


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8)

    def forward(self, x):
        return self.proj(x)


class MixerBlock(nn.Module):
    """One child under one native name, of a class that varies per block."""

    def __init__(self, mixer):
        super().__init__()
        self.norm = nn.LayerNorm(8)
        self.mixer = mixer

    def forward(self, x):
        return x + self.mixer(self.norm(x))


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([MixerBlock(Scan()), MixerBlock(Attn()), MixerBlock(Scan())])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class TwoNorms(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.LayerNorm(8)
        self.b = nn.LayerNorm(8)

    def forward(self, x):
        return self.b(self.a(x))


class TestRenameByClass:
    def test_a_class_key_binds_where_one_child_is_of_that_class(self):
        model = Envoy(Hybrid(), rename={Scan: "linear_attn", Attn: "self_attn"})
        assert model.blocks[0].linear_attn is model.blocks[0].mixer
        assert model.blocks[2].linear_attn is model.blocks[2].mixer
        assert model.blocks[1].self_attn is model.blocks[1].mixer
        assert "linear_attn" not in model.blocks[1].__dict__ and "self_attn" not in model.blocks[0].__dict__
        assert model.get("blocks.1.self_attn") is model.blocks[1].mixer

    def test_it_is_recorded_as_an_alias_of_the_child_name(self):
        model = Envoy(Hybrid(), rename={Scan: "linear_attn"})
        assert model.blocks[0]._aliases["linear_attn"] == "mixer"
        assert "(linear_attn/mixer):" in repr(model.blocks[0])
        assert "(mixer):" in repr(model.blocks[1])

    def test_a_class_key_can_take_several_aliases_and_mix_with_paths(self):
        model = Envoy(Hybrid(), rename={Scan: ["linear_attn", "ssm"], "norm": "input_layernorm", "blocks": "layers"})
        assert model.blocks[0].ssm is model.blocks[0].linear_attn is model.blocks[0].mixer
        assert model.layers[0].input_layernorm is model.blocks[0].norm

    def test_two_matching_children_is_an_error(self):
        with pytest.raises(ValueError, match="matches 2 modules under `model` \\(a, b\\)"):
            Envoy(TwoNorms(), rename={nn.LayerNorm: "norm"})

    def test_the_alias_serves_the_child(self):
        model = Envoy(Hybrid(), rename={Scan: "linear_attn"})
        x = torch.randn(2, 8)
        with model.trace(x):
            through_alias = model.blocks[0].linear_attn.output.save()
            through_name = model.blocks[2].mixer.output.save()
        assert through_alias.shape == (2, 8) and through_name.shape == (2, 8)


class TestEpropertyRepr:
    """An eproperty with a description is one line of the repr; its stub's return annotation follows an arrow."""

    def test_annotated_stub_shows_its_return_type(self):
        from nnsight.intervention.eproperty import eproperty

        @eproperty(description="the block's output as a tensor")
        def typed(self, value) -> torch.Tensor:
            return value

        @eproperty(description="whatever comes out")
        def untyped(self, value):
            return value

        assert str(typed) == "(typed) -> Tensor: the block's output as a tensor"
        assert str(untyped) == "(untyped): whatever comes out"

    def test_repr_line_is_the_eproperty_str(self):
        from nnsight.intervention.eproperty import eproperty

        class Typed(Envoy):
            @eproperty(description="a view")
            def view(self, value) -> torch.Tensor:
                return value

        envoy = Typed(torch.nn.Linear(2, 2))
        assert "(view) -> Tensor: a view" in repr(envoy)


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.h = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])
        self.ln_f = nn.LayerNorm(8)


class Wrapped(nn.Module):
    """A backbone under a name that differs by architecture, beside a head."""

    def __init__(self):
        super().__init__()
        self.transformer = Backbone()
        self.head = nn.Linear(8, 8)


class TestRenameWildcard:
    def test_a_wildcard_stands_for_whichever_entry_holds_the_rest(self):
        model = Envoy(Wrapped(), rename={"*.h": "layers"})
        assert model.layers is model.transformer.h
        assert model._aliases["layers"] == "transformer.h"
        assert "layers" not in model.transformer.__dict__

    def test_a_wildcard_matching_two_modules_is_an_error(self):
        with pytest.raises(ValueError, match="'h.\\*' matches 2 modules under `model.transformer` \\(h.0, h.1\\)"):
            Envoy(Wrapped(), rename={"h.*": "block"})

    def test_a_wildcard_matching_nothing_is_skipped(self):
        model = Envoy(Wrapped(), rename={"*.layers": "layers"})
        assert "layers" not in model.__dict__

    def test_a_wildcard_alias_is_a_spelling_for_envoys(self):
        class Block(Envoy):
            pass

        model = Envoy(Wrapped(), rename={"*.h": "layers"}, envoys={"layers.*": Block, "layers": Block})
        assert type(model.layers) is Block
        assert all(type(block) is Block for block in model.layers)
        assert type(model.transformer.ln_f) is Envoy

    def test_a_key_that_binds_nowhere_is_no_spelling(self):
        class Block(Envoy):
            pass

        # `model.transformer` resolves from no envoy (the root's path is not
        # part of a key), so no `backbone` alias exists for `envoys=` to match.
        model = Envoy(Wrapped(), rename={"model.transformer": "backbone"}, envoys={"backbone": Block})
        assert "backbone" not in model.__dict__
        assert type(model.transformer) is Envoy


class TestParameters:
    def test_param_is_the_parameter_itself(self, envoy, module):
        assert envoy.head.param("weight") is module.head.weight
        assert envoy.layers[1].mlp.fc.param("bias") is module.layers[1].mlp.fc.bias

    def test_the_attribute_still_reaches_the_parameter(self, envoy, module):
        assert envoy.head.weight is module.head.weight

    def test_the_interleaver_answers_parameter_reads(self):
        from nnsight.intervention.interleaver import Interleaver

        class Fetching(Interleaver):
            def parameter(self, envoy, name):
                return torch.full((2,), 7.0)

        envoy = Envoy(nn.Sequential(nn.ReLU()), interleaver=Fetching())
        assert torch.equal(envoy[0].param("weight"), torch.full((2,), 7.0))

    def test_a_module_without_the_parameter_raises(self, envoy):
        with pytest.raises(AttributeError, match="act"):
            envoy.layers[0].mlp.act.param("weight")

    def test_inside_a_trace_it_computes_like_the_module(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Linear(8, 8)
                self.head = nn.Linear(8, 4)

            def forward(self, x):
                return self.head(torch.relu(self.body(x)))

        model = nnsight.NNsight(Net())
        x = torch.randn(2, 8)
        with model.trace(x):
            hidden = model.body.output
            by_call = model.head(hidden).save()
            by_weight = (hidden @ model.head.param("weight").T + model.head.param("bias")).save()
        assert torch.allclose(by_call, by_weight)
