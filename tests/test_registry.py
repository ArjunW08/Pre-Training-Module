"""Tests for component registration and lookup."""

import pytest

from ptm import registry


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", {})


def test_register_get_build(clean_registry):
    @registry.register("thing", "box")
    class Box:
        def __init__(self, size, colour="red"):
            self.size, self.colour = size, colour

    assert registry.get("thing", "box") is Box
    box = registry.build("thing", {"type": "box", "colour": "blue"}, size=3)
    assert (box.size, box.colour) == (3, "blue")
    assert registry.names("thing") == ["box"]


def test_duplicate_name_is_an_error(clean_registry):
    registry.register("thing", "box")(object)
    with pytest.raises(ValueError, match="already registered"):
        registry.register("thing", "box")(dict)


def test_unknown_names_are_clear_errors(clean_registry):
    registry.register("thing", "box")(object)
    with pytest.raises(KeyError, match="no component kind 'shape'"):
        registry.get("shape", "box")
    with pytest.raises(KeyError, match="no thing named 'bag'; known: \\['box'\\]"):
        registry.get("thing", "bag")
    with pytest.raises(KeyError, match="no 'type'"):
        registry.build("thing", {"size": 1})


def test_model_components_are_registered():
    import ptm.models.builder  # noqa: F401

    assert "mha" in registry.names("attention")
    assert "pre_norm" in registry.names("block")
    assert "learned" in registry.names("positional")
