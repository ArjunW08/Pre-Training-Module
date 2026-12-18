"""Component registry: @register(kind, name) decorator and build(kind, cfg) lookup."""

from collections.abc import Callable, Mapping
from typing import Any

_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {}


def register(kind: str, name: str) -> Callable:
    """Register a class or function under (kind, name)."""

    def decorator(obj):
        names = _REGISTRY.setdefault(kind, {})
        if name in names:
            raise ValueError(f"{kind} {name!r} is already registered (by {names[name].__qualname__})")
        names[name] = obj
        return obj

    return decorator


def get(kind: str, name: str) -> Callable[..., Any]:
    if kind not in _REGISTRY:
        raise KeyError(f"no component kind {kind!r}; known kinds: {sorted(_REGISTRY)}")
    if name not in _REGISTRY[kind]:
        raise KeyError(f"no {kind} named {name!r}; known: {sorted(_REGISTRY[kind])}")
    return _REGISTRY[kind][name]


def build(kind: str, cfg: Mapping[str, Any], **extra: Any) -> Any:
    """Create the component named by cfg["type"], passing the other keys (and extra) as kwargs."""
    if "type" not in cfg:
        raise KeyError(f"{kind} config has no 'type': {dict(cfg)}")
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    return get(kind, cfg["type"])(**extra, **kwargs)


def names(kind: str) -> list[str]:
    return sorted(_REGISTRY.get(kind, {}))
