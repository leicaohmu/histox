"""Record the arguments a module was constructed with, for hx.save/hx.load."""

import functools
import inspect
from typing import Any, Dict, Optional

__all__ = ['RecordsInitArgs', 'init_args_of']

_ATTR = '_histox_init_args'


class RecordsInitArgs:
    """Mixin: remember the arguments of the outermost ``__init__`` call.

    Every subclass's ``__init__`` is wrapped. When an object is constructed,
    the arguments of the first (outermost) ``__init__`` are stored, so a model
    can be rebuilt as ``cls(**init_args)`` by :func:`histox.load`. Nested
    ``super().__init__`` calls are not recorded. Constructors with ``*args``
    are not recorded either.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get('__init__')
        if init is None or getattr(init, '_histox_records_init_args', False):
            return
        signature = inspect.signature(init)

        @functools.wraps(init)
        def wrapped(self, *args, **kw):
            if _ATTR not in self.__dict__:
                self.__dict__[_ATTR] = _bind(signature, self, args, kw)
            init(self, *args, **kw)

        wrapped._histox_records_init_args = True  # type: ignore[attr-defined]
        cls.__init__ = wrapped  # type: ignore[misc]


def _bind(signature: inspect.Signature, obj: Any, args: tuple, kw: dict) -> Optional[Dict[str, Any]]:
    try:
        bound = signature.bind(obj, *args, **kw)
    except TypeError:
        return None
    bound.apply_defaults()
    out: Dict[str, Any] = {}
    params = list(signature.parameters.values())[1:]  # skip self
    for p in params:
        value = bound.arguments.get(p.name, p.default)
        if p.kind == p.VAR_POSITIONAL:
            if value:
                return None
        elif p.kind == p.VAR_KEYWORD:
            out.update(value or {})
        else:
            out[p.name] = value
    return out


def init_args_of(module: Any) -> Optional[Dict[str, Any]]:
    """Recorded constructor arguments of ``module``, or None if unknown."""
    getter = getattr(module, 'get_init_args', None)
    if callable(getter):
        return getter()
    return module.__dict__.get(_ATTR)
