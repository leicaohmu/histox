"""Save and load PyTorch models with their HistoX metadata.

A saved model is a directory holding two files:

* ``model.safetensors``: the weights (``model.pt`` if the ``safetensors``
  package is not installed).
* ``histox_model.json``: how to rebuild the model (its class and constructor
  arguments) and what it expects (model card, tile specification), plus the
  HistoX and PyTorch versions that wrote it.
"""

import importlib
import json
import os
from dataclasses import dataclass, field
from os.path import exists, isdir, isfile, join
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

if TYPE_CHECKING:
    import torch
    from histox.model._card import ModelCard
    from histox.slide.tile_spec import TileSpec

__all__ = ['save', 'load', 'load_info', 'ModelInfo']

FORMAT = 'histox-model'
FORMAT_VERSION = 1
INFO_FILE = 'histox_model.json'
SAFETENSORS_FILE = 'model.safetensors'
TORCH_FILE = 'model.pt'


@dataclass
class ModelInfo:
    """Metadata of a saved model, as returned by :func:`histox.load_info`.

    A model returned by :func:`histox.load` carries it as ``model.histox_info``.

    Attributes:
        format (str): ``'histox-model'``, or ``'legacy-mil'`` /
            ``'legacy-tile'`` for models saved by older HistoX trainers.
        class_path (str, optional): Import path of the model class.
        init_args (dict, optional): Arguments the class is constructed with.
        card (ModelCard, optional): Model card.
        tile_spec (TileSpec, optional): How input tiles were extracted.
        config (dict): Free-form configuration saved with the model.
        histox_version (str, optional): HistoX version that saved the model.
        torch_version (str, optional): PyTorch version that saved the model.
        path (str, optional): Where the model was loaded from.
    """

    format: str = FORMAT
    class_path: Optional[str] = None
    init_args: Optional[Dict[str, Any]] = None
    card: Optional["ModelCard"] = None
    tile_spec: Optional["TileSpec"] = None
    config: Dict[str, Any] = field(default_factory=dict)
    histox_version: Optional[str] = None
    torch_version: Optional[str] = None
    path: Optional[str] = None
    builder: str = 'init'
    extractor: Optional[Dict[str, Any]] = None
    weights_file: Optional[str] = None


# -----------------------------------------------------------------------------
# JSON encoding of constructor arguments

def _encode(value: Any, where: str) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, tuple):
        return {'__tuple__': [_encode(v, where) for v in value]}
    if isinstance(value, list):
        return [_encode(v, where) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        if '__tuple__' in value:
            raise TypeError(f"{where}: the key '__tuple__' is reserved.")
        return {k: _encode(v, f"{where}.{k}") for k, v in value.items()}
    try:
        import numpy as np
        if isinstance(value, np.generic):
            return value.item()
    except ImportError:
        pass
    raise TypeError(
        f"{where} is a {type(value).__name__}, which cannot be written to "
        f"{INFO_FILE}. Pass JSON-compatible init_args= to histox.save(), or "
        "build the model yourself and load the weights with "
        "histox.load(path, model=model).")


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict):
        if set(value) == {'__tuple__'}:
            return tuple(_decode(v) for v in value['__tuple__'])
        return {k: _decode(v) for k, v in value.items()}
    return value


def _class_path(obj: Any) -> str:
    cls = type(obj)
    return f'{cls.__module__}.{cls.__qualname__}'


def _import_class(path: str) -> type:
    module, _, name = path.rpartition('.')
    if not module or '<locals>' in path:
        raise ValueError(
            f"Cannot import model class '{path}'. Define the class at module "
            "level, or build the model yourself and use "
            "histox.load(path, model=model).")
    obj: Any = importlib.import_module(module)
    for part in name.split('.'):
        obj = getattr(obj, part)
    return obj


# -----------------------------------------------------------------------------

def save(
    model: "torch.nn.Module",
    path: str,
    *,
    card: Optional["ModelCard"] = None,
    tile_spec: Optional["TileSpec"] = None,
    config: Optional[Dict[str, Any]] = None,
    init_args: Optional[Dict[str, Any]] = None,
    overwrite: bool = False,
) -> str:
    """Save a PyTorch model and its metadata to a directory.

    Subclasses of :class:`histox.nn.Aggregator` and
    :class:`histox.nn.TileEncoder` record the arguments they were built
    with, so they can be rebuilt by :func:`histox.load` without further
    information. For any other :class:`torch.nn.Module`, pass ``init_args``,
    or rebuild the model yourself and pass it to :func:`histox.load` as
    ``model=``.

    Args:
        model (torch.nn.Module): Model to save.
        path (str): Directory to write. Created if needed.

    Keyword Args:
        card (ModelCard, optional): Model card. Defaults to ``model.card``
            when the model has one.
        tile_spec (TileSpec, optional): How tiles for this model are
            extracted.
        config (dict, optional): Other JSON-compatible configuration, such
            as class names or training settings.
        init_args (dict, optional): Constructor arguments; overrides the
            recorded ones.
        overwrite (bool): Replace a model already saved at ``path``.
            Defaults to False.

    Returns:
        str: ``path``.

    Example:
        >>> model = hx.models.ABMIL(1024, 2)
        >>> hx.save(model, 'my_model', config={'classes': ['a', 'b']})
        >>> model = hx.load('my_model')
    """
    import torch
    import histox
    from histox.nn._init_args import init_args_of

    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Expected a torch.nn.Module, got {type(model).__name__}.")
    if exists(join(path, INFO_FILE)) and not overwrite:
        raise FileExistsError(f"A model is already saved at {path}; pass overwrite=True.")

    spec = getattr(model, '_histox_spec', None)
    builder: Dict[str, Any] = spec() if callable(spec) else {'builder': 'init'}
    if init_args is None and builder['builder'] == 'init':
        init_args = init_args_of(model)
    encoded_args = None if init_args is None else _encode(dict(init_args), 'init_args')
    if card is None:
        try:
            card = getattr(model, 'card', None)
        except Exception:
            card = None
    info: Dict[str, Any] = {
        'format': FORMAT,
        'format_version': FORMAT_VERSION,
        'class': _class_path(model),
        'init_args': encoded_args,
        **builder,
        'card': card.to_dict() if card is not None else None,
        'tile_spec': tile_spec.to_dict() if tile_spec is not None else None,
        'config': _encode(dict(config or {}), 'config'),
        'histox_version': histox.__version__,
        'torch_version': torch.__version__,
    }
    os.makedirs(path, exist_ok=True)
    for name in (SAFETENSORS_FILE, TORCH_FILE):
        if exists(join(path, name)):
            os.remove(join(path, name))
    try:
        from safetensors.torch import save_model
    except ImportError:
        info['weights'] = TORCH_FILE
        torch.save(model.state_dict(), join(path, TORCH_FILE))
    else:
        info['weights'] = SAFETENSORS_FILE
        save_model(model, join(path, SAFETENSORS_FILE),
                   metadata={'format': FORMAT, 'format_version': str(FORMAT_VERSION)})
    with open(join(path, INFO_FILE), 'w') as f:
        json.dump(info, f, indent=2)
    return path


def load_info(path: str) -> ModelInfo:
    """Read the metadata of a saved model without building it.

    Args:
        path (str): Directory written by :func:`histox.save`. Directories of
            MIL models trained by :func:`histox.mil.train_mil`
            (``mil_params.json``) and tile models trained by
            :meth:`histox.Project.train` (``params.json``) are read too.

    Returns:
        ModelInfo: The model's metadata.
    """
    import histox as hx
    if isdir(path) and exists(join(path, INFO_FILE)):
        with open(join(path, INFO_FILE)) as f:
            d = json.load(f)
        if d.get('format') != FORMAT:
            raise ValueError(f"{join(path, INFO_FILE)} is not a HistoX model file.")
        if d.get('format_version', 1) > FORMAT_VERSION:
            raise ValueError(
                f"The model at {path} was saved in format version "
                f"{d['format_version']} by HistoX {d.get('histox_version')}; "
                "this version of HistoX reads up to version "
                f"{FORMAT_VERSION}. Upgrade HistoX to load it.")
        card = None
        if d.get('card') is not None:
            from histox.model._card import ModelCard
            c = dict(d['card'])
            for key in ('norm_mean', 'norm_std'):
                if c.get(key) is not None:
                    c[key] = tuple(c[key])
            card = ModelCard(**c)
        tile_spec = None
        if d.get('tile_spec') is not None:
            from histox.slide.tile_spec import TileSpec
            tile_spec = TileSpec.from_dict(d['tile_spec'])
        return ModelInfo(
            format=FORMAT, class_path=d.get('class'),
            init_args=_decode(d['init_args']) if d.get('init_args') is not None else None,
            card=card, tile_spec=tile_spec, config=_decode(d.get('config') or {}),
            histox_version=d.get('histox_version'), torch_version=d.get('torch_version'),
            path=path, builder=d.get('builder', 'init'), extractor=d.get('extractor'),
            weights_file=d.get('weights'))
    if isdir(path) and exists(join(path, 'mil_params.json')):
        params = hx.util.load_json(join(path, 'mil_params.json'))
        return ModelInfo(format='legacy-mil', config=params, path=path,
                         histox_version=params.get('histox_version'))
    tile_weights = _legacy_tile_weights(path)
    if tile_weights is not None:
        return ModelInfo(format='legacy-tile', config=hx.util.get_model_config(tile_weights),
                         path=tile_weights)
    raise FileNotFoundError(
        f"No saved model found at {path}: expected {INFO_FILE}, "
        "mil_params.json, or params.json.")


def _legacy_tile_weights(path: str) -> Optional[str]:
    """Weights file of a tile model saved by the legacy trainer, if any."""
    if isfile(path) and exists(join(os.path.dirname(path) or '.', 'params.json')):
        return path
    if isdir(path) and exists(join(path, 'params.json')):
        files = [f for f in os.listdir(path) if f.endswith(('.zip', '.pth', '.pt'))]
        if len(files) == 1:
            return join(path, files[0])
        if files:
            raise ValueError(
                f"{path} holds several weight files ({', '.join(sorted(files))}); "
                "pass the path of the one to load.")
    return None


def _load_weights(model: "torch.nn.Module", file: str, map_location: Any, strict: bool) -> None:
    import torch
    if file.endswith('.safetensors'):
        from safetensors.torch import load_model
        device = str(map_location) if map_location is not None else 'cpu'
        missing, unexpected = load_model(model, file, strict=strict, device=device)
    else:
        state = torch.load(file, map_location=map_location, weights_only=True)
        model.load_state_dict(state, strict=strict)


def load(
    path: str,
    *,
    model: Optional["torch.nn.Module"] = None,
    map_location: Union[str, "torch.device", None] = 'cpu',
    strict: bool = True,
) -> "torch.nn.Module":
    """Load a model saved with :func:`histox.save`.

    The model is rebuilt from its saved class and constructor arguments,
    its weights are loaded, and it is put in evaluation mode. Its metadata
    is available as ``model.histox_info`` (a :class:`histox.ModelInfo`).

    Models saved by older HistoX trainers load too: a MIL model directory
    (with ``mil_params.json``) through :func:`histox.mil.utils.load_model_weights`,
    and a tile model (with ``params.json``) through :func:`histox.model.load`.

    Args:
        path (str): Directory written by :func:`histox.save`, or a legacy
            model directory or weights file.

    Keyword Args:
        model (torch.nn.Module, optional): Load the weights into this model
            instead of building one. Needed when the model's class or
            arguments could not be saved.
        map_location (str or torch.device): Device for the weights.
            Defaults to ``'cpu'``.
        strict (bool): Require the weights to match the model's parameters
            exactly. Defaults to True.

    Returns:
        torch.nn.Module: The model, in evaluation mode.
    """
    info = load_info(path)
    if info.format == 'legacy-mil':
        from histox.mil.utils import load_model_weights
        if model is not None:
            raise ValueError("model= is not supported for legacy MIL directories.")
        loaded, _ = load_model_weights(path)
        loaded = loaded.to(map_location) if map_location is not None else loaded
    elif info.format == 'legacy-tile':
        if model is not None:
            _load_weights(model, info.path, map_location, strict)
            loaded = model
        else:
            from histox.model.torch import load as legacy_load
            loaded = legacy_load(info.path)
            loaded = loaded.to(map_location) if map_location is not None else loaded
    else:
        if model is None:
            model = _build(info)
        _load_weights(model, join(path, info.weights_file or SAFETENSORS_FILE),
                      map_location, strict)
        loaded = model
        if map_location is not None:
            loaded = loaded.to(map_location)
    loaded.eval()
    loaded.__dict__['histox_info'] = info
    return loaded


def _build(info: ModelInfo) -> "torch.nn.Module":
    if info.builder == 'extractor':
        from histox.nn import TileEncoder
        if not info.extractor:
            raise ValueError(f"{info.path}: missing extractor configuration.")
        cls = _import_class(info.extractor['class'])
        return TileEncoder.from_extractor(cls(**info.extractor.get('kwargs', {})))
    if info.class_path is None:
        raise ValueError(f"{info.path}: missing model class.")
    if info.init_args is None:
        raise ValueError(
            f"The constructor arguments of {info.class_path} were not saved, so "
            "the model cannot be rebuilt. Build it yourself and load the weights "
            "with histox.load(path, model=model).")
    cls = _import_class(info.class_path)
    return cls(**info.init_args)
