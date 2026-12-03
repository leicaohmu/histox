"""The tile encoder interface (RFC 0002, P3)."""

from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence

import torch
from torch import nn

from ._init_args import RecordsInitArgs

if TYPE_CHECKING:
    from histox.model._card import ModelCard

__all__ = ['TileEncoder', 'tile_transform', 'IMAGENET_MEAN', 'IMAGENET_STD']

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def tile_transform(
    img_size: Optional[int] = None,
    *,
    mean: Optional[Sequence[float]] = IMAGENET_MEAN,
    std: Optional[Sequence[float]] = IMAGENET_STD,
    antialias: bool = True,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Standard preprocessing from uint8 tiles to model input.

    Converts a ``uint8`` ``(B, C, H, W)`` tensor to float in ``[0, 1]``,
    optionally resizes it to ``img_size``, and normalizes it with ``mean``
    and ``std`` (ImageNet statistics by default; pass None to skip).
    """
    from torchvision import transforms
    steps = [transforms.ConvertImageDtype(torch.float32)]
    if img_size is not None:
        steps.append(transforms.Resize((img_size, img_size), antialias=antialias))
    if mean is not None and std is not None:
        steps.append(transforms.Normalize(mean, std))
    return transforms.Compose(steps)


class TileEncoder(RecordsInitArgs, nn.Module):
    """Base class for models that turn tile images into feature vectors.

    Subclasses implement :meth:`forward` on preprocessed images and set:

    * ``num_features``: the feature dimension ``F``;
    * ``transform``: a callable from ``uint8`` ``(B, C, H, W)`` tiles to the
      model's input, for example :func:`tile_transform`.

    :meth:`encode` applies ``transform`` and then the model, so
    ``encoder.encode(tiles)`` gives features for raw tiles.
    :func:`histox.features.extract` uses it to build a :class:`histox.Bag` from
    a slide or a TFRecord.

    Existing HistoX feature extractors are available as tile encoders through
    their ``encoder`` property, e.g.
    ``hx.build_feature_extractor('resnet50_imagenet', tile_px=224).encoder``.

    Example:
        .. code-block:: python

            import torchvision
            from torch import nn
            import histox as hx

            class ResNet18Encoder(hx.nn.TileEncoder):
                num_features = 512

                def __init__(self):
                    super().__init__()
                    net = torchvision.models.resnet18(weights='DEFAULT')
                    net.fc = nn.Identity()
                    self.net = net
                    self.transform = hx.nn.tile_transform(224)

                def forward(self, images):
                    return self.net(images)

            bag = hx.features.extract(ResNet18Encoder(), hx.WSI(path, 224, 112))
    """

    num_features: int = 0

    def __init__(self) -> None:
        super().__init__()
        self.transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Features ``(B, F)`` for preprocessed images ``(B, C, H, W)``."""
        raise NotImplementedError

    def encode(self, tiles: torch.Tensor) -> torch.Tensor:
        """Features ``(B, F)`` for ``uint8`` tiles ``(B, C, H, W)``."""
        x = tiles if self.transform is None else self.transform(tiles)
        return self(x)

    @property
    def card(self) -> "ModelCard":
        """A :class:`histox.model.ModelCard` describing this encoder.

        The default lists the class name and feature dimension. Override it
        to add the license, citation, and weights.
        """
        from histox.model._card import ModelCard
        return ModelCard(name=type(self).__name__, kind='tile_encoder', backend='torch',
                         num_features=int(self.num_features))

    def config(self) -> Dict[str, Any]:
        """Description written to ``bags_config.json`` as ``extractor``."""
        cls = type(self)
        return {'class': f'{cls.__module__}.{cls.__qualname__}',
                'num_features': int(self.num_features)}

    @classmethod
    def from_extractor(cls, extractor: Any) -> 'TileEncoder':
        """Wrap a HistoX PyTorch feature extractor as a :class:`TileEncoder`.

        The extractor's network, preprocessing, and output handling are reused
        unchanged, so features are identical to calling the extractor.
        """
        return _ExtractorEncoder(extractor)


def _flatten_outputs(out: Any) -> torch.Tensor:
    """One (B, F) float32 tensor from an extractor's output.

    Some extractors return a list of tensors (one per layer or head),
    possibly nested; they are concatenated along the last dimension, as the
    slide feature reader does.
    """
    if isinstance(out, torch.Tensor):
        return out.to(torch.float32)
    parts = []
    for o in out:
        if isinstance(o, (list, tuple)):
            parts.extend(o)
        else:
            parts.append(o)
    parts = [p.to(torch.float32) for p in parts]
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)


class _ExtractorEncoder(TileEncoder):
    """A TorchFeatureExtractor seen as a TileEncoder."""

    def __init__(self, extractor: Any) -> None:
        super().__init__()
        # The network, registered so .to(), .parameters(), and .eval() reach it.
        # Some extractors (e.g. TorchImagenetLayerExtractor) expose ``model`` as
        # a method that reads a layer's activations; ``module`` is then the
        # network underneath, and the method is still used for the forward pass.
        module = getattr(extractor, 'module', None)
        if not isinstance(module, nn.Module) or not callable(getattr(extractor, 'model', None)):
            raise TypeError(
                f"{type(extractor).__name__} has no PyTorch module; only PyTorch "
                "feature extractors can be used as tile encoders.")
        self.module = module
        self.transform = getattr(extractor, 'transform', None)
        self.num_features = int(extractor.num_features)
        self.mixed_precision = getattr(extractor, 'mixed_precision', True)
        self.channels_last = getattr(extractor, 'channels_last', False)
        # Kept outside the module tree: the extractor is not an nn.Module.
        self.__dict__['_extractor'] = extractor

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self._extractor.model(images)
        process = getattr(self._extractor, '_process_output', None)
        if process is not None:
            out = process(out)
        # Some extractors move inputs to their own device; return features on
        # the device of the input, as other modules do.
        return _flatten_outputs(out).to(images.device)

    @property
    def card(self) -> "ModelCard":
        return self._extractor.card

    def config(self) -> Dict[str, Any]:
        try:
            return self._extractor.dump_config()
        except NotImplementedError:
            return super().config()

    @property
    def trainable(self) -> bool:
        """Whether gradients flow through the encoder.

        False for extractors that run their network without gradients and
        read layer activations, such as the ImageNet layer extractors
        (``resnet50_imagenet``).
        """
        return isinstance(getattr(self._extractor, 'model', None), nn.Module)

    def _histox_spec(self) -> Dict[str, Any]:
        # histox.save() rebuilds the extractor from its configuration rather
        # than from constructor arguments.
        try:
            config = self._extractor.dump_config()
        except NotImplementedError:
            return {'builder': 'init'}
        if not isinstance(config, dict) or 'class' not in config:
            return {'builder': 'init'}
        return {'builder': 'extractor',
                'extractor': {'class': config['class'], 'kwargs': config.get('kwargs', {})}}

    def __repr__(self) -> str:
        return f"TileEncoder.from_extractor({type(self._extractor).__name__})"


def _encoder_from_extractor_config(extractor: Dict[str, Any]) -> TileEncoder:
    """Rebuild a built-in extractor from its configuration, as a TileEncoder.

    ``extractor`` is ``{'class': import path, 'kwargs': {...}}``, as written by
    the extractor's ``dump_config()``. Used to rebuild fine-tuned encoders
    from ``params.json`` (see :class:`histox.ModelParams`).
    """
    import importlib
    module, _, name = extractor['class'].rpartition('.')
    cls = getattr(importlib.import_module(module), name)
    return TileEncoder.from_extractor(cls(**extractor.get('kwargs', {})))
