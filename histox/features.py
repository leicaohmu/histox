"""Extract tile features into feature bags.

:func:`extract` runs a :class:`histox.nn.TileEncoder` over the tiles of one
slide or one TFRecord and returns a :class:`histox.Bag`, with each tile's
features and center coordinates. It is the building block behind
:meth:`histox.Dataset.generate_feature_bags`, for one source at a time.

See RFC 0002 (``rfcs/0002-framework-building-blocks.md``), proposal P3.
"""

from os.path import basename
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np

if TYPE_CHECKING:
    import histox as hx

__all__ = ['extract']


def _as_encoder(encoder: Any, tile_px: Optional[int]):
    import histox as hx
    from histox.nn import TileEncoder
    if isinstance(encoder, TileEncoder):
        return encoder
    if isinstance(encoder, str):
        if tile_px is None:
            raise ValueError("tile_px is needed to build an encoder from a name")
        encoder = hx.build_feature_extractor(encoder, tile_px=tile_px)
    if hasattr(encoder, 'encoder'):
        return encoder.encoder
    raise TypeError(
        "encoder must be a histox.nn.TileEncoder, a PyTorch feature extractor, "
        f"or the name of one; got {type(encoder).__name__}")


def _runner(encoder, mixed_precision: Optional[bool]):
    """A feature-extractor object that runs ``encoder`` on uint8 batches.

    Reuses the tested slide and TFRecord readers of
    :class:`~histox.model.extractors.TorchFeatureExtractor`.
    """
    from histox.model.extractors._factory_torch import TorchFeatureExtractor

    if mixed_precision is None:
        mixed_precision = getattr(encoder, 'mixed_precision', True)

    class _EncoderRunner(TorchFeatureExtractor):
        tag = type(encoder).__name__

        def __init__(self):
            super().__init__(mixed_precision=mixed_precision,
                             channels_last=getattr(encoder, 'channels_last', False))
            self.model = encoder.to(self.device).eval()
            self.transform = encoder.transform if encoder.transform is not None else (lambda x: x)
            self.num_features = int(encoder.num_features)
            self.preprocess_kwargs = {'standardize': False}

        def dump_config(self):
            return encoder.config()

    return _EncoderRunner()


def _normalizer_config(normalizer: Any) -> Optional[dict]:
    if normalizer is None:
        return None
    if isinstance(normalizer, str):
        return {'method': normalizer}
    try:
        return {'method': normalizer.method, 'fit': normalizer.get_fit(as_list=True)}
    except Exception:
        return {'method': getattr(normalizer, 'method', type(normalizer).__name__)}


def bag_from_grid(grid: np.ndarray, tile_coord: np.ndarray):
    """Rows of a feature grid for the given tiles, and which tiles had features.

    Args:
        grid: Masked array ``(grid_y, grid_x, F)``, as returned when a feature
            extractor is called on a :class:`histox.WSI`.
        tile_coord: ``(N, 4)`` array of ``(x, y, grid_x, grid_y)``, e.g.
            ``wsi.get_tile_coord('center')``.

    Returns:
        tuple: ``(features (M, F) float32, kept (N,) bool)``.
    """
    tile_coord = np.asarray(tile_coord)
    rows = grid[tile_coord[:, 3].astype(int), tile_coord[:, 2].astype(int)]
    kept = ~np.ma.getmaskarray(rows).any(axis=-1)
    return np.asarray(rows[kept], dtype=np.float32), kept


def extract(
    encoder: Any,
    source: Union["hx.WSI", str],
    *,
    batch_size: int = 64,
    normalizer: Any = None,
    mixed_precision: Optional[bool] = None,
    num_workers: int = 2,
    show_progress: bool = False,
    **slide_kwargs: Any,
) -> "hx.Bag":
    """Extract features from every tile of a slide or a TFRecord.

    Args:
        encoder: A :class:`histox.nn.TileEncoder`, a PyTorch feature extractor
            (e.g. from :func:`histox.build_feature_extractor`), or the name of
            a registered extractor.
        source: A :class:`histox.WSI`, whose tiles are read directly from the
            slide (after QC and ROI filtering), or the path to a
            ``.tfrecords`` file of extracted tiles.
        batch_size (int): Tiles per batch. Defaults to 64.
        normalizer: Stain normalizer for slide sources (a method name or a
            :class:`histox.norm.StainNormalizer`). Defaults to None.
        mixed_precision (bool, optional): Run the encoder under autocast.
            Defaults to the encoder's ``mixed_precision`` attribute, or True.
        num_workers (int): Data-loading workers for TFRecord sources.
        show_progress (bool): Show a progress bar. Defaults to False.
        **slide_kwargs: Passed to the slide reader for WSI sources (for
            example ``grayspace_fraction`` or ``img_format``).

    Returns:
        histox.Bag: float32 features, tile centers in level-0 pixels, the slide
        name, and a ``config`` with the encoder, normalizer, and tile size.

    Example:
        .. code-block:: python

            import histox as hx

            encoder = hx.build_feature_extractor('resnet50_imagenet', tile_px=224).encoder
            wsi = hx.WSI('slide.svs', tile_px=224, tile_um=112)
            wsi.qc('otsu')
            bag = hx.features.extract(encoder, wsi)
            bag.save('bags/')
    """
    import torch
    import histox as hx
    from histox.bag import Bag

    is_slide = isinstance(source, hx.WSI)
    if not is_slide and not (isinstance(source, str) and source.endswith('.tfrecords')):
        raise TypeError("source must be a histox.WSI or a path to a .tfrecords file")
    tile_px = source.tile_px if is_slide else None
    encoder = _as_encoder(encoder, tile_px)
    runner = _runner(encoder, mixed_precision)

    config = {
        'extractor': encoder.config(),
        'normalizer': _normalizer_config(normalizer),
        'num_features': int(encoder.num_features),
    }
    if is_slide:
        grid = runner(source, batch_size=batch_size, dtype=np.float32,
                      normalizer=normalizer, show_progress=show_progress, **slide_kwargs)
        tile_coord = source.get_tile_coord('center')
        if grid is None or not len(tile_coord):
            features = np.zeros((0, encoder.num_features), np.float32)
            coords = np.zeros((0, 2), np.int64)
        else:
            features, kept = bag_from_grid(grid, tile_coord)
            coords = tile_coord[kept, :2].astype(np.int64)
        config.update(tile_px=source.tile_px, tile_um=source.tile_um)
        slide = source.name
    else:
        if normalizer is not None:
            raise ValueError("normalizer is only supported for slide sources")
        parts = list(runner.tfrecord_inference(source, batch_size, num_workers=num_workers,
                                               show_progress=show_progress))
        if parts:
            features = torch.cat([f for f, _ in parts]).float().cpu().numpy()
            coords = torch.cat([c for _, c in parts]).cpu().numpy().astype(np.int64)
        else:
            features = np.zeros((0, encoder.num_features), np.float32)
            coords = np.zeros((0, 2), np.int64)
        slide = basename(source)[:-len('.tfrecords')]
    return Bag(torch.from_numpy(np.ascontiguousarray(features)), coords, slide=slide,
               config=config)
