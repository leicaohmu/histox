"""Tile stores and PyTorch datasets of tile images (RFC 0002, P2).

A :class:`TileStore` gives random access to the tiles of many slides.
Datasets built on a store return ``dict`` items in the HistoX item format
(see :mod:`histox.data._bags`), with ``image`` as a ``uint8`` tensor:

* :class:`TileDataset`: one tile per item, ``image`` ``(C, H, W)``.
* :class:`TileBagDataset`: one slide (or patient) per item, ``image``
  ``(K, C, H, W)``, for end-to-end training of an encoder and an aggregator.
* :class:`SlideDataset`: one :class:`histox.WSI` per item.
"""

import os
from os.path import basename, isdir, join
from typing import (TYPE_CHECKING, Any, Callable, Dict, List, Optional,
                    Sequence, Union)

import numpy as np
import torch
from torch.utils.data import Dataset

from ._bags import _encode_targets

if TYPE_CHECKING:
    import histox as hx

__all__ = ['TileStore', 'TFRecordStore', 'SlideStore', 'TileDataset', 'TileBagDataset',
           'SlideDataset']


# -----------------------------------------------------------------------------
# Tile stores

class TileStore:
    """Random access to the tiles of many slides.

    Subclasses implement :meth:`slides`, :meth:`coords`, and :meth:`read`.
    Tiles of a slide are numbered ``0 .. num_tiles(slide) - 1``.
    """

    def slides(self) -> List[str]:
        """Names of the slides in the store."""
        raise NotImplementedError

    def coords(self, slide: str) -> np.ndarray:
        """``(N, 2)`` tile centers of a slide, ``(x, y)`` in level-0 pixels."""
        raise NotImplementedError

    def read(self, slide: str, index: int) -> np.ndarray:
        """Tile ``index`` of ``slide`` as a ``uint8`` ``(H, W, C)`` array."""
        raise NotImplementedError

    def num_tiles(self, slide: str) -> int:
        """Number of tiles of a slide."""
        return len(self.coords(slide))

    def __contains__(self, slide: str) -> bool:
        return slide in set(self.slides())


class TFRecordStore(TileStore):
    """Tiles stored in TFRecords, one file per slide, read by index.

    Uses the ``.index.npz`` file next to each TFRecord (created if missing) for
    random access and for tile coordinates. This is the fast way to read
    random tiles for training: about 9,500 tiles/s with 8 DataLoader workers
    in our benchmark, against about 75 tiles/s when reading random tiles from
    slides.

    Args:
        tfrecords (str or list(str)): A directory of ``.tfrecords`` files, or
            a list of files. The slide name is the file name without
            ``.tfrecords``.
    """

    def __init__(self, tfrecords: Union[str, Sequence[str]]) -> None:
        if isinstance(tfrecords, (str, os.PathLike)) and isdir(str(tfrecords)):
            paths = sorted(join(str(tfrecords), f) for f in os.listdir(str(tfrecords))
                           if f.endswith('.tfrecords'))
        elif isinstance(tfrecords, (str, os.PathLike)):
            paths = [str(tfrecords)]
        else:
            paths = [str(p) for p in tfrecords]
        self._paths = {basename(p)[:-len('.tfrecords')]: p for p in paths}
        self._readers: Dict[str, Any] = {}
        self._coords: Dict[str, np.ndarray] = {}

    def __getstate__(self):
        # Readers are opened again in each DataLoader worker.
        state = self.__dict__.copy()
        state['_readers'] = {}
        return state

    def _reader(self, slide: str):
        if slide not in self._readers:
            import histox as hx
            self._readers[slide] = hx.TFRecord(self._paths[slide], decode_images=True)
        return self._readers[slide]

    def slides(self) -> List[str]:
        return list(self._paths)

    def path(self, slide: str) -> str:
        """Path of a slide's TFRecord."""
        return self._paths[slide]

    def coords(self, slide: str) -> np.ndarray:
        if slide not in self._coords:
            locations = self._reader(slide).locations
            if locations is None:
                raise ValueError(f"TFRecord for {slide} has no tile locations in its index")
            self._coords[slide] = np.asarray(locations)[:, :2].astype(np.int64)
        return self._coords[slide]

    def read(self, slide: str, index: int) -> np.ndarray:
        return np.asarray(self._reader(slide)[int(index)]['image_raw'])

    def __repr__(self) -> str:
        return f"TFRecordStore({len(self._paths)} slides)"


class SlideStore(TileStore):
    """Tiles read directly from whole-slide images.

    No tile extraction is needed, but reading random tiles from slides is
    slow (about 75 tiles/s with 8 workers in our benchmark), so prefer a
    :class:`TFRecordStore` for training. Tiles are those of
    :meth:`histox.WSI.get_tile_coord` after QC.

    Args:
        slides (dict, list, or histox.Cohort): ``{name: path}``, a list of slide
            paths, or a cohort with slide sources
            (:meth:`histox.Cohort.slide_paths`).
        tile_px (int): Tile size in pixels.
        tile_um (int or str): Tile size in microns, or a magnification such
            as ``'20x'``.
        qc (str or callable, optional): QC method passed to
            :meth:`histox.WSI.qc`, such as ``'otsu'``. Defaults to None.
        **wsi_kwargs: Passed to :class:`histox.WSI`.
    """

    def __init__(self, slides: Any, tile_px: int, tile_um: Union[int, str], *,
                 qc: Any = None, **wsi_kwargs: Any) -> None:
        import histox as hx
        if hasattr(slides, 'slide_paths'):
            paths = slides.slide_paths()
        elif isinstance(slides, dict):
            paths = dict(slides)
        else:
            paths = {hx.util.path_to_name(p): p for p in slides}
        self._wsi: Dict[str, Any] = {}
        self._grid: Dict[str, np.ndarray] = {}
        self._coords: Dict[str, np.ndarray] = {}
        for name, path in paths.items():
            wsi = hx.WSI(path, tile_px, tile_um, verbose=False, **wsi_kwargs)
            if qc is not None:
                wsi.qc(qc)
            tiles = wsi.get_tile_coord('center')
            self._wsi[name] = wsi
            self._coords[name] = tiles[:, :2].astype(np.int64)
            self._grid[name] = tiles[:, 2:4].astype(np.int64)

    def slides(self) -> List[str]:
        return list(self._wsi)

    def wsi(self, slide: str) -> "hx.WSI":
        """The :class:`histox.WSI` of a slide."""
        return self._wsi[slide]

    def coords(self, slide: str) -> np.ndarray:
        return self._coords[slide]

    def read(self, slide: str, index: int) -> np.ndarray:
        gx, gy = self._grid[slide][int(index)]
        image = self._wsi[slide][(int(gx), int(gy))]
        if image is None:
            raise RuntimeError(f"Tile {index} of {slide} could not be read")
        return np.asarray(image)

    def __repr__(self) -> str:
        return f"SlideStore({len(self._wsi)} slides)"


# -----------------------------------------------------------------------------
# Shared item selection

def _as_store(store: Any) -> TileStore:
    if isinstance(store, TileStore):
        return store
    return TFRecordStore(store)


def _chw(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1)))


def _select(cohort: Any, available: Sequence[str], *, target: Optional[str],
            target_type: str, classes: Optional[Sequence[Any]], level: str, missing: str):
    """Slides grouped into items, with patients and encoded targets."""
    from histox import log
    cohort = getattr(cohort, 'cohort', cohort)
    if level not in ('slide', 'patient'):
        raise ValueError(f"level must be 'slide' or 'patient', got {level!r}")
    if missing not in ('drop', 'error'):
        raise ValueError(f"missing must be 'drop' or 'error', got {missing!r}")
    slides = list(cohort.slides)
    if target is not None:
        labeled = cohort.labels(target)
        slides = [s for s in slides if s in labeled]
    available = set(available)
    absent = [s for s in slides if s not in available]
    if absent:
        msg = (f"{len(absent)} of {len(slides)} slides have no tiles: "
               f"{absent[:5]}{' ...' if len(absent) > 5 else ''}")
        if missing == 'error':
            raise FileNotFoundError(msg)
        log.warning(msg + "; they are skipped.")
    slides = [s for s in slides if s in available]
    if not slides:
        raise ValueError("No slides with tiles were found.")
    if level == 'slide':
        groups = [[s] for s in slides]
        patients = [cohort.patient_of(s) for s in slides]
    else:
        by_patient: Dict[str, List[str]] = {}
        for s in slides:
            by_patient.setdefault(cohort.patient_of(s), []).append(s)
        patients = list(by_patient)
        groups = [by_patient[p] for p in patients]
    targets, classes_out, ttype = None, None, None
    if target is not None:
        if level == 'slide':
            values = [cohort.labels(target)[g[0]] for g in groups]
        else:
            values = [cohort.patient_labels(target)[p] for p in patients]
        targets, classes_out, ttype = _encode_targets(values, target_type, classes)
    return cohort, groups, patients, targets, classes_out, ttype


# -----------------------------------------------------------------------------
# Datasets

class TileDataset(Dataset):
    """Tiles of a cohort, one tile per item.

    Items: ``image`` ``uint8`` ``(C, H, W)``, ``coords`` ``(2,)``, ``slide``,
    ``patient``, and ``target`` if requested. Use the default ``DataLoader``
    collate function.

    Args:
        cohort (histox.Cohort or histox.Dataset): Patients, slides, and labels.
        store (TileStore or str): Where tiles are read from. A directory or
            list of TFRecords becomes a :class:`TFRecordStore`.
        target (str, optional): Cohort field returned as ``target``; slides
            with an empty value are dropped.
        target_type (str): ``'categorical'``, ``'numeric'``, or ``'auto'``.
        classes (list, optional): Class order for categorical targets.
        max_tiles_per_slide (int, optional): Keep at most this many tiles
            per slide, chosen at random once (with ``seed``).
        seed (int): Seed for ``max_tiles_per_slide``. Defaults to 0.
        transform (callable, optional): Applied to each item ``dict``.
        missing (str): ``'drop'`` or ``'error'`` for cohort slides that have
            no tiles. Defaults to ``'drop'``.
    """

    def __init__(self, cohort: Any, store: Any, *, target: Optional[str] = None,
                 target_type: str = 'auto', classes: Optional[Sequence[Any]] = None,
                 max_tiles_per_slide: Optional[int] = None, seed: int = 0,
                 transform: Optional[Callable] = None, missing: str = 'drop') -> None:
        super().__init__()
        self.store = _as_store(store)
        (self.cohort, groups, patients, targets, self.classes,
         self.target_type) = _select(cohort, self.store.slides(), target=target,
                                     target_type=target_type, classes=classes,
                                     level='slide', missing=missing)
        self.target = target
        self.transform = transform
        rng = np.random.default_rng(seed)
        slide_idx, tile_idx = [], []
        for i, (slide,) in enumerate(groups):
            n = self.store.num_tiles(slide)
            idx = np.arange(n)
            if max_tiles_per_slide is not None and n > max_tiles_per_slide:
                idx = np.sort(rng.choice(n, max_tiles_per_slide, replace=False))
            slide_idx.append(np.full(len(idx), i))
            tile_idx.append(idx)
        self._slides = [g[0] for g in groups]
        self._patients = patients
        self._targets = targets
        self._slide_idx = np.concatenate(slide_idx).astype(np.int64)
        self._tile_idx = np.concatenate(tile_idx).astype(np.int64)

    def __len__(self) -> int:
        return len(self._tile_idx)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        s = int(self._slide_idx[index])
        t = int(self._tile_idx[index])
        slide = self._slides[s]
        item: Dict[str, Any] = {
            'image': _chw(self.store.read(slide, t)),
            'coords': torch.as_tensor(self.store.coords(slide)[t], dtype=torch.int64),
            'slide': slide,
            'patient': self._patients[s],
        }
        if self._targets is not None:
            item['target'] = self._targets[s]
        if self.transform is not None:
            item = self.transform(item)
        return item

    @property
    def slides(self) -> List[str]:
        """Slides included."""
        return list(self._slides)

    def __repr__(self) -> str:
        return f"TileDataset({len(self)} tiles from {len(self._slides)} slides, {self.store!r})"


class TileBagDataset(Dataset):
    """Bags of tile images, one slide (or patient) per item.

    For end-to-end training, where gradients flow through the tile encoder:
    each item holds ``K`` tile images, ``image`` ``uint8`` ``(K, C, H, W)``,
    with ``coords`` ``(K, 2)``, ``slide``, ``patient``, and ``target``. Batch
    items with :func:`histox.data.collate_bags`, which pads them and adds a
    ``mask``.

    Args:
        cohort (histox.Cohort or histox.Dataset): Patients, slides, and labels.
        store (TileStore or str): Where tiles are read from; prefer a
            :class:`TFRecordStore` for speed.
        target (str, optional): Cohort field returned as ``target``.
        target_type (str): ``'categorical'``, ``'numeric'``, or ``'auto'``.
        classes (list, optional): Class order for categorical targets.
        bag_size (int, optional): Tiles per item. Defaults to 256. None
            returns all tiles.
        sampler (str or callable): Which tiles form an item:
            ``'random'`` draws ``bag_size`` tiles again on every access (all
            tiles if a slide has fewer); ``'first'`` takes the first
            ``bag_size``; a callable ``f(slide, coords) -> indices`` chooses
            them, for example the top tiles by a previous model's attention.
            Defaults to ``'random'``.
        level (str): ``'slide'`` or ``'patient'``. Defaults to ``'slide'``.
        transform (callable, optional): Applied to each item ``dict``.
        missing (str): ``'drop'`` or ``'error'``. Defaults to ``'drop'``.
    """

    def __init__(self, cohort: Any, store: Any, *, target: Optional[str] = None,
                 target_type: str = 'auto', classes: Optional[Sequence[Any]] = None,
                 bag_size: Optional[int] = 256,
                 sampler: Union[str, Callable[[str, np.ndarray], Sequence[int]]] = 'random',
                 level: str = 'slide', transform: Optional[Callable] = None,
                 missing: str = 'drop') -> None:
        super().__init__()
        if isinstance(sampler, str) and sampler not in ('random', 'first'):
            raise ValueError("sampler must be 'random', 'first', or a callable")
        if bag_size is not None and bag_size < 1:
            raise ValueError("bag_size must be a positive integer or None")
        self.store = _as_store(store)
        (self.cohort, self._groups, self._patients, self._targets, self.classes,
         self.target_type) = _select(cohort, self.store.slides(), target=target,
                                     target_type=target_type, classes=classes,
                                     level=level, missing=missing)
        self.target = target
        self.bag_size = bag_size
        self.sampler = sampler
        self.level = level
        self.transform = transform

    def __len__(self) -> int:
        return len(self._groups)

    def _indices(self, slide: str, coords: np.ndarray) -> np.ndarray:
        n = len(coords)
        if callable(self.sampler):
            return np.asarray(self.sampler(slide, coords), dtype=np.int64)
        if self.bag_size is None or n <= self.bag_size:
            return np.arange(n)
        if self.sampler == 'first':
            return np.arange(self.bag_size)
        return torch.randperm(n)[:self.bag_size].numpy()

    def __getitem__(self, index: int) -> Dict[str, Any]:
        slides = self._groups[index]
        images, coords = [], []
        for slide in slides:
            c = self.store.coords(slide)
            idx = self._indices(slide, c)
            images += [_chw(self.store.read(slide, int(i))) for i in idx]
            coords.append(torch.as_tensor(c[idx], dtype=torch.int64))
        coords_t = torch.cat(coords) if coords else torch.zeros((0, 2), dtype=torch.int64)
        if self.level == 'patient' and self.bag_size is not None and len(images) > self.bag_size \
                and not callable(self.sampler):
            keep = (torch.randperm(len(images))[:self.bag_size] if self.sampler == 'random'
                    else torch.arange(self.bag_size))
            images = [images[int(k)] for k in keep]
            coords_t = coords_t[keep]
        item: Dict[str, Any] = {
            'image': torch.stack(images) if images else torch.zeros((0, 3, 0, 0), dtype=torch.uint8),
            'coords': coords_t,
            'slide': slides[0] if self.level == 'slide' else list(slides),
            'patient': self._patients[index],
        }
        if self._targets is not None:
            item['target'] = self._targets[index]
        if self.transform is not None:
            item = self.transform(item)
        return item

    @property
    def slides(self) -> List[str]:
        """Slides included, in item order."""
        return [s for g in self._groups for s in g]

    def __repr__(self) -> str:
        return (f"TileBagDataset({len(self)} {self.level}s, bag_size={self.bag_size}, "
                f"sampler={self.sampler if isinstance(self.sampler, str) else 'custom'}, "
                f"{self.store!r})")


class SlideDataset(Dataset):
    """Whole-slide images of a cohort, one :class:`histox.WSI` per item.

    For slide-level processing such as QC, feature extraction with
    :func:`histox.features.extract`, or heatmaps. Items: ``wsi``, ``slide``,
    ``patient``, and ``target`` if requested. Iterate directly, or use a
    ``DataLoader`` with ``batch_size=None`` to open slides in worker
    processes.

    Args:
        cohort (histox.Cohort or histox.Dataset): Patients, slides, labels,
            and slide sources (:meth:`histox.Cohort.slide_paths`).
        tile_px (int): Tile size in pixels.
        tile_um (int or str): Tile size in microns, or a magnification.
        qc (str or callable, optional): QC method for :meth:`histox.WSI.qc`.
        target (str, optional): Cohort field returned as ``target``.
        target_type (str): ``'categorical'``, ``'numeric'``, or ``'auto'``.
        classes (list, optional): Class order for categorical targets.
        transform (callable, optional): Applied to each item ``dict``.
        missing (str): ``'drop'`` or ``'error'`` for slides without a file.
        **wsi_kwargs: Passed to :class:`histox.WSI`.
    """

    def __init__(self, cohort: Any, tile_px: int, tile_um: Union[int, str], *,
                 qc: Any = None, target: Optional[str] = None, target_type: str = 'auto',
                 classes: Optional[Sequence[Any]] = None, transform: Optional[Callable] = None,
                 missing: str = 'drop', **wsi_kwargs: Any) -> None:
        super().__init__()
        cohort = getattr(cohort, 'cohort', cohort)
        self._paths = cohort.slide_paths()
        (self.cohort, groups, self._patients, self._targets, self.classes,
         self.target_type) = _select(cohort, list(self._paths), target=target,
                                     target_type=target_type, classes=classes,
                                     level='slide', missing=missing)
        self._slides = [g[0] for g in groups]
        self.tile_px = tile_px
        self.tile_um = tile_um
        self.qc = qc
        self.transform = transform
        self.wsi_kwargs = wsi_kwargs

    def __len__(self) -> int:
        return len(self._slides)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        import histox as hx
        slide = self._slides[index]
        wsi = hx.WSI(self._paths[slide], self.tile_px, self.tile_um, verbose=False,
                     **self.wsi_kwargs)
        if self.qc is not None:
            wsi.qc(self.qc)
        item: Dict[str, Any] = {'wsi': wsi, 'slide': slide, 'patient': self._patients[index]}
        if self._targets is not None:
            item['target'] = self._targets[index]
        if self.transform is not None:
            item = self.transform(item)
        return item

    @property
    def slides(self) -> List[str]:
        """Slides included."""
        return list(self._slides)

    def __repr__(self) -> str:
        return f"SlideDataset({len(self)} slides, tile_px={self.tile_px}, tile_um={self.tile_um})"
