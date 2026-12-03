.. currentmodule:: histox.data

.. _data_datasets:

PyTorch datasets
================

:mod:`histox.data` provides PyTorch datasets for pathology data. They are
ordinary :class:`torch.utils.data.Dataset` subclasses: use them with a standard
:class:`~torch.utils.data.DataLoader` and your own training loop, or subclass
them to change how items are built.

.. note::

   These classes are **beta** (see the :doc:`release_notes`). They implement
   RFC 0002, proposal P2.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Dataset
     - One item is
   * - :class:`BagDataset`
     - the feature bag of a slide or patient (``features``)
   * - :class:`TileDataset`
     - one tile image (``image`` ``(C, H, W)``)
   * - :class:`TileBagDataset`
     - ``K`` tile images of a slide or patient (``image`` ``(K, C, H, W)``),
       for end-to-end training
   * - :class:`SlideDataset`
     - a :class:`histox.WSI`, for slide-level processing

Item format
-----------

Every dataset returns one ``dict`` per item, with standard keys:

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Key
     - Type
     - Meaning
   * - ``features``
     - float32 tensor ``(N, F)``
     - One feature vector per tile.
   * - ``image``
     - uint8 tensor ``(C, H, W)``, or ``(K, C, H, W)`` for a bag
     - Tile images, before any preprocessing.
   * - ``coords``
     - int64 tensor ``(N, 2)``
     - Tile centers, ``(x, y)`` in level-0 pixels (see :doc:`coordinates`).
       ``None`` if the bag has no tile index.
   * - ``slide``
     - ``str``
     - Slide name. A list of slide names for patient-level items.
   * - ``patient``
     - ``str``
     - Patient identifier.
   * - ``target``
     - tensor
     - Class index (``int64``) for categorical targets, value (``float32``)
       for numeric ones. Absent when no target is requested.

A ``transform`` callable receives this ``dict`` and returns it, so it can
change values or add keys.

Feature bags
------------

.. code-block:: python

    import torch
    from torch.utils.data import DataLoader
    import histox as hx

    cohort = hx.Cohort.from_csv("annotations.csv")
    fold = hx.splits.patient_holdout(cohort, 0.2, stratify="subtype")

    train = hx.data.BagDataset(
        cohort.subset(slides=fold.train_slides),
        "bags/",
        target="subtype",
        max_tiles=4096,          # random subset per access, for large slides
    )
    loader = DataLoader(train, batch_size=8, shuffle=True,
                        collate_fn=hx.data.collate_bags, num_workers=4)

    for batch in loader:
        batch["features"]        # (B, N_max, F), zero-padded
        batch["mask"]            # (B, N_max), True for real tiles
        batch["lens"]            # (B,), number of real tiles
        batch["target"]          # (B,), class indices; see train.classes

Pass ``level="patient"`` for one item per patient, with the bags of the
patient's slides joined. Cohort slides without a bag are skipped with a
warning, or raise an error with ``missing="error"``.

Tile images
-----------

Tile datasets read from a :class:`TileStore`:

* :class:`TFRecordStore` reads tiles extracted to TFRecords, by index. Use it
  for training: random reads reached about 4,700 tiles/s with 8 workers in
  our benchmark.
* :class:`SlideStore` reads tiles directly from slides. No extraction is
  needed, but random reads are slow (about 75 tiles/s with 8 workers).

A directory of TFRecords can be passed instead of a store.

.. code-block:: python

    tiles = hx.data.TileDataset(cohort, "tfrecords/224px_112um", target="subtype")
    loader = DataLoader(tiles, batch_size=256, shuffle=True, num_workers=8)

End-to-end training
-------------------

:class:`TileBagDataset` returns tile images grouped by slide, so a tile
encoder and an aggregator can be trained together, with gradients flowing
into the encoder. Each item holds ``bag_size`` tiles, drawn at random on every
access by default; :func:`collate_bags` pads them and adds a ``mask``:

.. code-block:: python

    import torch
    from torch import nn
    import histox as hx

    class EndToEnd(nn.Module):
        def __init__(self, encoder, num_classes):
            super().__init__()
            self.encoder = encoder                              # a hx.nn.TileEncoder
            self.aggregator = hx.models.ABMIL(encoder.num_features, num_classes)

        def forward(self, images, mask):
            b, k = images.shape[:2]
            feats = self.encoder.encode(images.flatten(0, 1)).view(b, k, -1)
            return self.aggregator(feats, mask)

    bags = hx.data.TileBagDataset(cohort, "tfrecords/224px_112um",
                                  target="subtype", bag_size=128)
    loader = DataLoader(bags, batch_size=2, shuffle=True, num_workers=8,
                        collate_fn=hx.data.collate_bags)
    for batch in loader:
        out = model(batch["image"].cuda(), batch["mask"].cuda())
        loss = nn.functional.cross_entropy(out.logits, batch["target"].cuda())
        ...

To save memory, train only the last stages of the encoder and use mixed
precision. A ResNet-18 with its last stage trained and an ABMIL head used
1.4 GB of GPU memory for batches of 2 × 128 tiles in our test. ``sampler``
can also be a function that chooses the tiles of each slide, for example the
top tiles by the attention of a previous model.

Slides
------

:class:`SlideDataset` returns one :class:`histox.WSI` per item, opened (and
optionally QC'd) when the item is read. Use it for slide-level work such as
feature extraction with :func:`histox.features.extract`.

API
---

.. autoclass:: BagDataset
   :members: slides, patients, num_features

.. autoclass:: TileDataset
   :members: slides

.. autoclass:: TileBagDataset
   :members: slides

.. autoclass:: SlideDataset
   :members: slides

.. autoclass:: TileStore
   :members: slides, coords, read, num_tiles

.. autoclass:: TFRecordStore
   :members: path

.. autoclass:: SlideStore
   :members: wsi

.. autofunction:: collate_bags
