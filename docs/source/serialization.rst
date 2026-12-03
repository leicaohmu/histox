.. currentmodule:: histox

.. _serialization:

Saving and loading models
=========================

:func:`histox.save` writes a PyTorch model to a directory together with what
is needed to use it again: its class and constructor arguments, its
:class:`~histox.model.ModelCard`, the :class:`~histox.TileSpec` its tiles were
extracted with, and any other configuration. :func:`histox.load` rebuilds the
model from that directory.

.. code-block:: python

    import histox as hx

    model = hx.models.ABMIL(in_features=1024, num_classes=2)
    ...  # train it
    hx.save(model, 'models/abmil', tile_spec=hx.TileSpec(256, '20x'),
            config={'classes': ['LUAD', 'LUSC']})

    model = hx.load('models/abmil')          # in evaluation mode, on the CPU
    model.histox_info.config['classes']      # ['LUAD', 'LUSC']
    model.histox_info.tile_spec              # TileSpec(tile_px=256, tile_um='20x', ...)

.. note::

   These functions are **beta**. They implement RFC 0002, proposal P7.

Format
------

A saved model is a directory with two files:

``model.safetensors``
    The weights, in the `safetensors <https://huggingface.co/docs/safetensors>`_
    format. Loading a safetensors file does not run code. If the
    ``safetensors`` package is not installed, the weights are written to
    ``model.pt`` instead and read with ``torch.load(..., weights_only=True)``.

``histox_model.json``
    The import path of the model class, its constructor arguments, the model
    card, the tile specification, the ``config`` dictionary, and the HistoX
    and PyTorch versions that saved the model.

Which models can be rebuilt
---------------------------

:func:`histox.load` rebuilds a model by importing its class and calling it
with the saved constructor arguments, so the class must be importable (defined
at module level) where the model is loaded.

- Subclasses of :class:`histox.nn.Aggregator` and :class:`histox.nn.TileEncoder`
  record the arguments they are constructed with. Nothing else is needed,
  provided the arguments are JSON-compatible (numbers, strings, lists, tuples,
  dictionaries, ``None``).
- Tile encoders made from built-in extractors (``extractor.encoder``) are
  rebuilt from the extractor's configuration; the saved weights then replace
  the extractor's, so fine-tuned encoders load correctly.
- Models converted with :meth:`histox.models.ABMIL.from_legacy` or
  :meth:`histox.models.TransMIL.from_legacy` can be saved and rebuilt like
  models created directly.
- For any other :class:`torch.nn.Module`, pass the constructor arguments with
  ``init_args=``, or build the model yourself and load only the weights:

  .. code-block:: python

      hx.save(model, 'models/mine', init_args={'n_features': 1024})
      # or
      model = hx.load('models/mine', model=MyModel(1024))

Models saved by the HistoX trainers
-----------------------------------

:func:`histox.load` also reads models written by the existing trainers:

- a MIL model directory from :func:`histox.mil.train_mil`
  (containing ``mil_params.json``), loaded with
  :func:`histox.mil.utils.load_model_weights`;
- a tile model from :meth:`histox.Project.train` with the PyTorch backend
  (a weights file next to ``params.json``), loaded with
  :func:`histox.model.torch.load`.

These models keep their original classes. To convert a trained
``Attention_MIL`` to :class:`~histox.models.ABMIL`, use
:meth:`~histox.models.ABMIL.from_legacy` and save the result with
:func:`histox.save`.

Reference
---------

.. autofunction:: save

.. autofunction:: load

.. autofunction:: load_info

.. autoclass:: ModelInfo
