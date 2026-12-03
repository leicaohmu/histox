.. currentmodule:: histox.features

.. _features_api:

histox.features
===============

:mod:`histox.features` extracts tile features into :class:`histox.Bag` objects,
one slide or TFRecord at a time. To process a whole dataset with caching and
multiple GPUs, use :meth:`histox.Dataset.generate_feature_bags`.

.. note::

   This module is **beta**. It implements RFC 0002, proposal P3.

.. autofunction:: extract

.. autofunction:: bag_from_grid
