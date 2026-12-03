HistoX API reference
====================

The API reference is organized by the object or workflow you are building.
For a guided introduction, begin with the :doc:`quickstart` instead.

.. raw:: html

   <div class="histox-api-index">
     <section><p class="histox-page-kicker">Core objects</p><h2>Projects and datasets</h2><ul><li><a href="project.html"><code>histox.Project</code><span>Manage study configuration, slides, models, and outputs.</span></a></li><li><a href="dataset.html"><code>histox.Dataset</code><span>Build, filter, split, and validate pathology cohorts.</span></a></li><li><a href="cohort.html"><code>histox.Cohort</code><span>Patients, slides, labels, and patient-level splits.</span></a></li><li><a href="model_params.html"><code>histox.ModelParams</code><span>Describe model and training configuration.</span></a></li></ul></section>
     <section><p class="histox-page-kicker">Data</p><h2>Discovery and storage</h2><ul><li><a href="data_api.html"><code>histox.data</code><span>Discover, download, verify, and cache public datasets.</span></a></li><li><a href="tfrecords.html"><code>histox.io</code><span>Serialize tiles and records for model pipelines.</span></a></li><li><a href="data_datasets.html"><code>histox.data.BagDataset</code><span>PyTorch datasets of feature bags, tiles, tile bags, and slides.</span></a></li><li><a href="dataset_features.html"><code>DatasetFeatures</code><span>Store and retrieve extracted feature representations.</span></a></li><li><a href="bag.html"><code>histox.Bag</code><span>Feature bags: tile features with coordinates and provenance.</span></a></li></ul></section>
     <section><p class="histox-page-kicker">Whole-slide imaging</p><h2>Slides and spatial outputs</h2><ul><li><a href="slide.html"><code>histox.WSI</code><span>Open, tile, and query whole-slide images.</span></a></li><li><a href="tile_spec.html"><code>histox.TileSpec</code><span>Describe how slides are cut into tiles.</span></a></li><li><a href="slide_qc.html"><code>histox.slide.qc</code><span>Apply built-in and custom quality-control methods.</span></a></li><li><a href="spatial.html"><code>histox.SpatialMap</code><span>One type for masks, heatmaps, segmentations, and attention maps.</span></a></li><li><a href="heatmap.html"><code>histox.Heatmap</code><span>Generate and export spatial model evidence.</span></a></li><li><a href="mosaic.html"><code>histox.Mosaic</code><span>Explore learned visual feature landscapes.</span></a></li></ul></section>
     <section><p class="histox-page-kicker">Learning</p><h2>PyTorch models</h2><ul><li><a href="model_torch.html"><code>histox.model.torch</code><span>Train and evaluate PyTorch pathology models.</span></a></li><li><a href="workflows_api.html"><code>histox.workflows</code><span>Compose tasks, methods, and experiments.</span></a></li><li><a href="registry.html"><code>histox.registry</code><span>Look up and register extractors, MIL models, tasks, and methods.</span></a></li><li><a href="model_card.html"><code>histox.model.ModelCard</code><span>Licenses, weights, and input contracts of models.</span></a></li><li><a href="serialization.html"><code>histox.save / histox.load</code><span>Save models with their metadata and load them back.</span></a></li><li><a href="nn.html"><code>histox.nn</code><span>Base classes for models, starting with slide aggregators.</span></a></li><li><a href="features_api.html"><code>histox.features</code><span>Extract tile features from one slide or TFRecord into a Bag.</span></a></li><li><a href="models.html"><code>histox.models</code><span>Reference models built on histox.nn: ABMIL and TransMIL.</span></a></li><li><a href="mil_module.html"><code>histox.mil</code><span>Multiple-instance learning models and utilities.</span></a></li><li><a href="simclr.html"><code>histox.simclr</code><span>Self-supervised representation learning.</span></a></li><li><a href="grad.html"><code>histox.grad</code><span>Gradient-based interpretation methods.</span></a></li></ul></section>
     <section><p class="histox-page-kicker">Pathology tools</p><h2>Normalization and segmentation</h2><ul><li><a href="norm.html"><code>histox.norm</code><span>Stain normalization and color transformation.</span></a></li><li><a href="transforms.html"><code>histox.transforms</code><span>QC, stain normalization, and augmentation as composable transforms.</span></a></li><li><a href="histox_cellseg.html"><code>histox.cellseg</code><span>Cell segmentation workflows and model interfaces.</span></a></li><li><a href="biscuit.html"><code>histox.biscuit</code><span>Weakly supervised pathology utilities.</span></a></li></ul></section>
     <section><p class="histox-page-kicker">Utilities</p><h2>Analysis and extensions</h2><ul><li><a href="stats.html"><code>histox.stats</code><span>Statistical evaluation utilities.</span></a></li><li><a href="util.html"><code>histox.util</code><span>Shared helpers for project workflows.</span></a></li><li><a href="studio_module.html"><code>histox.studio</code><span>Interactive slide and model inspection.</span></a></li></ul></section>
     <section><p class="histox-page-kicker">Compatibility</p><h2>Legacy TensorFlow (deprecated)</h2><ul><li><a href="io_tensorflow.html"><code>histox.io.tensorflow</code><span>TFRecord readers for the TensorFlow backend. Deprecated since 0.3.</span></a></li><li><a href="model_tensorflow.html"><code>histox.model.tensorflow</code><span>TensorFlow model training interfaces. Deprecated since 0.3.</span></a></li></ul></section>
   </div>

.. toctree::
   :maxdepth: 1
   :hidden:

   histox
   project
   dataset
   cohort
   data_api
   data_datasets
   dataset_features
   bag
   spatial
   heatmap
   model_params
   mosaic
   slidemap
   biscuit
   histox_cellseg
   io
   io_torch
   gan
   grad
   workflows_api
   registry
   mil_module
   model
   model_card
   serialization
   nn
   features_api
   models
   model_torch
   norm
   transforms
   simclr
   slide
   tile_spec
   slide_qc
   stats
   util
   studio_module
   io_tensorflow
   model_tensorflow
