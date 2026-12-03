__author__ = 'Lei Cao'
__license__ = 'Apache-2.0'
from ._release import __version__
__gitcommit__ = ""
__github__ = 'https://github.com/leicaohmu/histox'

# Configure deep learning and slide backends
from ._deprecation import HistoXDeprecationWarning
from ._backend import backend, slide_backend

# Import logging functions required for other submodules
from histox.util import getLoggingLevel, log, setLoggingLevel, about

...
from histox import data, io, model, norm, registry, stats, gan, workflows
from histox.dataset import Dataset
from histox.heatmap import Heatmap
from histox.model import DatasetFeatures, ModelParams
from histox.model import (
    list_extractors, list_torch_extractors, list_tensorflow_extractors,
    is_extractor, is_torch_extractor, is_tensorflow_extractor,
    build_feature_extractor, build_torch_feature_extractor,
    build_tensorflow_feature_extractor, rebuild_extractor
)
from histox.bag import Bag
from histox.cohort import Cohort
from histox import splits
from histox.spatial import SpatialMap
from histox.mosaic import Mosaic
from histox.project import Project
from histox.project import create as create_project
from histox.project import load as load_project
from histox.slide import TileSpec, WSI
from histox.stats import SlideMap
from histox.tfrecord import TFRecord, tfrecord_loader, multi_tfrecord_loader
from histox.plugin import load_plugins
from histox.workflows import (
    Artifact,
    DataSpec,
    DuplicateRegistrationError,
    Experiment,
    IncompatibleWorkflowError,
    InvalidDataSpecError,
    Method,
    PS3PretrainedBundle,
    RegistryError,
    RunResult,
    SurvivalTask,
    ClassificationTask,
    RegressionTask,
    Task,
    UnknownMethodError,
    UnknownTaskError,
    UnsupportedStageError,
    WorkflowError,
    build_method,
    build_task,
    list_methods,
    list_tasks,
    register_method,
    register_task,
)

# Optional extension packages still use their upstream distribution and
# import names. Keep these identifiers until HistoX-owned replacements are
# published; they are compatibility boundaries, not public HistoX namespaces.
_NONCOMMERCIAL_MODULES = {'biscuit', 'stylegan2', 'stylegan3', 'extractors'}
_GPL_MODULES = {'clam'}

# Subpackages that ``import histox`` does not load eagerly, because they are
# slow to import or need optional dependencies. They are imported on first
# attribute access, so ``hx.mil.train_mil(...)`` works after ``import histox
# as hx`` regardless of what else has been imported.
_LAZY_SUBMODULES = {
    'transforms', 'mil', 'cellseg', 'segment', 'simclr', 'grad',
    'experimental', 'studio', 'nn', 'models', 'features',
}


# Functions imported on first use, so ``import histox`` does not import torch.
_LAZY_ATTRS = {
    'save': 'histox._serialization',
    'load': 'histox._serialization',
    'load_info': 'histox._serialization',
    'ModelInfo': 'histox._serialization',
}


def __getattr__(name):
    if name in _LAZY_ATTRS:
        import importlib
        value = getattr(importlib.import_module(_LAZY_ATTRS[name]), name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        import importlib
        try:
            mod = importlib.import_module(f'histox.{name}')
        except ImportError as e:
            # AttributeError keeps hasattr() working; the message keeps the
            # original reason, such as a missing optional dependency.
            raise AttributeError(
                f"histox.{name} could not be imported: {e}") from e
        globals()[name] = mod
        return mod
    if name in _NONCOMMERCIAL_MODULES:
        try:
            import importlib
            mod = importlib.import_module(f'slideflow_noncommercial.{name}')
            globals()[name] = mod
            return mod
        except ImportError:
            raise AttributeError(
                f"histox.{name} requires the 'slideflow-noncommercial' package.\n"
                f"Install it with:  pip install slideflow-noncommercial"
            )
    if name in _GPL_MODULES:
        try:
            import importlib
            mod = importlib.import_module(f'slideflow_gpl.{name}')
            globals()[name] = mod
            return mod
        except ImportError:
            raise AttributeError(
                f"histox.{name} requires the 'slideflow-gpl' package.\n"
                f"Install it with:  pip install slideflow-gpl"
            )
    raise AttributeError(f"module 'histox' has no attribute {name!r}")
