"""Heatmaps and MIL evaluation accept model objects (RFC 0002, P6)."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from torch import nn

import histox as hx
from histox.heatmap import Heatmap, ModelHeatmap
from histox.mil import TrainerConfig, mil_config
from histox.mil.models import Attention_MIL
from histox.mil.utils import config_for_model, load_model_weights, model_dir_of
from histox.models import ABMIL
from histox.nn import TileEncoder, tile_transform


class Classifier(TileEncoder):
    num_features = 2

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 2, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.transform = tile_transform(16)

    def forward(self, images):
        return self.net(images)


def _record_init(captured):
    def fake_init(self, slide, model, **kwargs):
        captured.update(kwargs, slide=slide, model=model)
        self.interface = SimpleNamespace(transform='default')
    return fake_init


class HeatmapModuleTest(unittest.TestCase):

    def test_requires_tile_size(self):
        with self.assertRaisesRegex(ValueError, 'tile_spec'):
            Heatmap('slide.svs', Classifier(), generate=False)
        with self.assertRaises(TypeError):
            Heatmap('slide.svs', object(), generate=False)

    def test_module_arguments(self):
        captured = {}
        model = Classifier()
        with mock.patch.object(ModelHeatmap, '__init__', _record_init(captured)):
            hm = Heatmap('slide.svs', model, tile_spec=hx.TileSpec(224, '20x'),
                         generate=False, batch_size=8)
        self.assertEqual((captured['tile_px'], captured['tile_um'], captured['stride_div']),
                         (224, '20x', 2))
        self.assertEqual(captured['img_format'], 'png')
        self.assertTrue(captured['apply_softmax'])
        self.assertEqual(captured['batch_size'], 8)
        self.assertFalse(captured['generate'])
        # A TileEncoder's own preprocessing is used.
        self.assertIs(hm.interface.transform, model.transform)

    def test_plain_module_and_saved_tile_spec(self):
        captured = {}
        model = nn.Sequential(nn.Conv2d(3, 2, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        model.histox_info = SimpleNamespace(tile_spec=hx.TileSpec(256, 128))
        custom = lambda x: x  # noqa: E731
        with mock.patch.object(ModelHeatmap, '__init__', _record_init(captured)):
            hm = Heatmap('slide.svs', model, generate=False, stride_div=1)
            self.assertEqual((captured['tile_px'], captured['stride_div']), (256, 1))
            self.assertEqual(hm.interface.transform, 'default')
            hm = Heatmap('slide.svs', model, generate=False, transform=custom,
                         img_format='jpg', apply_softmax=False)
        self.assertIs(hm.interface.transform, custom)
        self.assertEqual(captured['img_format'], 'jpg')
        self.assertFalse(captured['apply_softmax'])


class MILModuleTest(unittest.TestCase):

    def test_config_for_model(self):
        model = ABMIL(8, 2)
        config = config_for_model(model)
        self.assertIsInstance(config, TrainerConfig)
        self.assertTrue(config.model_config.use_lens)
        given = mil_config(model, loss='mse')
        self.assertIs(config_for_model(model, given), given)
        loaded, cfg = load_model_weights(model)
        self.assertIs(loaded, model)
        self.assertIs(cfg.model_fn, ABMIL)
        self.assertIsNone(model_dir_of(model))
        self.assertEqual(model_dir_of('some/dir'), 'some/dir')

    def test_config_from_loaded_model_dir(self):
        from histox.mil.train import _log_mil_params
        model = Attention_MIL(8, 2)
        config = mil_config('attention_mil', loss='mse', epochs=3)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, 'models'))
            torch.save(model.state_dict(), os.path.join(d, 'models', 'best_valid.pth'))
            _log_mil_params(config, 'y', None, [], 8, 2, d)
            loaded = hx.load(d)
            self.assertEqual(model_dir_of(loaded), d)
            cfg = config_for_model(loaded)
        self.assertEqual(cfg.model_config.loss, 'mse')
        self.assertEqual(cfg.epochs, 3)

    def test_mil_features_from_aggregator(self):
        from histox.mil.features import MILFeatures
        torch.manual_seed(0)
        model = ABMIL(8, 2).eval()
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for name in ('s1', 's2', 's3'):
                p = os.path.join(d, f'{name}.pt')
                torch.save(torch.randn(6, 8), p)
                paths.append(p)
            feats = MILFeatures(model, np.array(paths), slides=['s1', 's2', 's3'], device='cpu')
        self.assertEqual(feats.num_features, 256)
        self.assertEqual(len(feats.activations), 3)
        self.assertIsNotNone(feats.attentions)


if __name__ == '__main__':
    unittest.main()
