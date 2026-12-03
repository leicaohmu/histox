"""ModelParams with custom model classes, functions, and module instances."""

import json
import os
import pickle
import tempfile
import unittest

import torch
from torch import nn

import histox as hx
from histox.model.extractors._factory_torch import TorchFeatureExtractor
from histox.model.torch import ModelParams, ModelWrapper
from histox.nn import TileEncoder


class TinyNet(nn.Module):
    """A backbone in the torchvision style, with a final ``fc`` layer."""

    def __init__(self, width=4, pretrained=None):
        super().__init__()
        self.pretrained = pretrained
        self.body = nn.Sequential(nn.Conv2d(3, width, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.fc = nn.Linear(width, 10)

    def forward(self, x):
        return self.fc(self.body(x))


def tiny_net(width=4):
    return TinyNet(width)


class TinyEncoder(TileEncoder):
    def __init__(self, width=5):
        super().__init__()
        self.num_features = width
        self.net = nn.Sequential(nn.Conv2d(3, width, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, images):
        return self.net(images)


class TinyExtractor(TorchFeatureExtractor):
    tag = 'model_params_test_extractor'

    def __init__(self, width=6):
        super().__init__(mixed_precision=False)
        self.model = nn.Sequential(nn.Conv2d(3, width, 3), nn.AdaptiveAvgPool2d(1),
                                   nn.Flatten()).to(self.device).eval()
        self.num_features = width
        self.preprocess_kwargs = {'standardize': False}

    def dump_config(self):
        return {'class': f'{__name__}.TinyExtractor',
                'kwargs': {'width': self.model[0].out_channels}}


def _hp(model, **kwargs):
    return ModelParams(tile_px=32, tile_um=64, model=model, **kwargs)


def _same(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


class ModelParamsModuleTest(unittest.TestCase):

    def setUp(self):
        self.registered = dict(ModelParams.ModelDict)

    def tearDown(self):
        # Custom models must not leak into the class-level registry.
        self.assertEqual(ModelParams.ModelDict, self.registered)

    def test_class(self):
        hp = _hp(TinyNet, model_kwargs={'width': 6})
        self.assertEqual(hp.model, f'{__name__}.TinyNet')
        model = hp.build_model(num_classes=3, pretrain='imagenet')
        self.assertIsInstance(model, ModelWrapper)
        self.assertEqual(model.model.fc.__class__, nn.Identity)  # head replaced
        self.assertEqual(model.model.pretrained, 'imagenet')   # passed when accepted
        self.assertEqual(tuple(model(torch.zeros(2, 3, 32, 32)).shape), (2, 3))
        d = hp.to_dict()
        self.assertEqual((d['model'], d['model_kwargs']), (f'{__name__}.TinyNet', {'width': 6}))
        self.assertNotIn('model_module', d)
        again = ModelParams.from_dict(json.loads(json.dumps(d)))
        self.assertEqual(again.model, hp.model)
        self.assertEqual(again.build_model(num_classes=3).model.body[0].out_channels, 6)

    def test_function_and_import_path(self):
        self.assertEqual(_hp(tiny_net).model, f'{__name__}.tiny_net')
        hp = _hp(f'{__name__}.tiny_net', model_kwargs={'width': 3})
        self.assertEqual(hp.build_model(num_classes=2).model.body[0].out_channels, 3)

    def test_named_builder_and_errors(self):
        hp = _hp({'mynet': lambda: TinyNet(2)})
        self.assertEqual(hp.model, 'mynet')
        self.assertIsInstance(hp.build_model(num_classes=2).model, TinyNet)
        with self.assertRaises(ValueError):
            _hp('not_a_model')
        with self.assertRaises(hx.errors.ModelError):
            _hp(TinyNet, model_kwargs={'depth': 3}).build_model(num_classes=2)

    def test_registered_names_unchanged(self):
        hp = _hp('resnet18')
        self.assertEqual(hp.model, 'resnet18')
        self.assertIsNone(hp.model_kwargs)
        self.assertIsNone(hp.model_module)

    def test_tile_encoder_instance(self):
        torch.manual_seed(0)
        enc = TinyEncoder(width=5)
        hp = _hp(enc)
        self.assertIs(hp.model_module, enc)
        self.assertEqual(hp.model, f'{__name__}.TinyEncoder')
        self.assertEqual(hp.model_kwargs, {'width': 5})
        m1, m2 = hp.build_model(num_classes=2), hp.build_model(num_classes=2)
        # Each build starts from a copy of the given encoder.
        self.assertIsNot(m1.model, enc)
        self.assertIsNot(m1.model, m2.model)
        self.assertTrue(_same(m1.model, enc))
        self.assertEqual(m1.fc0.in_features, 5)
        with torch.no_grad():
            m1.model.net[0].weight.add_(1)
        self.assertFalse(_same(m1.model, enc))
        self.assertTrue(_same(m2.model, enc))
        # Picklable, as for training in a separate process.
        restored = pickle.loads(pickle.dumps(hp))
        self.assertTrue(_same(restored.build_model(num_classes=2).model, enc))
        # Rebuilt from params.json with the recorded arguments.
        rebuilt = ModelParams.from_dict(json.loads(json.dumps(hp.to_dict())))
        self.assertIsNone(rebuilt.model_module)
        self.assertEqual(rebuilt.build_model(num_classes=2).model.net[0].out_channels, 5)

    def test_extractor_encoder_instance(self):
        enc = TinyExtractor(width=7).encoder
        hp = _hp(enc)
        self.assertEqual(hp.model, 'histox.nn._encoder._encoder_from_extractor_config')
        self.assertEqual(hp.model_kwargs['extractor']['kwargs'], {'width': 7})
        model = hp.build_model(num_classes=2)
        self.assertEqual(model.fc0.in_features, 7)
        self.assertEqual(tuple(model(torch.zeros(2, 3, 32, 32)).shape), (2, 2))
        rebuilt = ModelParams.from_dict(json.loads(json.dumps(hp.to_dict())))
        self.assertIsInstance(rebuilt.build_model(num_classes=2).model, TileEncoder)
        # Gradients reach the copied network.
        model(torch.zeros(2, 3, 32, 32)).sum().backward()
        self.assertIsNotNone(next(model.model.parameters()).grad)

    def test_untrainable_extractor_encoder(self):
        enc = TinyExtractor().encoder
        enc._extractor.model = lambda x: x  # e.g. an activation-reading extractor
        self.assertFalse(enc.trainable)
        with self.assertRaisesRegex(ValueError, 'cannot be trained'):
            _hp(enc)

    def test_load_saved_model(self):
        torch.manual_seed(0)
        hp = _hp(TinyEncoder(width=4))
        model = hp.build_model(num_classes=2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'trained_model_epoch1.zip')
            torch.save(model.state_dict(), path)
            hx.util.write_json({'hp': hp.to_dict(), 'outcomes': ['y'], 'model_type': 'classification',
                                'outcome_labels': {'0': 'a', '1': 'b'}, 'input_feature_sizes': None,
                                'tile_px': 32, 'tile_um': 64},
                               os.path.join(d, 'params.json'))
            loaded = hx.model.torch.load(path)
        self.assertTrue(_same(loaded, model))


class TileClassifierMethodTest(unittest.TestCase):

    def test_instance(self):
        from histox.workflows import TileClassifierMethod
        enc = TinyEncoder(width=3)
        method = TileClassifierMethod(project='/tmp/proj', tile_px=32, tile_um=64, model=enc)
        self.assertIs(method.model_params().model_module, enc)
        cfg = method.public_config()
        self.assertEqual(cfg['model'], f'{__name__}.TinyEncoder')
        json.dumps(cfg)


if __name__ == '__main__':
    unittest.main()
