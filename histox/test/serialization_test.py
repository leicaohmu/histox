import importlib.util
import json
import os
import tempfile
import unittest

import torch
from torch import nn

import histox as hx
from histox.mil.models import Attention_MIL
from histox.model._card import ModelCard
from histox.model.extractors._factory_torch import TorchFeatureExtractor
from histox.models import ABMIL, TransMIL
from histox.nn import Aggregator, AggregatorOutput, TileEncoder, tile_transform
from histox.nn._init_args import init_args_of

HAS_NYSTROM = importlib.util.find_spec('nystrom_attention') is not None
HAS_SAFETENSORS = importlib.util.find_spec('safetensors') is not None


class Pool(Aggregator):
    provides_attention = False

    def __init__(self, in_features, num_classes, *, hidden=(8, 4), **extra):
        super().__init__()
        self.extra = extra
        self.net = nn.Sequential(nn.Linear(in_features, hidden[0]), nn.ReLU(),
                                 nn.Linear(hidden[0], num_classes))

    def forward(self, features, mask=None, *, coords=None):
        mask = self.full_mask(features) if mask is None else mask
        w = mask.unsqueeze(-1).to(features.dtype)
        return AggregatorOutput(self.net((features * w).sum(1) / w.sum(1).clamp(min=1)))


class SubPool(Pool):
    def __init__(self, in_features):
        super().__init__(in_features, 3, hidden=(5, 5))


class VarArgs(Aggregator):
    def __init__(self, *sizes):
        super().__init__()
        self.lin = nn.Linear(sizes[0], sizes[1])


class Plain(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lin = nn.Linear(n, 2)


class Encoder(TileEncoder):
    num_features = 4

    def __init__(self, width=4):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, width, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.transform = tile_transform(16)

    def forward(self, images):
        return self.net(images)


class Extractor(TorchFeatureExtractor):
    tag = 'serialization_test_extractor'

    def __init__(self, width=6):
        super().__init__(mixed_precision=False)
        self.model = nn.Sequential(nn.Conv2d(3, width, 3), nn.AdaptiveAvgPool2d(1),
                                   nn.Flatten()).to(self.device).eval()
        self.transform = self.build_transform(img_size=16)
        self.num_features = width
        self.preprocess_kwargs = {'standardize': False}

    def dump_config(self):
        return {'class': f'{__name__}.Extractor', 'kwargs': {'width': self.model[0].out_channels}}


def _same_weights(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


class InitArgsTest(unittest.TestCase):

    def test_recorded(self):
        self.assertEqual(init_args_of(Pool(4, 2)),
                         {'in_features': 4, 'num_classes': 2, 'hidden': (8, 4)})
        self.assertEqual(init_args_of(Pool(4, 2, hidden=(3, 3), tag='x')),
                         {'in_features': 4, 'num_classes': 2, 'hidden': (3, 3), 'tag': 'x'})
        # Only the outermost constructor is recorded.
        self.assertEqual(init_args_of(SubPool(7)), {'in_features': 7})
        self.assertIsNone(init_args_of(VarArgs(3, 2)))
        self.assertIsNone(init_args_of(Plain(3)))
        self.assertEqual(init_args_of(ABMIL(16, 3, z_dim=8))['z_dim'], 8)

    def test_from_legacy(self):
        legacy = Attention_MIL(16, 3, z_dim=8)
        self.assertEqual(init_args_of(ABMIL.from_legacy(legacy)),
                         {'in_features': 16, 'num_classes': 3, 'z_dim': 8, 'dropout_p': 0.5,
                          'attention_gate': 0, 'temperature': 1.0})


class SaveLoadTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self._tmp.name, 'model')

    def tearDown(self):
        self._tmp.cleanup()

    def test_abmil_roundtrip(self):
        torch.manual_seed(0)
        model = ABMIL(16, 3, z_dim=8)
        card = ModelCard(name='mine', kind='mil_model', norm_mean=(0.5, 0.5, 0.5))
        hx.save(model, self.dir, card=card, tile_spec=hx.TileSpec(224, '20x'),
                config={'classes': ['a', 'b', 'c']})
        files = set(os.listdir(self.dir))
        self.assertIn('histox_model.json', files)
        self.assertIn('model.safetensors' if HAS_SAFETENSORS else 'model.pt', files)

        loaded = hx.load(self.dir)
        self.assertIsInstance(loaded, ABMIL)
        self.assertFalse(loaded.training)
        self.assertTrue(_same_weights(model, loaded))
        x = torch.randn(2, 5, 16)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(loaded(x).logits, model(x).logits)

        info = loaded.histox_info
        self.assertEqual(info.card, card)
        self.assertEqual(info.tile_spec, hx.TileSpec(224, '20x'))
        self.assertEqual(info.config, {'classes': ['a', 'b', 'c']})
        self.assertEqual(info.histox_version, hx.__version__)
        self.assertEqual(hx.load_info(self.dir).class_path, 'histox.models._abmil.ABMIL')

    def test_custom_aggregator_tuples(self):
        model = Pool(4, 2, hidden=(6, 6), tag='x')
        hx.save(model, self.dir)
        loaded = hx.load(self.dir)
        self.assertEqual(init_args_of(loaded)['hidden'], (6, 6))
        self.assertEqual(loaded.extra, {'tag': 'x'})
        self.assertTrue(_same_weights(model, loaded))

    def test_overwrite(self):
        hx.save(Pool(4, 2), self.dir)
        with self.assertRaises(FileExistsError):
            hx.save(Pool(4, 2), self.dir)
        hx.save(Pool(4, 3), self.dir, overwrite=True)
        self.assertEqual(hx.load(self.dir).net[-1].out_features, 3)

    def test_plain_module(self):
        model = Plain(3)
        hx.save(model, self.dir)
        with self.assertRaisesRegex(ValueError, 'model=model'):
            hx.load(self.dir)
        loaded = hx.load(self.dir, model=Plain(3))
        self.assertTrue(_same_weights(model, loaded))
        # Explicit init_args make it rebuildable.
        hx.save(model, self.dir, init_args={'n': 3}, overwrite=True)
        self.assertTrue(_same_weights(model, hx.load(self.dir)))

    def test_unserializable_args(self):
        model = ABMIL(16, 2, encoder=nn.Sequential(nn.Linear(16, 256), nn.ReLU()))
        with self.assertRaisesRegex(TypeError, 'init_args.encoder'):
            hx.save(model, self.dir)

    def test_newer_format_rejected(self):
        hx.save(Pool(4, 2), self.dir)
        path = os.path.join(self.dir, 'histox_model.json')
        with open(path) as f:
            d = json.load(f)
        d['format_version'] = 99
        with open(path, 'w') as f:
            json.dump(d, f)
        with self.assertRaisesRegex(ValueError, 'Upgrade HistoX'):
            hx.load_info(self.dir)

    def test_legacy_conversion(self):
        torch.manual_seed(0)
        legacy = Attention_MIL(16, 3, z_dim=8).eval()
        hx.save(ABMIL.from_legacy(legacy), self.dir)
        loaded = hx.load(self.dir)
        x = torch.randn(1, 5, 16)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x).logits, legacy(x, torch.tensor([5])))

    @unittest.skipUnless(HAS_NYSTROM, 'nystrom_attention is not installed')
    def test_transmil_from_legacy(self):
        from histox.mil.models import TransMIL as LegacyTransMIL
        torch.manual_seed(0)
        legacy = LegacyTransMIL(16, 2).eval()
        hx.save(TransMIL.from_legacy(legacy), self.dir)
        loaded = hx.load(self.dir)
        x = torch.randn(1, 5, 16)
        with torch.no_grad():
            torch.testing.assert_close(loaded(x).logits, legacy(x))

    def test_tile_encoder(self):
        torch.manual_seed(0)
        enc = Encoder(width=4)
        hx.save(enc, self.dir)
        loaded = hx.load(self.dir)
        self.assertTrue(_same_weights(enc, loaded))
        self.assertEqual(loaded.histox_info.card.num_features, 4)

    def test_extractor_encoder(self):
        torch.manual_seed(0)
        enc = Extractor(width=5).encoder
        with torch.no_grad():
            for p in enc.parameters():
                p.add_(1.0)  # e.g. fine-tuned: saved weights must win
        hx.save(enc, self.dir)
        info = hx.load_info(self.dir)
        self.assertEqual(info.builder, 'extractor')
        loaded = hx.load(self.dir)
        self.assertIsInstance(loaded, TileEncoder)
        self.assertEqual(loaded.num_features, 5)
        self.assertTrue(_same_weights(enc, loaded))

    def test_legacy_mil_dir(self):
        # A directory as written by hx.mil.train_mil().
        torch.manual_seed(0)
        model = Attention_MIL(16, 2)
        os.makedirs(os.path.join(self.dir, 'models'))
        torch.save(model.state_dict(), os.path.join(self.dir, 'models', 'best_valid.pth'))
        params = hx.mil.mil_config('attention_mil').json_dump()
        params.update(input_shape=16, output_shape=2)
        hx.util.write_json(params, os.path.join(self.dir, 'mil_params.json'))
        self.assertEqual(hx.load_info(self.dir).format, 'legacy-mil')
        loaded = hx.load(self.dir)
        self.assertIsInstance(loaded, Attention_MIL)
        self.assertFalse(loaded.training)
        self.assertTrue(_same_weights(model, loaded))

    def test_missing(self):
        with self.assertRaises(FileNotFoundError):
            hx.load(self._tmp.name)


if __name__ == '__main__':
    unittest.main()
