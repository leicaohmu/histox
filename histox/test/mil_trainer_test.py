"""MIL trainers with Aggregator models, and the PyTorch MIL trainer."""

import importlib.util
import os
import tempfile
import unittest

import numpy as np
import torch

import histox as hx
from histox.mil import TorchTrainerConfig, TrainerConfig, mil_config
from histox.mil.models import Attention_MIL
from histox.mil.train._torch import fit
from histox.models import ABMIL
from histox.workflows import MILMethod

HAS_FASTAI = importlib.util.find_spec('fastai') is not None


def _toy_bags(n=24, n_feats=8, seed=0):
    """Two classes; class 'b' bags contain some tiles shifted on feature 0."""
    g = torch.Generator().manual_seed(seed)
    bags = np.empty(n, dtype=object)
    targets = np.array(['a', 'b'] * (n // 2))
    for i in range(n):
        x = torch.randn(int(torch.randint(5, 30, (1,), generator=g)), n_feats, generator=g)
        if targets[i] == 'b':
            x[: max(1, len(x) // 3), 0] += 4.0
        bags[i] = x
    return bags, targets


def _encoder():
    from sklearn.preprocessing import OneHotEncoder
    return OneHotEncoder(sparse_output=False).fit(np.array([['a'], ['b']]))


class ConfigTest(unittest.TestCase):

    def test_aggregator_class(self):
        config = mil_config(ABMIL)
        self.assertTrue(config.model_config.is_aggregator)
        self.assertTrue(config.model_config.use_lens)
        self.assertEqual(config.model_config.model_name, 'ABMIL')
        dumped = config.json_dump()
        self.assertEqual(dumped['params']['model'], 'histox.models._abmil.ABMIL')
        # A configuration read back from mil_params.json rebuilds the class.
        again = mil_config(trainer=dumped['trainer'], **dumped['params'])
        self.assertIs(again.model_fn, ABMIL)
        self.assertIsInstance(again.build_model(8, 2), ABMIL)

    def test_model_instance(self):
        model = ABMIL(8, 2, z_dim=16)
        config = mil_config(model, epochs=2)
        self.assertIs(config.build_model(8, 2), model)
        self.assertEqual(config.model_config.model_name, 'ABMIL')
        self.assertEqual(config.to_dict()['model'], 'histox.models._abmil.ABMIL')

    def test_legacy_names_unchanged(self):
        config = mil_config('attention_mil')
        self.assertEqual(config.to_dict()['model'], 'attention_mil')
        self.assertFalse(config.model_config.is_aggregator)
        if HAS_FASTAI:
            self.assertEqual(type(config), TrainerConfig)

    def test_torch_trainer(self):
        config = mil_config(ABMIL, trainer='torch')
        self.assertIsInstance(config, TorchTrainerConfig)
        self.assertEqual(config.json_dump()['trainer'], 'torch')
        self.assertIn('torch', hx.mil.list_trainers())
        with self.assertRaises(ValueError):
            mil_config(ABMIL, trainer='torch', save_monitor='accuracy')


class TorchFitTest(unittest.TestCase):

    def _loaders(self, config):
        bags, targets = _toy_bags()
        enc = _encoder()
        train = config.build_train_dataloader(bags[:16], targets[:16], enc)
        val = config.build_val_dataloader(bags[16:], targets[16:], enc,
                                          dataloader_kwargs={'shuffle': False})
        return train, val

    def test_fit_aggregator(self):
        torch.manual_seed(0)
        config = mil_config(ABMIL, trainer='torch', batch_size=4, bag_size=16, epochs=15)
        train, val = self._loaders(config)
        n_in, n_out = config.inspect_batch(next(iter(train)))
        self.assertEqual((n_in, n_out), (8, 2))
        with tempfile.TemporaryDirectory() as d:
            result = fit(config.build_model(n_in, n_out), train, val, config.loss_fn(),
                         epochs=config.epochs, lr=1e-2, use_lens=True, device='cpu', outdir=d)
            self.assertTrue(os.path.exists(os.path.join(d, 'models', 'best_valid.pth')))
            self.assertTrue(os.path.exists(os.path.join(d, 'history.csv')))
        self.assertIsInstance(result.model, ABMIL)
        self.assertFalse(result.model.training)
        self.assertEqual(len(result.history), 15)
        self.assertLess(result.history.valid_loss.min(), result.history.valid_loss.iloc[0])
        self.assertGreater(result.history.roc_auc_score.max(), 0.9)

    def test_fit_legacy_model(self):
        torch.manual_seed(0)
        config = mil_config('attention_mil', trainer='torch', batch_size=4, bag_size=16)
        train, val = self._loaders(config)
        result = fit(config.build_model(8, 2), train, val, config.loss_fn(), epochs=3,
                     lr=1e-3, use_lens=config.model_config.use_lens, device='cpu',
                     save_monitor='roc_auc_score')
        self.assertIsInstance(result.model, Attention_MIL)
        self.assertEqual(list(result.history.columns),
                         ['epoch', 'train_loss', 'valid_loss', 'roc_auc_score'])

    def test_empty_loader(self):
        config = mil_config(ABMIL, trainer='torch', batch_size=64)
        train, val = self._loaders(config)
        with self.assertRaisesRegex(ValueError, 'empty'):
            fit(ABMIL(8, 2), train, val, config.loss_fn(), epochs=1, lr=1e-3, use_lens=True)


@unittest.skipUnless(HAS_FASTAI, 'fastai is not installed')
class FastaiAggregatorTest(unittest.TestCase):

    def test_fastai_learner_trains_aggregator(self):
        from histox.mil.train import _fastai
        torch.manual_seed(0)
        bags, targets = _toy_bags()
        config = mil_config(ABMIL, batch_size=4, bag_size=16, epochs=2, lr=1e-3)
        with tempfile.TemporaryDirectory() as d:
            learner, (n_in, n_out) = _fastai.build_learner(
                config, bags, targets, np.arange(16), np.arange(16, 24),
                np.array(['a', 'b']), outdir=d, device='cpu')
            self.assertIsInstance(learner.model, ABMIL)
            learner.fit(2, 1e-3)
            preds, _ = learner.get_preds()
        self.assertEqual(tuple(preds.shape), (8, 2))


class SaveTest(unittest.TestCase):

    def test_trained_aggregator_loads_from_model_dir(self):
        from histox.mil.train import _log_mil_params, _save_histox_model
        from histox.mil.utils import load_model_weights
        torch.manual_seed(0)
        model = ABMIL(8, 2, z_dim=16).eval()
        config = mil_config(model)
        with tempfile.TemporaryDirectory() as d:
            _log_mil_params(config, 'label', ['a', 'b'], [], 8, 2, d)
            torch.save(model.state_dict(), os.path.join(d, 'best_valid.pth'))
            _save_histox_model(model, d)
            self.assertEqual(hx.util.load_json(os.path.join(d, 'mil_params.json'))['histox_model'],
                             'model')
            loaded, loaded_config = load_model_weights(d)
            self.assertIsInstance(loaded, ABMIL)
            self.assertEqual(loaded.histox_info.init_args['z_dim'], 16)
            self.assertIs(loaded_config.model_fn, ABMIL)
            x = torch.randn(1, 5, 8)
            with torch.no_grad():
                torch.testing.assert_close(loaded.cpu()(x).logits, model(x).logits)
            self.assertIsInstance(hx.load(d), ABMIL)


class AttentionSupportTest(unittest.TestCase):

    def test_validate_model(self):
        from histox.mil.utils import _validate_model
        from histox.nn import Aggregator, AggregatorOutput

        class NoAttention(Aggregator):
            provides_attention = False

            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(8, 2)

            def forward(self, features, mask=None, *, coords=None):
                return AggregatorOutput(self.lin(features.mean(1)))

        self.assertEqual(_validate_model(ABMIL(8, 2), True, True), (True, True))
        self.assertEqual(_validate_model(NoAttention(), True, False, allow_errors=True),
                         (False, False))
        self.assertEqual(_validate_model(Attention_MIL(8, 2), True, False), (True, False))


class MILMethodTest(unittest.TestCase):

    def test_instance(self):
        model = ABMIL(8, 2)
        method = MILMethod(model=model, trainer='torch', epochs=1)
        self.assertIs(method.build_model(None), model)
        self.assertIsInstance(method.trainer_config(), TorchTrainerConfig)
        self.assertEqual(method.public_config()['model'], 'histox.models._abmil.ABMIL')


if __name__ == '__main__':
    unittest.main()
