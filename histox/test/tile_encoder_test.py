import unittest
import warnings

import numpy as np
import torch
from torch import nn

import histox as hx
from histox.features import bag_from_grid
from histox.model.base import BaseFeatureExtractor
from histox.model.extractors._factory_torch import TorchFeatureExtractor
from histox.nn import (CoxPHLoss, GatedAttentionPool, MaskedMaxPool, MaskedMeanPool,
                       TileEncoder, lens_to_mask, tile_transform)


class TinyEncoder(TileEncoder):
    num_features = 4

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.transform = tile_transform(16)

    def forward(self, images):
        return self.net(images)


class TinyExtractor(TorchFeatureExtractor):
    tag = 'tiny_extractor'

    def __init__(self):
        super().__init__(mixed_precision=False)
        self.model = nn.Sequential(nn.Conv2d(3, 6, 3), nn.AdaptiveAvgPool2d(1),
                                   nn.Flatten()).to(self.device).eval()
        self.transform = self.build_transform(img_size=16)
        self.num_features = 6
        self.preprocess_kwargs = {'standardize': False}

    def dump_config(self):
        return {'class': 'TinyExtractor', 'kwargs': {}}


class TileEncoderTest(unittest.TestCase):

    def test_custom_encoder(self):
        torch.manual_seed(0)
        enc = TinyEncoder().eval()
        tiles = torch.randint(0, 255, (3, 3, 32, 32), dtype=torch.uint8)
        out = enc.encode(tiles)
        self.assertEqual(tuple(out.shape), (3, 4))
        self.assertEqual(enc.card.num_features, 4)
        self.assertEqual(enc.config()['class'].split('.')[-1], 'TinyEncoder')
        self.assertIs(hx.nn.TileEncoder, TileEncoder)
        with self.assertRaises(NotImplementedError):
            TileEncoder()(torch.zeros(1, 3, 8, 8))

    def test_extractor_adapter_matches_extractor(self):
        torch.manual_seed(0)
        ext = TinyExtractor()
        enc = ext.encoder
        self.assertIsInstance(enc, TileEncoder)
        self.assertEqual(enc.num_features, 6)
        self.assertEqual(enc.config(), ext.dump_config())
        self.assertIn(id(ext.model), [id(m) for m in enc.modules()])
        tiles = torch.randint(0, 255, (2, 32, 32, 3), dtype=torch.uint8)  # WHC, as extractors accept
        cwh = tiles.permute(0, 3, 1, 2).contiguous()
        with torch.no_grad():
            torch.testing.assert_close(enc.encode(cwh.to(ext.device)).cpu(), ext(tiles).cpu())

    def test_backend_argument(self):
        self.assertEqual(BaseFeatureExtractor().backend, 'torch')
        from histox import _deprecation
        _deprecation._TENSORFLOW_WARNED = False
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                BaseFeatureExtractor(backend='tensorflow')
            self.assertTrue(any(issubclass(w.category, hx.HistoXDeprecationWarning) for w in caught))
        finally:
            _deprecation._TENSORFLOW_WARNED = True

    def test_bag_from_grid(self):
        grid = np.ma.masked_all((2, 3, 2), dtype=np.float32)   # (grid_y, grid_x, F)
        grid[0, 1] = [1, 2]
        grid[1, 2] = [3, 4]
        coord = np.array([[10, 20, 1, 0], [30, 40, 2, 1], [50, 60, 0, 0]])  # x, y, gx, gy
        feats, kept = bag_from_grid(grid, coord)
        self.assertEqual(kept.tolist(), [True, True, False])
        self.assertEqual(feats.tolist(), [[1, 2], [3, 4]])
        self.assertEqual(feats.dtype, np.float32)


class LayersTest(unittest.TestCase):

    def test_pooling(self):
        x = torch.tensor([[[1., 5.], [3., -1.], [100., 100.]]])
        mask = lens_to_mask(torch.tensor([2]), 3)
        torch.testing.assert_close(MaskedMeanPool()(x, mask), torch.tensor([[2., 2.]]))
        torch.testing.assert_close(MaskedMaxPool()(x, mask), torch.tensor([[3., 5.]]))
        empty = torch.zeros(1, 3, dtype=torch.bool)
        self.assertEqual(MaskedMaxPool()(x, empty).tolist(), [[0., 0.]])
        pooled, w = GatedAttentionPool(2, hidden=4)(x, mask)
        self.assertEqual(tuple(pooled.shape), (1, 2))
        self.assertEqual(w[0, 2].item(), 0.0)
        self.assertAlmostEqual(w.sum().item(), 1.0, places=5)

    def test_cox_loss_moved(self):
        from histox.mil.models.ps3 import CoxPHLoss as Old
        self.assertIs(Old, CoxPHLoss)
        loss = CoxPHLoss()(torch.tensor([0.5, -0.2, 0.1]), torch.tensor([3., 2., 1.]),
                           torch.tensor([1, 0, 1]))
        self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    unittest.main()
