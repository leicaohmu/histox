import os
import shutil
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import histox as hx
from histox.data import (TFRecordStore, TileBagDataset, TileDataset, TileStore,
                         collate_bags)


def _tile(value, px=8):
    img = np.zeros((px, px, 3), np.uint8)
    img[..., 0] = value          # red channel encodes (slide, tile)
    img[0, 0, 1] = 7
    return img


class MemoryStore(TileStore):
    """Tiles held in memory; red channel = 10 * slide number + tile number."""

    def __init__(self, sizes):
        self.sizes = sizes

    def slides(self):
        return list(self.sizes)

    def coords(self, slide):
        n = self.sizes[slide]
        return np.stack([np.arange(n) * 100, np.full(n, 5)], 1).astype(np.int64)

    def read(self, slide, index):
        return _tile(10 * int(slide[1:]) + int(index))


COHORT = hx.Cohort(pd.DataFrame({
    'patient': ['p1', 'p1', 'p2', 'p3'],
    'slide': ['s1', 's2', 's3', 's9'],          # s9 has no tiles
    'label': ['b', 'b', 'a', 'a'],
}))
STORE = MemoryStore({'s1': 3, 's2': 2, 's3': 5})


class TileDatasetTest(unittest.TestCase):

    def test_tiles(self):
        ds = TileDataset(COHORT, STORE, target='label')
        self.assertEqual(len(ds), 10)
        self.assertEqual(ds.classes, ['a', 'b'])
        item = ds[3]                                    # s2, tile 0
        self.assertEqual(item['image'].dtype, torch.uint8)
        self.assertEqual(tuple(item['image'].shape), (3, 8, 8))
        self.assertEqual(item['image'][0, 0, 0].item(), 20)
        self.assertEqual(item['image'][1, 0, 0].item(), 7)
        self.assertEqual(item['coords'].tolist(), [0, 5])
        self.assertEqual((item['slide'], item['patient'], item['target'].item()), ('s2', 'p1', 1))
        batch = next(iter(DataLoader(ds, batch_size=4)))
        self.assertEqual(tuple(batch['image'].shape), (4, 3, 8, 8))

    def test_max_tiles_per_slide(self):
        ds = TileDataset(COHORT, STORE, max_tiles_per_slide=2, seed=1)
        self.assertEqual(len(ds), 6)
        again = TileDataset(COHORT, STORE, max_tiles_per_slide=2, seed=1)
        self.assertEqual([ds[i]['image'][0, 0, 0].item() for i in range(6)],
                         [again[i]['image'][0, 0, 0].item() for i in range(6)])


class TileBagDatasetTest(unittest.TestCase):

    def test_random_bags_and_alignment(self):
        ds = TileBagDataset(COHORT, STORE, target='label', bag_size=2)
        torch.manual_seed(0)
        item = ds[2]                                    # s3, 5 tiles
        self.assertEqual(tuple(item['image'].shape), (2, 3, 8, 8))
        tile_numbers = (item['image'][:, 0, 0, 0] - 30).tolist()
        self.assertEqual(item['coords'][:, 0].tolist(), [100 * t for t in tile_numbers])
        self.assertEqual(ds[1]['image'].shape[0], 2)    # s2 has exactly 2

    def test_first_all_and_callable(self):
        first = TileBagDataset(COHORT, STORE, bag_size=2, sampler='first')
        self.assertEqual(first[2]['image'][:, 0, 0, 0].tolist(), [30, 31])
        everything = TileBagDataset(COHORT, STORE, bag_size=None)
        self.assertEqual(everything[2]['image'].shape[0], 5)
        last_two = TileBagDataset(COHORT, STORE, sampler=lambda slide, c: [len(c) - 1, len(c) - 2])
        self.assertEqual(last_two[2]['image'][:, 0, 0, 0].tolist(), [34, 33])

    def test_patient_level_and_collate(self):
        ds = TileBagDataset(COHORT, STORE, target='label', bag_size=None, level='patient')
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds[0]['slide'], ['s1', 's2'])
        self.assertEqual(ds[0]['image'].shape[0], 5)
        batch = collate_bags([ds[0], ds[1]])
        self.assertEqual(tuple(batch['image'].shape), (2, 5, 3, 8, 8))
        self.assertEqual(batch['lens'].tolist(), [5, 5])
        capped = TileBagDataset(COHORT, STORE, bag_size=3, level='patient')
        self.assertEqual(capped[0]['image'].shape[0], 3)

    def test_collate_pads_images(self):
        ds = TileBagDataset(COHORT, STORE, bag_size=None)
        loader = DataLoader(ds, batch_size=3, collate_fn=collate_bags)
        batch = next(iter(loader))
        self.assertEqual(tuple(batch['image'].shape), (3, 5, 3, 8, 8))
        self.assertEqual(batch['mask'].sum(1).tolist(), [3, 2, 5])
        self.assertTrue(torch.all(batch['image'][~batch['mask']] == 0))
        self.assertTrue(torch.all(batch['coords'][~batch['mask']] == -1))

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            TileBagDataset(COHORT, STORE, sampler='best')
        with self.assertRaises(ValueError):
            TileBagDataset(COHORT, STORE, bag_size=0)
        with self.assertRaises(FileNotFoundError):
            TileDataset(COHORT, STORE, missing='error')


class TFRecordStoreTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from histox.io import serialized_record
        from histox.tfrecord import TFRecordWriter
        cls.tmp = tempfile.mkdtemp()
        for name, n in (('s1', 3), ('s3', 2)):
            writer = TFRecordWriter(os.path.join(cls.tmp, f'{name}.tfrecords'))
            for i in range(n):
                img = _tile(10 * int(name[1:]) + i)
                png = cv2.imencode('.png', cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()
                writer.write(serialized_record(name.encode(), png, 100 * i + 50, 7))
            writer.close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_store_and_dataset(self):
        store = TFRecordStore(self.tmp)
        self.assertEqual(sorted(store.slides()), ['s1', 's3'])
        self.assertEqual(store.coords('s1').tolist(), [[50, 7], [150, 7], [250, 7]])
        np.testing.assert_array_equal(store.read('s1', 2), _tile(12))
        ds = TileBagDataset(COHORT, self.tmp, target='label', bag_size=None)
        self.assertEqual(ds.slides, ['s1', 's3'])
        self.assertEqual(ds[1]['image'][:, 0, 0, 0].tolist(), [30, 31])
        workers = DataLoader(TileDataset(COHORT, store), batch_size=5, num_workers=2)
        batch = next(iter(workers))
        self.assertEqual(sorted(batch['image'][:, 0, 0, 0].tolist()), [10, 11, 12, 30, 31])


if __name__ == '__main__':
    unittest.main()
