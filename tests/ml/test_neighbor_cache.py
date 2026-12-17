import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ml.gan.evaluation.phase3_neighbors import extractor_fingerprint, training_features, training_fingerprint


class NeighborCacheTest(unittest.TestCase):
    def test_actual_extractor_weights_change_fingerprint(self):
        class Weight:
            def __init__(self, value): self.value = np.array(value, dtype=np.float32)
            def numpy(self): return self.value
        class Extractor:
            def __init__(self, value): self.weights = [Weight(value)]
        self.assertEqual(extractor_fingerprint(Extractor([1, 2])), extractor_fingerprint(Extractor([1, 2])))
        self.assertNotEqual(extractor_fingerprint(Extractor([1, 2])), extractor_fingerprint(Extractor([1, 3])))

    def test_cache_tracks_image_bytes_extractor_and_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            photo = root / 'animal.jpg'
            photo.write_bytes(b'first')
            cache = root / 'features-v2.npz'
            paths = [photo]
            calls = []
            def extract(_extractor, _paths):
                calls.append(1)
                return np.array([[3., 4.]], dtype=np.float32)
            with patch('ml.gan.evaluation.phase3_neighbors.file_features', side_effect=extract), \
                 patch('ml.gan.evaluation.phase3_neighbors.real_features', side_effect=extract):
                first = training_features(None, paths, cache, root, 'standard', 'extractor-a')
                np.testing.assert_array_equal(first, training_features(None, paths, cache, root, 'standard', 'extractor-a'))
                self.assertEqual(len(calls), 1)
                photo.write_bytes(b'other')  # Same path and byte length.
                training_features(None, paths, cache, root, 'standard', 'extractor-a')
                training_features(None, paths, cache, root, 'standard', 'extractor-b')
                training_features(None, paths, cache, root, 'highres', 'extractor-b')
                self.assertEqual(len(calls), 4)
                cache.write_bytes(b'corrupt')
                training_features(None, paths, cache, root, 'highres', 'extractor-b')
                self.assertEqual(len(calls), 5)
                raw = training_features(None, paths, cache, root, 'highres', 'extractor-b', feature_fn=extract, normalize=False)
                np.testing.assert_array_equal(raw, [[3., 4.]])
                self.assertEqual(len(calls), 6)

    def test_files_changed_during_extraction_are_not_cached(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            photo = root / 'animal.jpg'
            photo.write_bytes(b'before')
            cache = root / 'features.npz'
            def change(_extractor, _paths):
                photo.write_bytes(b'after')
                return np.array([[1., 2.]], dtype=np.float32)
            with patch('ml.gan.evaluation.phase3_neighbors.file_features', side_effect=change):
                with self.assertRaisesRegex(ValueError, 'changed during'):
                    training_features(None, [photo], cache, root, 'standard', 'extractor')
            self.assertFalse(cache.exists())
            self.assertNotEqual(training_fingerprint([photo], root, 'one', 'standard'),
                                training_fingerprint([photo], root, 'two', 'standard'))


if __name__ == '__main__':
    unittest.main()
