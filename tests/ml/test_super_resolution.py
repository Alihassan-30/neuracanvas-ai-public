import tempfile
import unittest
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from ml.sr.data import paired
from ml.sr.model import build_sr


class SuperResolutionTest(unittest.TestCase):
    def test_portable_keras_roundtrip_and_bicubic_initialization(self):
        model=build_sr();image=np.random.default_rng(8).random((1,128,128,3),dtype=np.float32)
        output=model(image,training=False).numpy()
        baseline=tf.clip_by_value(tf.image.resize(image,(256,256),method='bicubic'),0,1).numpy()
        np.testing.assert_allclose(output,baseline,atol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sr.keras';model.save(path);loaded=keras.models.load_model(path,compile=False)
            np.testing.assert_array_equal(output,loaded(image,training=False).numpy())
        self.assertEqual(output.shape,(1,256,256,3))
        with self.assertRaises(ValueError):loaded(np.zeros((1,64,64,3),dtype=np.float32),training=False)

    def test_paired_augmentation_precedes_downsampling(self):
        image=np.random.default_rng(9).integers(0,256,(300,280,3),dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'image.jpg';tf.io.write_file(str(path),tf.io.encode_jpeg(image))
            low,high=paired(str(path),tf.constant([2,8],tf.int32))
        expected=tf.clip_by_value(tf.image.resize(high,(128,128),method='bicubic',antialias=True),0,1)
        np.testing.assert_allclose(low.numpy(),expected.numpy(),atol=1e-7)
        self.assertEqual(high.shape,(256,256,3));self.assertEqual(low.shape,(128,128,3))


if __name__=='__main__':unittest.main()
