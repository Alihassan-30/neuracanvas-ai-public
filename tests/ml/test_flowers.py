import unittest
import json
import numpy as np
import tensorflow as tf
from ml.datasets.flowers import CLASSES
from ml.gan.contract import ROOT
from ml.gan.models.highres import build_generator, build_discriminator
from backend.app.inference.gan.runtime import validate_contract


class FlowersTest(unittest.TestCase):
    def test_local_manifest_split_hashes_and_class_mapping(self):
        path=ROOT/'data/processed/flowers/manifest.json'
        if not path.exists(): self.skipTest('local Flowers dataset not installed')
        data=json.loads(path.read_text()); self.assertEqual(data['classes'],list(CLASSES))
        seen={}
        for split,rows in data['manifest'].items():
            for item in rows:
                self.assertEqual(CLASSES[item['label']],item['category'])
                self.assertEqual(seen.setdefault(item['sha256'],split),split)
        self.assertEqual(sum(len(x) for x in data['manifest'].values()),3670)

    def test_mapping_shapes_and_conditioning(self):
        self.assertEqual(CLASSES,('roses','daisy','dandelion','sunflowers','tulips'))
        g=build_generator(5,'flowers_cgan_128_v1');d=build_discriminator(5,'flowers_discriminator_128')
        z=tf.zeros((5,128));labels=tf.reshape(tf.range(5,dtype=tf.int32),(-1,1))
        with tf.GradientTape() as tape:
            images=g([z,labels],training=True); scores=d([images,labels],training=True);loss=tf.reduce_mean(scores)
        gradients=tape.gradient(loss,g.trainable_variables)
        self.assertEqual(tuple(images.shape),(5,128,128,3));self.assertEqual(tuple(scores.shape),(5,1))
        self.assertTrue(all(v is not None for v in gradients));self.assertTrue(np.isfinite(float(tf.linalg.global_norm(gradients))))
        self.assertGreater(float(tf.reduce_max(tf.abs(images[0]-images[4]))),0)
        validate_contract({'classes':list(CLASSES),'latent_dim':128,'image_shape':[128,128,3],'color_mode':'RGB','architecture':g.name,'noise_distribution':'standard_normal','output_range':[-1,1],'pixel_scale':127.5})

if __name__=='__main__':unittest.main()
