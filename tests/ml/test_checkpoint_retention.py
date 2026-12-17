import tempfile
import unittest
from pathlib import Path

import tensorflow as tf


class CheckpointRetentionTest(unittest.TestCase):
    def test_unlimited_manager_preserves_milestones(self):
        with tempfile.TemporaryDirectory() as directory:
            counter = tf.Variable(0, dtype=tf.int64)
            checkpoint = tf.train.Checkpoint(epoch=counter)
            manager = tf.train.CheckpointManager(checkpoint, directory, max_to_keep=None)
            for epoch in (5, 10, 15, 20):
                counter.assign(epoch)
                manager.save(checkpoint_number=epoch)
            for epoch in (5, 10, 15, 20):
                self.assertTrue((Path(directory) / f"ckpt-{epoch}.index").exists())


if __name__ == "__main__":
    unittest.main()
