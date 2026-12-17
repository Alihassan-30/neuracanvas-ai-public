"""Conservative differentiable color, translation and cutout augmentation."""
import tensorflow as tf


def augment(images, rng):
    batch = tf.shape(images)[0]
    shape = (batch, 1, 1, 1)
    brightness = rng.uniform(shape, minval=-0.1, maxval=0.1)
    contrast = rng.uniform(shape, minval=0.9, maxval=1.1)
    saturation = rng.uniform(shape, minval=0.9, maxval=1.1)
    mean = tf.reduce_mean(images, axis=(1, 2, 3), keepdims=True)
    images = (images - mean) * contrast + mean + brightness
    gray = tf.reduce_mean(images, axis=-1, keepdims=True)
    images = (images - gray) * saturation + gray
    shifts = rng.uniform((batch, 2), minval=-2, maxval=3, dtype=tf.int32)
    height, width = tf.shape(images)[1], tf.shape(images)[2]
    y, x = tf.meshgrid(tf.range(height), tf.range(width), indexing="ij")

    padded = tf.pad(images, ((0, 0), (2, 2), (2, 2), (0, 0)))
    rows = tf.broadcast_to(y[None, ...], (batch, height, width)) - shifts[:, 0, None, None] + 2
    columns = tf.broadcast_to(x[None, ...], (batch, height, width)) - shifts[:, 1, None, None] + 2
    indices = tf.broadcast_to(tf.range(batch)[:, None, None], (batch, height, width))
    images = tf.gather_nd(padded, tf.stack((indices, rows, columns), axis=-1))
    centers_y = rng.uniform((batch, 1, 1), minval=0, maxval=height, dtype=tf.int32)
    centers_x = rng.uniform((batch, 1, 1), minval=0, maxval=width, dtype=tf.int32)
    cut = (tf.abs(y[None, ...] - centers_y) < 4) & (tf.abs(x[None, ...] - centers_x) < 4)
    return tf.where(cut[..., None], tf.zeros_like(images), images)
