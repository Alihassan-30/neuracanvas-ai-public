"""Portable 128-pixel conditional GAN models."""
import keras
from keras import layers

from ml.gan.contract import CLASSES, LATENT_DIM


def build_generator(num_classes=len(CLASSES), model_name="afhq_cgan_128_v1"):
    noise = keras.Input((LATENT_DIM,), name="noise", dtype="float32")
    label = keras.Input((1,), name="class_id", dtype="int32")
    embedding = layers.Flatten()(layers.Embedding(num_classes, 64, name="class_embedding")(label))
    x = layers.Concatenate()([noise, embedding])
    x = layers.Dense(4 * 4 * 256, use_bias=False)(x)
    x = layers.Reshape((4, 4, 256))(x)
    for channels in (256, 128, 96, 64, 32):
        x = layers.UpSampling2D(interpolation="bilinear", data_format="channels_last")(x)
        x = layers.Conv2D(channels, 3, padding="same", use_bias=False, data_format="channels_last")(x)
        x = layers.BatchNormalization(axis=-1)(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)
    rgb = layers.Conv2D(3, 3, padding="same", activation="tanh", name="rgb", data_format="channels_last")(x)
    return keras.Model([noise, label], rgb, name=model_name)


def build_discriminator(num_classes=len(CLASSES), model_name="discriminator_128"):
    image = keras.Input((128, 128, 3), name="image")
    label = keras.Input((1,), name="class_id", dtype="int32")
    x = image
    for channels in (32, 64, 128, 192, 256):
        x = layers.Conv2D(channels, 4, strides=2, padding="same", data_format="channels_last")(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)
    features = layers.Dense(128)(layers.Flatten()(x))
    embedding = layers.Flatten()(layers.Embedding(num_classes, 128)(label))
    return keras.Model([image, label], layers.Add()([layers.Dense(1)(features), layers.Dot(axes=1)([features, embedding])]), name=model_name)
