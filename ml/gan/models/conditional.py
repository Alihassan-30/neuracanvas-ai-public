import keras
from keras import layers

from ml.gan.contract import CLASSES, IMAGE_SHAPE, IMAGE_SIZE, LATENT_DIM, model_contract


def build_generator():
    noise = keras.Input((LATENT_DIM,), name="noise", dtype="float32")
    label = keras.Input((1,), name="class_id", dtype="int32")
    embedding = layers.Embedding(len(CLASSES), 32, name="class_embedding")(label)
    x = layers.Concatenate()([noise, layers.Flatten()(embedding)])
    side = IMAGE_SIZE // 8
    x = layers.Dense(side * side * 128, use_bias=False)(x)
    x = layers.Reshape((side, side, 128))(x)
    for filters in (128, 64, 32):
        x = layers.UpSampling2D(data_format="channels_last", interpolation="nearest")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, data_format="channels_last")(x)
        x = layers.BatchNormalization(axis=-1)(x)
        x = layers.ReLU()(x)
    rgb = layers.Conv2D(3, 3, padding="same", activation="tanh", data_format="channels_last", name="rgb")(x)
    return keras.Model([noise, label], rgb, name=model_contract()["architecture"])


def build_discriminator():
    image = keras.Input(IMAGE_SHAPE, name="image")
    label = keras.Input((1,), name="class_id", dtype="int32")
    x = image
    for filters in (32, 64, 128, 128):
        x = layers.Conv2D(filters, 4, strides=2, padding="same", data_format="channels_last")(x)
        x = layers.LeakyReLU(negative_slope=0.2)(x)
    features = layers.Dense(128)(layers.Flatten(data_format="channels_last")(x))
    embedding = layers.Flatten()(layers.Embedding(len(CLASSES), 128)(label))
    projection = layers.Dot(axes=1)([features, embedding])
    score = layers.Add()([layers.Dense(1)(features), projection])
    return keras.Model([image, label], score, name="conditional_discriminator")
