"""Portable Keras residual 2x reconstruction network."""
import keras
from keras import layers


def build_sr():
    inputs=keras.Input((128,128,3),name='low_rgb')
    x=layers.Conv2D(32,3,padding='same',activation='relu',name='features')(inputs)
    for i in range(4):
        residual=layers.Conv2D(32,3,padding='same',activation='relu',name=f'block{i}_conv1')(x)
        residual=layers.Conv2D(32,3,padding='same',name=f'block{i}_conv2')(residual)
        residual=layers.Rescaling(.1,name=f'block{i}_scale')(residual)
        x=layers.Add(name=f'block{i}_add')([x,residual])
    x=layers.UpSampling2D(size=2,interpolation='nearest',name='learned_upsample_input')(x)
    x=layers.Conv2D(32,3,padding='same',activation='relu',name='upsample_conv')(x)
    residual=layers.Conv2D(3,3,padding='same',kernel_initializer='zeros',bias_initializer='zeros',name='reconstruction')(x)
    baseline=layers.UpSampling2D(size=2,interpolation='bicubic',name='bicubic_skip')(inputs)
    output=layers.ReLU(max_value=1.,name='rgb_clamp')(layers.Add()([baseline,residual]))
    return keras.Model(inputs,output,name='neuracanvas_sr_2x_v1')
