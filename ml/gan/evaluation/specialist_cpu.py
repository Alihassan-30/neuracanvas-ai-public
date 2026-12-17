"""Verify native CPU determinism, metadata and class restrictions for specialists."""
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from io import BytesIO
from backend.app.inference.gan.runtime import Generator
from ml.gan.contract import ROOT, CLASSES


def main():
    result={}
    for category in CLASSES:
        path=ROOT/f'artifacts/checkpoints/phase5-5-{category}/generator-ema-005.keras'
        start=time.perf_counter(); model=Generator(path,'cpu');load=time.perf_counter()-start
        assert model.contract.get('supported_classes')==[category]
        assert model.contract['classes'].index(category)==CLASSES.index(category)
        start=time.perf_counter(); png=model.generate_png(category,42);first=time.perf_counter()-start
        assert model.generate_png(category,42)==png
        with Image.open(BytesIO(png)) as image: assert image.size==(128,128) and image.mode=='RGB'
        for other in CLASSES:
            if other!=category:
                try: model.generate_png(other,42)
                except ValueError: pass
                else: raise AssertionError('Unsupported category accepted')
        z=np.random.default_rng(42).standard_normal((1,128),dtype=np.float32)
        labels=np.array([[CLASSES.index(category)]],dtype=np.int32)
        with tf.device('/CPU:0'): raw=model.model([z,labels],training=False).numpy()[0]
        expected=np.rint((raw+1)*127.5).clip(0,255).astype(np.uint8)
        with Image.open(BytesIO(png)) as image: np.testing.assert_array_equal(np.asarray(image),expected)
        result[category]={'sha256':model.sha256,'load_seconds':load,'first_image_seconds':first,'native_shape':[128,128,3],'repeat_and_direct_match':True}
        print(category,result[category],flush=True)
    out=ROOT/'artifacts/metrics/phase5_5_cpu_verification.json';out.write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()
