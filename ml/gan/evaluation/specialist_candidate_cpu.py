"""Check a candidate's metadata, deterministic CPU PNG and direct pixels."""
import argparse
import io
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
from backend.app.inference.gan.runtime import Generator
from ml.gan.contract import CLASSES


def main():
    p=argparse.ArgumentParser();p.add_argument('--category',choices=CLASSES,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();start=time.perf_counter();model=Generator(args.model,'cpu');load=time.perf_counter()-start
    assert model.contract['supported_classes']==[args.category]
    assert model.contract['classes'].index(args.category)==CLASSES.index(args.category)
    start=time.perf_counter();png=model.generate_png(args.category,42);first=time.perf_counter()-start
    assert model.generate_png(args.category,42)==png
    with Image.open(io.BytesIO(png)) as img:
        assert img.mode=='RGB' and img.size==(128,128)
        actual=np.asarray(img)
    z=np.random.default_rng(42).standard_normal((1,128),dtype=np.float32)
    label=np.array([[CLASSES.index(args.category)]],dtype=np.int32)
    with tf.device('/CPU:0'):raw=model.model([z,label],training=False).numpy()[0]
    np.testing.assert_array_equal(actual,np.rint((raw+1)*127.5).clip(0,255).astype(np.uint8))
    for other in CLASSES:
        if other==args.category:continue
        try:model.generate_png(other,42)
        except ValueError:pass
        else:raise AssertionError('unsupported category accepted')
    result={'category':args.category,'sha256':model.sha256,'load_seconds':load,'first_image_seconds':first,
            'shape':[128,128,3],'direct_png_exact':True,'repeat_exact':True,'unsupported_rejected':True}
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
