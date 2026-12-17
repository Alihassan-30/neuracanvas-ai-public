"""Compare a trained .keras archive with its complete TensorFlow checkpoint on CPU."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from ml.sr.model import build_sr


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with tf.device('/CPU:0'):
        loaded=keras.models.load_model(a.model,compile=False);restored=build_sr()
        tf.train.Checkpoint(model=restored).restore(str(a.checkpoint)).expect_partial().assert_existing_objects_matched()
        data=np.random.default_rng(8002).random((1,128,128,3),dtype=np.float32)
        a1=loaded(data,training=False).numpy();a2=loaded(data,training=False).numpy();b=restored(data,training=False).numpy()
        np.testing.assert_array_equal(a1,a2);np.testing.assert_array_equal(a1,b)
        times=[]
        for _ in range(20):
            start=time.perf_counter();loaded(data,training=False).numpy();times.append(time.perf_counter()-start)
    out={'sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'shape':list(a1.shape),'exact_repeat':True,
         'checkpoint_vs_keras_exact':True,'parameters':loaded.count_params(),'cpu_mean_seconds':float(np.mean(times)),
         'cpu_p95_seconds':float(np.percentile(times,95))}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2));print(json.dumps(out))


if __name__=='__main__':main()
