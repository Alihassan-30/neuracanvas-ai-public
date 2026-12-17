"""Measure matched-seed changes from the dog epoch-20 source."""
import json
import keras
import numpy as np
from ml.gan.contract import ROOT


def main():
    seeds=list(range(42,58))+list(range(88000,88016));z=np.stack([np.random.default_rng(s).standard_normal(128,dtype=np.float32) for s in seeds]);y=np.ones((len(seeds),1),dtype=np.int32)
    source=ROOT/'artifacts/checkpoints/phase7-1-dog';out={}
    for kind in ('raw','ema'):
        base=keras.models.load_model(source/f'generator-{kind}-020.keras',compile=False)([z,y],training=False).numpy()
        for arm in ('control','reduced-g'):
            path=ROOT/f'artifacts/checkpoints/phase8-1-dog-{arm}/generator-{kind}-025.keras'
            candidate=keras.models.load_model(path,compile=False)([z,y],training=False).numpy()
            out[f'{kind}_{arm}']=float(np.mean(np.abs(candidate-base)))
    path=ROOT/'artifacts/metrics/phase8-1-comparison/change-from-source.json';path.write_text(json.dumps(out,indent=2));print(json.dumps(out))


if __name__=='__main__':main()
