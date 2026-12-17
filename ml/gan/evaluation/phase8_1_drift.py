"""Measure matched-seed changes between saved raw and EMA dog checkpoints."""
import json
import keras
import numpy as np
from ml.gan.contract import ROOT


def main():
    run=ROOT/'artifacts/checkpoints/phase7-1-dog';noise=np.random.default_rng(88105).standard_normal((32,128),dtype=np.float32)
    labels=np.ones((32,1),dtype=np.int32);report={}
    for kind in ('raw','ema'):
        outputs=[]
        for epoch in (15,20,25):
            model=keras.models.load_model(run/f'generator-{kind}-{epoch:03}.keras',compile=False)
            outputs.append(model([noise,labels],training=False).numpy())
        report[kind]={'mean_abs_15_to_20':float(np.mean(np.abs(outputs[1]-outputs[0]))),
                      'mean_abs_20_to_25':float(np.mean(np.abs(outputs[2]-outputs[1])))}
    out=ROOT/'artifacts/metrics/phase8-1-audit';out.mkdir(parents=True,exist_ok=True)
    (out/'dog-drift.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))


if __name__=='__main__':main()
