"""Check research archive CPU loading and seeded PNG inference for every class."""
import json
import time
from io import BytesIO
from PIL import Image
from backend.app.inference.gan.runtime import Generator
from ml.datasets.flowers import CLASSES
from ml.gan.contract import ROOT


def main():
    path=ROOT/'artifacts/checkpoints/phase6-flowers/generator-ema-005.keras'
    start=time.perf_counter();model=Generator(path,'cpu');load=time.perf_counter()-start
    times={}
    for name in CLASSES:
        start=time.perf_counter();png=model.generate_png(name,42);times[name]=time.perf_counter()-start
        assert png==model.generate_png(name,42)
        with Image.open(BytesIO(png)) as im:assert im.size==(128,128) and im.mode=='RGB'
    result={'sha256':model.sha256,'load_seconds':load,'first_inference_seconds':times,'device':'CPU','status':'research only; not viable'}
    (ROOT/'artifacts/metrics/phase6-flowers-cpu.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
