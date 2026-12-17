"""Create a matched-seed blinded baseline/control/intervention comparison."""
import json
import hashlib
import keras
import numpy as np
from PIL import Image,ImageDraw
from ml.gan.contract import ROOT


def main():
    paths={'phase7-dog-20':ROOT/'artifacts/checkpoints/phase7-1-dog/generator-ema-020.keras',
           'control-dog-25':ROOT/'artifacts/checkpoints/phase8-1-dog-control/generator-ema-025.keras',
           'reduced-g-dog-25':ROOT/'artifacts/checkpoints/phase8-1-dog-reduced-g/generator-ema-025.keras'}
    seeds=list(range(42,58))+list(range(88000,88016));noise=np.stack([np.random.default_rng(s).standard_normal(128,dtype=np.float32) for s in seeds])
    labels=np.ones((len(seeds),1),np.int32);names=list(paths);np.random.default_rng(88106).shuffle(names)
    out=ROOT/'artifacts/metrics/phase8-1-comparison';out.mkdir(parents=True,exist_ok=True)
    grid=Image.new('RGB',(8*128,3*(4*128+22)),'white');draw=ImageDraw.Draw(grid);key={}
    for row,name in enumerate(names):
        code=chr(65+row);model=keras.models.load_model(paths[name],compile=False)
        imgs=np.rint((model([noise,labels],training=False).numpy()+1)*127.5).clip(0,255).astype(np.uint8)
        folder=out/code;folder.mkdir(exist_ok=True);top=row*(4*128+22);draw.text((3,top+3),code,fill='black')
        for i,img in enumerate(imgs):
            im=Image.fromarray(img,'RGB');im.save(folder/f'{seeds[i]}.png');grid.paste(im,(i%8*128,top+22+i//8*128))
        key[code]={'model':name,'sha256':hashlib.sha256(paths[name].read_bytes()).hexdigest()}
    grid.save(out/'blind-grid.png');(out/'answer-key.json').write_text(json.dumps({'seeds':seeds,'models':key},indent=2))
    print('Blinded grid:',out/'blind-grid.png')


if __name__=='__main__':main()
