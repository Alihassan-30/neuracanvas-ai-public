"""Create native-size, seed-matched blinded specialist comparison grids."""
import argparse
import json
from pathlib import Path
import keras
import numpy as np
from PIL import Image, ImageDraw
from ml.gan.contract import ROOT, CLASSES


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--category',choices=CLASSES,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epochs',type=int,nargs='*',default=[10,15,20,25])
    p.add_argument('--seed',type=int,default=77101)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    models={'shared-50':ROOT/'artifacts/checkpoints/highres-r1/generator-ema-050.keras',
            'shared-60':ROOT/'artifacts/checkpoints/highres-r1/generator-ema-060.keras',
            'specialist-05':ROOT/f'artifacts/checkpoints/phase5-5-{args.category}/generator-ema-005.keras'}
    for epoch in args.epochs:
        path=args.run/f'generator-ema-{epoch:03}.keras'
        if path.exists():models[f'specialist-{epoch:02}']=path
    names=list(models);np.random.default_rng(7201+CLASSES.index(args.category)).shuffle(names)
    noise=np.random.default_rng(args.seed).standard_normal((32,128),dtype=np.float32)
    labels=np.full((32,1),CLASSES.index(args.category),np.int32)
    grid=Image.new('RGB',(8*128,len(names)*(4*128+24)),'white');draw=ImageDraw.Draw(grid)
    key={}
    for row,name in enumerate(names):
        code=chr(65+row);path=models[name]
        model=keras.models.load_model(path,compile=False)
        images=model([noise,labels],training=False).numpy()
        pixels=np.rint((images+1)*127.5).clip(0,255).astype(np.uint8)
        folder=args.output/code;folder.mkdir(exist_ok=True)
        top=row*(4*128+24);draw.text((4,top+4),code,fill='black')
        for i,pixel in enumerate(pixels):
            im=Image.fromarray(pixel,'RGB');im.save(folder/f'{i:03}.png');grid.paste(im,(i%8*128,top+24+i//8*128))
        import hashlib
        key[code]={'model':name,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        print(code,name,flush=True)
    grid.save(args.output/'blinded.png')
    (args.output/'answer-key.json').write_text(json.dumps({'seed':args.seed,'category':args.category,'models':key},indent=2))


if __name__=='__main__':main()
