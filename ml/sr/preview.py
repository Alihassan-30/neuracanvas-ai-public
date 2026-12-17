"""Save unmodified low/high training pairs before training."""
import json
import numpy as np
import tensorflow as tf
from PIL import Image,ImageDraw
from ml.gan.contract import ROOT,CLASSES
from ml.sr.data import paired


def main():
    manifest=json.loads((ROOT/'data/processed/sr/manifest.json').read_text(encoding='utf-8'))
    grid=Image.new('RGB',(3*384,3*284),'white');draw=ImageDraw.Draw(grid)
    for row,category in enumerate(CLASSES):
        chosen=[x for x in manifest['train'] if x['category']==category][:3]
        for col,item in enumerate(chosen):
            low,high=paired(str(ROOT/item['path']));x=col*384;y=row*284
            draw.text((x+4,y+3),f'{category}: native LR 128 / HR 256',fill='black')
            for im,dx in ((low,0),(high,128)):
                pixels=np.rint(im.numpy()*255).clip(0,255).astype(np.uint8);grid.paste(Image.fromarray(pixels),(x+dx,y+24))
    out=ROOT/'artifacts/generated/phase8-sr';out.mkdir(parents=True,exist_ok=True);grid.save(out/'training-pairs.png');print(out/'training-pairs.png')


if __name__=='__main__':main()
