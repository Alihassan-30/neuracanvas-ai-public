"""Evaluate a single-category specialist against its shared source checkpoint."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw
from ml.gan.contract import ROOT, CLASSES
from ml.gan.evaluation.highres_compare import real_features
from ml.gan.evaluation.phase3 import features, generate, kernel_distance
from ml.gan.evaluation.phase3_neighbors import extractor_fingerprint, training_features


def unit(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def main():
    p=argparse.ArgumentParser();p.add_argument('--category',choices=CLASSES,required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--epoch',type=int,default=5);p.add_argument('--count',type=int,default=512);p.add_argument('--seed',type=int,default=55672)
    args=p.parse_args(); label=CLASSES.index(args.category);args.output.mkdir(parents=True,exist_ok=True)
    gpu=tf.config.list_physical_devices('GPU')
    if gpu: tf.config.experimental.set_memory_growth(gpu[0],True)
    extractor=keras.applications.MobileNetV2(input_shape=(96,96,3),include_top=False,pooling='avg',weights='imagenet')
    ref=[]
    for cat in CLASSES:
        paths=sorted((ROOT/'data/raw/afhq/val'/cat).glob('*.jpg'))
        if len(paths)!=500: raise ValueError('expected 500 held-out images per category')
        ref.append(real_features(extractor,paths))
    all_ref=unit(np.concatenate(ref)); labels=np.repeat(np.arange(3),500)
    noise=np.random.default_rng(args.seed).standard_normal((args.count,128),dtype=np.float32)
    paths={'shared':ROOT/'artifacts/checkpoints/highres-r1/generator-ema-050.keras','specialist':args.run/f'generator-ema-{args.epoch:03}.keras','raw':args.run/f'generator-raw-{args.epoch:03}.keras'}
    training_paths=sorted(p for p in (ROOT/'data/raw/afhq/train'/args.category).glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    cache=ROOT/f'artifacts/checkpoints/full-baseline/phase3-evaluation/training-highres-{args.category}-v2.npz'
    training=training_features(extractor,training_paths,cache,ROOT,'highres',extractor_fingerprint(extractor))
    result={'category':args.category,'class_id':label,'seed':args.seed,'count':args.count,'models':{}}
    generated={}
    for name,path in paths.items():
        model=keras.models.load_model(path,compile=False);start=time.perf_counter()
        images=generate(model,noise,label); seconds=time.perf_counter()-start
        folder=args.output/name;folder.mkdir(exist_ok=True)
        for i,img in enumerate(images):
            pixels=np.rint((img+1)*127.5).clip(0,255).astype(np.uint8)
            Image.fromarray(pixels).save(folder/f'{i:03}.png')
        encoded=np.concatenate([features(extractor,images[i:i+32]) for i in range(0,len(images),32)])
        norm=unit(encoded); similarity=norm@norm.T
        proxy=labels[(norm@all_ref.T).argmax(axis=1)]
        nearest=(norm[:32]@training.T).max(axis=1)
        entry={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'kid':kernel_distance(ref[label],encoded),
               'mean_pairwise_cosine':float(similarity[np.triu_indices(args.count,1)].mean()),
               'category_agreement':int((proxy==label).sum()),'nearest_training_max_cosine_32':float(nearest.max()),
               'generation_seconds':seconds}
        if args.count >= 128:
            sampler=np.random.default_rng(5517)
            subsets=[kernel_distance(ref[label][sampler.choice(500,128,replace=False)],encoded[sampler.choice(args.count,128,replace=False)]) for _ in range(100)]
            entry['kid_subset_percentiles']=np.percentile(subsets,(2.5,97.5)).tolist()
        result['models'][name]=entry;generated[name]=folder
        print(name,json.dumps(entry),flush=True)
    grid=Image.new('RGB',(8*128,3*(4*128+22)),'white');draw=ImageDraw.Draw(grid)
    for row,name in enumerate(('shared','specialist','raw')):
        top=row*(4*128+22);draw.text((4,top+3),name,fill='black')
        for i in range(32):
            with Image.open(generated[name]/f'{i:03}.png') as im: grid.paste(im,(i%8*128,top+22+i//8*128))
    grid.save(args.output/'comparison.png');(args.output/'metrics.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__': main()
