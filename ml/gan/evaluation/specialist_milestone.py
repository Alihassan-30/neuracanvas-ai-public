"""Matched specialist metrics with cached, fingerprinted AFHQ validation features."""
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


def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def main():
    p=argparse.ArgumentParser();p.add_argument('--category',choices=CLASSES,required=True)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=77101);p.add_argument('--count',type=int,default=128)
    args=p.parse_args()
    if args.count<32:p.error('at least 32 samples required')
    gpu=tf.config.list_physical_devices('GPU')
    if gpu:tf.config.experimental.set_memory_growth(gpu[0],True)
    weights=Path.home()/'.keras/models/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5'
    if not weights.is_file():raise FileNotFoundError('Local MobileNetV2 weights required; no download')
    extractor=keras.applications.MobileNetV2(input_shape=(96,96,3),include_top=False,pooling='avg',weights=str(weights))
    weight_hash=hashlib.sha256(weights.read_bytes()).hexdigest()
    extractor_hash=extractor_fingerprint(extractor)
    references=[]
    for category in CLASSES:
        paths=sorted((ROOT/'data/raw/afhq/val'/category).glob('*.jpg'))
        if len(paths)!=500:raise ValueError('expected 500 validation images per category')
        cache=ROOT/f'artifacts/metrics/phase7-1-reference-{category}-v2.npz'
        ref=training_features(extractor,paths,cache,ROOT,'highres-validation-raw',extractor_hash,feature_fn=real_features,normalize=False)
        references.append(ref)
    label=CLASSES.index(args.category);ref=unit(np.concatenate(references));ref_labels=np.repeat(np.arange(3),500)
    noise=np.random.default_rng(args.seed).standard_normal((args.count,128),dtype=np.float32)
    model=keras.models.load_model(args.model,compile=False);start=time.perf_counter()
    images=generate(model,noise,label);elapsed=time.perf_counter()-start
    encoded=np.concatenate([features(extractor,images[i:i+32]) for i in range(0,len(images),32)])
    normalized=unit(encoded);sim=normalized@normalized.T
    proxy=ref_labels[(normalized@ref.T).argmax(axis=1)]
    training_paths=sorted(p for p in (ROOT/'data/raw/afhq/train'/args.category).glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    training_cache=ROOT/f'artifacts/checkpoints/full-baseline/phase3-evaluation/training-highres-{args.category}-v2.npz'
    training=training_features(extractor,training_paths,training_cache,ROOT,'highres',extractor_hash)
    nearest=(normalized[:32]@training.T).max(axis=1)
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    grid=Image.new('RGB',(8*128,4*128+22),'white');draw=ImageDraw.Draw(grid);draw.text((4,3),args.category,fill='black')
    for i,img in enumerate(images[:32]):
        im=Image.fromarray(np.rint((img+1)*127.5).clip(0,255).astype(np.uint8),'RGB')
        im.save(out/f'{i:03}.png');grid.paste(im,(i%8*128,22+i//8*128))
    grid.save(out/'grid.png')
    result={'category':args.category,'class_id':label,'seed':args.seed,'count':args.count,
            'sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),'kid':kernel_distance(references[label],encoded),
            'mean_pairwise_cosine':float(sim[np.triu_indices(args.count,1)].mean()),
            'category_proxy_agreement':int((proxy==label).sum()),'nearest_training_max_cosine_32':float(nearest.max()),
            'generation_seconds':elapsed,'extractor_sha256':weight_hash}
    (out/'metrics.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
