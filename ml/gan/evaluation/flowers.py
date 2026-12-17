"""Flowers MobileNet feature evaluation against tuning or held-out manifests."""
import argparse
import json
import hashlib
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from PIL import Image,ImageDraw
from ml.datasets.flowers import CLASSES
from ml.gan.contract import ROOT
from ml.gan.evaluation.phase3 import features, generate, kernel_distance
from ml.gan.evaluation.phase3_neighbors import extractor_fingerprint, training_features


def unit(x):return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--manifest',type=Path,default=ROOT/'data/processed/flowers/manifest.json');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=('tuning','heldout'),default='tuning');p.add_argument('--count',type=int,default=512);p.add_argument('--seed',type=int,default=6061)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    gpu=tf.config.list_physical_devices('GPU')
    if gpu:tf.config.experimental.set_memory_growth(gpu[0],True)
    manifest=json.loads(args.manifest.read_text()); rows=manifest['manifest'][args.split]
    extractor=keras.applications.MobileNetV2(input_shape=(96,96,3),include_top=False,pooling='avg',weights='imagenet')
    extractor_hash=extractor_fingerprint(extractor)
    references=[]
    for category in CLASSES:
        real=[x for x in rows if x['category']==category]; chunks=[]
        for start in range(0,len(real),16):
            images=[]
            for item in real[start:start+16]:
                image=tf.io.decode_jpeg(tf.io.read_file(str(args.data/item['path'])),channels=3)
                images.append(tf.image.resize(image,(128,128),antialias=True)/127.5-1)
            chunks.append(features(extractor,tf.stack(images)))
        references.append(np.concatenate(chunks))
    all_ref=unit(np.concatenate(references));labels=np.concatenate([np.full(len(x),i) for i,x in enumerate(references)])
    sim=all_ref@all_ref.T;np.fill_diagonal(sim,-np.inf);predicted=labels[sim.argmax(axis=1)]
    proxy_validation={name:float(np.mean(predicted[labels==i]==i)) for i,name in enumerate(CLASSES)}
    model=keras.models.load_model(args.model,compile=False);noise=np.random.default_rng(args.seed).standard_normal((args.count,128),dtype=np.float32)
    report={'sha256':hashlib.sha256(args.model.read_bytes()).hexdigest(),'split':args.split,'seed':args.seed,'generated_per_class':args.count,'real_counts':{name:len(references[i]) for i,name in enumerate(CLASSES)},'proxy_leave_one_out':proxy_validation,'classes':{}}
    grid=Image.new('RGB',(8*128,5*(4*128+22)),'white');draw=ImageDraw.Draw(grid)
    for label,name in enumerate(CLASSES):
        images=generate(model,noise,label);folder=args.output/name;folder.mkdir(exist_ok=True)
        for i,img in enumerate(images):
            Image.fromarray(np.rint((img+1)*127.5).clip(0,255).astype(np.uint8)).save(folder/f'{i:03}.png')
        encoded=np.concatenate([features(extractor,images[i:i+32]) for i in range(0,len(images),32)]);normalized=unit(encoded);similarity=normalized@normalized.T
        proxy=labels[(normalized@all_ref.T).argmax(axis=1)]
        training=[x for x in manifest['manifest']['train'] if x['category']==name]
        cache=ROOT/'artifacts/metrics'/f'phase6-training-{name}-v2.npz'
        def extract_training(feature_model, paths):
            train_chunks=[]
            for start in range(0,len(paths),16):
                batch=[]
                for path in paths[start:start+16]:
                    im=tf.io.decode_jpeg(tf.io.read_file(str(path)),channels=3)
                    batch.append(tf.image.resize(im,(128,128),antialias=True)/127.5-1)
                train_chunks.append(features(feature_model,tf.stack(batch)))
            return np.concatenate(train_chunks)
        training_root=args.data.resolve()
        paths=[training_root/item['path'] for item in training]
        train_features=training_features(extractor,paths,cache,training_root,'flowers-128-raw',extractor_hash,feature_fn=extract_training,normalize=False)
        nearest=(normalized[:32]@unit(train_features).T).max(axis=1)
        entry={'kid':kernel_distance(references[label],encoded),'mean_pairwise_cosine':float(similarity[np.triu_indices(args.count,1)].mean()),'category_proxy_agreement':int((proxy==label).sum()),'nearest_training_cosine_32_max':float(nearest.max())}
        report['classes'][name]=entry;print(name,json.dumps(entry),flush=True)
        top=label*(4*128+22);draw.text((4,top+3),name,fill='black')
        for i in range(32):
            with Image.open(folder/f'{i:03}.png') as im:grid.paste(im,(i%8*128,top+22+i//8*128))
    report['mean_kid']=float(np.mean([v['kid'] for v in report['classes'].values()]))
    (args.output/'metrics.json').write_text(json.dumps(report,indent=2));grid.save(args.output/'grid.png')

if __name__=='__main__':main()
