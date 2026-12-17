"""Create deterministic AFHQ SR splits and paired preprocessing."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from ml.gan.contract import ROOT, CLASSES


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_manifest():
    root=ROOT/'data/raw/afhq'
    validation=[]
    for category in CLASSES:
        files=sorted((root/'val'/category).glob('*.jpg'))
        if len(files)!=500:raise ValueError(f'Expected 500 validation images in {category}')
        for p in files:
            digest=checksum(p)
            validation.append({'path':p.relative_to(ROOT).as_posix(),'category':category,'sha256':digest,
                               'split':'tuning' if int(digest[:8],16)%2==0 else 'evaluation'})
    val_hashes={x['sha256'] for x in validation};train=[];overlap=[]
    for category in CLASSES:
        files=sorted((root/'train'/category).glob('*.jpg'))
        if not files:raise ValueError(f'Missing training images: {category}')
        for p in files:
            rel=p.relative_to(ROOT).as_posix()
            if checksum(p) in val_hashes:overlap.append(rel)
            else:train.append({'path':rel,'category':category})
    if not all(any(x['category']==c and x['split']==s for x in validation) for c in CLASSES for s in ('tuning','evaluation')):
        raise ValueError('Missing category in validation split')
    counts={s:dict(Counter(x['category'] for x in validation if x['split']==s)) for s in ('tuning','evaluation')}
    return {'version':1,'split_rule':'first 32 bits of image SHA-256 modulo 2; exact duplicate groups stay together',
            'prior_gan_validation_exposure':True,'classes':list(CLASSES),'validation_counts':counts,
            'train_counts':dict(Counter(x['category'] for x in train)),
            'validation_duplicate_files':len(validation)-len(val_hashes),'excluded_train_validation_exact_duplicates':overlap,
            'train':train,'validation':validation}


def paired(path, augment_seed=None):
    import tensorflow as tf
    image=tf.io.decode_jpeg(tf.io.read_file(path),channels=3)
    shape=tf.shape(image);side=tf.minimum(shape[0],shape[1])
    image=tf.image.crop_to_bounding_box(image,(shape[0]-side)//2,(shape[1]-side)//2,side,side)
    high=tf.image.resize(image,(256,256),method='bicubic',antialias=True)
    high=tf.clip_by_value(high/255.,0.,1.)
    if augment_seed is not None:high=tf.image.stateless_random_flip_left_right(high,augment_seed)
    low=tf.clip_by_value(tf.image.resize(high,(128,128),method='bicubic',antialias=True),0.,1.)
    return low,high


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'data/processed/sr/manifest.json')
    args=parser.parse_args();result=make_manifest();args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():raise FileExistsError('Manifest already exists; preserve prior experiment')
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('train','validation')},indent=2))


if __name__=='__main__':main()
