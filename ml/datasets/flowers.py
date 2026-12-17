"""Audit original flowers and create duplicate-safe deterministic split manifests."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ml.gan.contract import ROOT

CLASSES=('roses','daisy','dandelion','sunflowers','tulips')


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'data/processed/flowers');p.add_argument('--seed',type=int,default=6060)
    args=p.parse_args(); source=args.data.resolve();out=args.output
    if not (source/'LICENSE.txt').is_file(): raise FileNotFoundError('Original LICENSE.txt is required')
    if (out/'manifest.json').exists(): raise FileExistsError('Existing manifest will not be overwritten')
    groups=defaultdict(list);dims=Counter();modes=Counter();counts={};broken=[]
    for category in CLASSES:
        files=sorted((source/category).glob('*.jpg'));counts[category]=len(files)
        if not files: raise ValueError(f'missing {category}')
        for file in files:
            try:
                with Image.open(file) as im: dims[str(im.size)]+=1;modes[im.mode]+=1;im.convert('RGB').load()
                digest=hashlib.sha256(file.read_bytes()).hexdigest();groups[digest].append((category,file.relative_to(source).as_posix()))
            except (OSError,ValueError) as exc: broken.append([str(file),str(exc)])
    if broken: raise ValueError(f'Undecodable images: {broken}')
    cross=[g for g in groups.values() if len({c for c,_ in g})>1]
    rng=np.random.default_rng(args.seed); manifest={k:[] for k in ('train','tuning','heldout')}
    subset=list(groups.items()); order=rng.permutation(len(subset))
    fractions={'train':0.8,'tuning':0.1,'heldout':0.1}
    n={s:Counter() for s in fractions}
    for ix in order:
        digest,members=subset[ix]
        split=max(fractions,key=lambda s:sum((counts[c]*fractions[s]-n[s][c])/(counts[c]*fractions[s]) for c,_ in members))
        for category,relative in members:
            manifest[split].append({'path':relative,'category':category,'label':CLASSES.index(category),'sha256':digest})
            n[split][category]+=1
    out.mkdir(parents=True,exist_ok=True)
    report={'source':str(source),'seed':args.seed,'classes':list(CLASSES),'original_counts':counts,'modes':dict(modes),'dimensions':dict(dims),'exact_duplicate_groups':sum(len(x)>1 for x in groups.values()),'cross_category_duplicates':cross,'split_counts':{s:dict(Counter(x['category'] for x in rows)) for s,rows in manifest.items()},'manifest':manifest}
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    sample=Image.new('RGB',(5*128,3*150),'white');draw=ImageDraw.Draw(sample)
    for col,category in enumerate(CLASSES):
        paths=[x for x in manifest['train'] if x['category']==category][:3]
        for row,item in enumerate(paths):
            with Image.open(source/item['path']) as im:
                im=ImageOps.exif_transpose(im).convert('RGB').resize((128,128),Image.Resampling.LANCZOS)
                sample.paste(im,(col*128,row*150+22));draw.text((col*128+2,row*150+3),category,fill='black')
    sample.save(out/'representative.png')
    print(json.dumps({k:v for k,v in report.items() if k not in ('manifest','dimensions')},indent=2),flush=True)

if __name__=='__main__': main()
