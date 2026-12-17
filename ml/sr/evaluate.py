"""Evaluate SR reconstructions and matched GAN outputs without reference claims."""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from PIL import Image,ImageDraw
from ml.gan.contract import ROOT,CLASSES
from ml.sr.data import paired


def png(x):return Image.fromarray(np.rint(np.clip(x,0,1)*255).astype(np.uint8),'RGB')


def peak_process_mib():
    if platform.system()!='Windows':return None
    import ctypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(name,ctypes.c_size_t) for name in
                  ('peak','current','paged_peak','paged','nonpaged_peak','nonpaged','pagefile','pagefile_peak')]
    stats=Counters();stats.cb=ctypes.sizeof(stats)
    current=ctypes.windll.kernel32.GetCurrentProcess;current.restype=ctypes.c_void_p
    memory=ctypes.windll.psapi.GetProcessMemoryInfo
    memory.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong];memory.restype=ctypes.c_int
    if not memory(current(),ctypes.byref(stats),stats.cb):return None
    return stats.peak/1048576


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'artifacts/metrics/phase8-sr')
    p.add_argument('--manifest',type=Path,default=ROOT/'data/processed/sr/manifest.json')
    p.add_argument('--split',choices=('tuning','evaluation'),default='evaluation');p.add_argument('--max-per-class',type=int);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);manifest=json.loads(a.manifest.read_text(encoding='utf-8'))
    model=keras.models.load_model(a.model,compile=False)
    if model.input_shape!=(None,128,128,3) or model.output_shape!=(None,256,256,3):raise ValueError('unexpected SR model shape')
    report={'sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),'parameters':model.count_params(),'split':a.split,
            'prior_use':'AFHQ validation photos were used in prior GAN evaluations','range':[0,1],'classes':{},'gan':{}}
    probe=np.random.default_rng(8002).random((1,128,128,3),dtype=np.float32)
    first=model(probe,training=False).numpy();second=model(probe,training=False).numpy()
    if not np.array_equal(first,second):raise ValueError('CPU repeatability check failed')
    report['same_process_repeat_exact']=True
    # These timings are single-image eager calls; include framework overhead but exclude file IO.
    for category in CLASSES:
        rows=[x for x in manifest['validation'] if x['split']==a.split and x['category']==category]
        if a.max_per_class is not None:
            if a.max_per_class<1:raise ValueError('max-per-class must be positive')
            rows=rows[:a.max_per_class]
        sums={'bicubic':np.zeros(3),'cnn':np.zeros(3)};timing={'bicubic':0.,'cnn':0.};paired_deltas=[]
        example=None
        for index,row in enumerate(rows):
            low,high=paired(str(ROOT/row['path']));low=low[None,...];target=high[None,...]
            start=time.perf_counter();bicubic=tf.clip_by_value(tf.image.resize(low,(256,256),method='bicubic'),0.,1.);timing['bicubic']+=time.perf_counter()-start
            start=time.perf_counter();enhanced=model(low,training=False);enhanced.numpy();timing['cnn']+=time.perf_counter()-start
            current={}
            for name,image in (('bicubic',bicubic),('cnn',enhanced)):
                values=[tf.image.psnr(target,image,max_val=1.)[0],tf.image.ssim(target,image,max_val=1.)[0],tf.reduce_mean(tf.abs(target-image))]
                current[name]=np.array([float(x) for x in values]);sums[name]+=current[name]
            paired_deltas.append(current['cnn']-current['bicubic'])
            if index==0:example=(low.numpy()[0],bicubic.numpy()[0],enhanced.numpy()[0],high.numpy())
        report['classes'][category]={name:dict(zip(('psnr_db','ssim','mae'),(sums[name]/len(rows)).tolist()))|{'seconds_per_image':timing[name]/len(rows)} for name in sums}
        report['classes'][category]['count']=len(rows)
        delta=np.stack(paired_deltas)
        report['classes'][category]['paired']={'mean_psnr_delta_db':float(delta[:,0].mean()),'mean_ssim_delta':float(delta[:,1].mean()),
                                              'mean_mae_delta':float(delta[:,2].mean()),'psnr_improved_count':int((delta[:,0]>0).sum()),
                                              'mae_improved_count':int((delta[:,2]<0).sum()),'psnr_delta_p05_p95':np.percentile(delta[:,0],[5,95]).tolist()}
        low,bic,enh,high=example;grid=Image.new('RGB',(896,278),'white');draw=ImageDraw.Draw(grid)
        for title,offset in [('native 128',0),('bicubic 256',128),('CNN 256',384),('reference 256',640)]:draw.text((offset+3,3),title,fill='black')
        for x,offset in ((low,0),(bic,128),(enh,384),(high,640)):grid.paste(png(x),(offset,22))
        grid.save(a.output/f'{category}-photo-example.png')
        print(category,json.dumps(report['classes'][category]),flush=True)
    models={'cat':ROOT/'artifacts/checkpoints/phase7-1-cat/generator-ema-025.keras',
            'dog':ROOT/'artifacts/checkpoints/phase7-1-dog/generator-ema-020.keras',
            'wild':ROOT/'artifacts/checkpoints/phase7-1-wild/generator-ema-015.keras'}
    for category,path in models.items():
        generator=keras.models.load_model(path,compile=False);label=CLASSES.index(category);folder=a.output/category;folder.mkdir(exist_ok=True)
        grid=Image.new('RGB',(4*640,4*280),'white');draw=ImageDraw.Draw(grid);differences=[];bicubic_differences=[];changes=[];edge_bic=[];edge_cnn=[]
        for i,seed in enumerate(range(42,58)):
            noise=np.random.default_rng(seed).standard_normal((1,128),dtype=np.float32);labels=np.array([[label]],dtype=np.int32)
            native=generator([noise,labels],training=False).numpy()[0]
            native_u8=np.rint((native+1)*127.5).clip(0,255).astype(np.uint8);low=tf.convert_to_tensor(native_u8[None,...],tf.float32)/255.
            bic=tf.clip_by_value(tf.image.resize(low,(256,256),method='bicubic'),0.,1.).numpy()[0]
            enhanced=model(low,training=False).numpy()[0]
            diff=float(tf.reduce_mean(tf.abs(tf.image.resize(enhanced[None,...],(128,128),method='bicubic',antialias=True)-low)))
            differences.append(diff)
            bicubic_differences.append(float(tf.reduce_mean(tf.abs(tf.image.resize(bic[None,...],(128,128),method='bicubic',antialias=True)-low))))
            changes.append(float(np.mean(np.abs(enhanced-bic))))
            edge_bic.append(float(tf.reduce_mean(tf.abs(tf.image.sobel_edges(tf.convert_to_tensor(bic[None,...]))))))
            edge_cnn.append(float(tf.reduce_mean(tf.abs(tf.image.sobel_edges(tf.convert_to_tensor(enhanced[None,...]))))))
            x=(i%4)*640;y=(i//4)*280;draw.text((x+3,y+3),f'seed {seed}: native / bicubic / CNN',fill='black')
            for name,image,offset in (('native',native_u8/255.,0),('bicubic',bic,128),('cnn',enhanced,384)):
                im=png(image);im.save(folder/f'{seed}-{name}.png');grid.paste(im,(x+offset,y+22))
        grid.save(a.output/f'{category}-gan-grid.png')
        report['gan'][category]={'generator_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'seeds':list(range(42,58)),
                                 'mean_downsample_mae':float(np.mean(differences)),'per_seed_downsample_mae':differences,
                                 'bicubic_mean_downsample_mae':float(np.mean(bicubic_differences)),
                                 'mean_absolute_change_from_bicubic':float(np.mean(changes)),'per_seed_change_from_bicubic':changes,
                                 'mean_sobel_abs_bicubic':float(np.mean(edge_bic)),'mean_sobel_abs_cnn':float(np.mean(edge_cnn))}
    report['process_peak_working_set_mib']=peak_process_mib()
    (a.output/'metrics.json').write_text(json.dumps(report,indent=2));print('saved',a.output,flush=True)


if __name__=='__main__':main()
