"""Fine-tune one AFHQ category from the complete epoch-50 R1 checkpoint."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import keras
import numpy as np
import tensorflow as tf
from PIL import Image
from ml.gan.contract import CLASSES, LATENT_DIM, ROOT
from ml.gan.models.highres import build_generator, build_discriminator
from ml.gan.training.diffaugment import augment


def main():
    p=argparse.ArgumentParser(); p.add_argument('--category',choices=CLASSES,required=True)
    p.add_argument('--run',type=Path,required=True); p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--resume',action='store_true'); p.add_argument('--benchmark-steps',type=int,default=0)
    p.add_argument('--continue-from',type=Path,help='Complete epoch-five specialist checkpoint, restored into an isolated run')
    args=p.parse_args(); label=CLASSES.index(args.category)
    devices=tf.config.list_physical_devices('GPU')
    if not devices: raise RuntimeError('WSL2 CUDA GPU required')
    tf.config.experimental.set_memory_growth(devices[0],True); keras.utils.set_random_seed(49)
    files=sorted((ROOT/'data/raw/afhq/train'/args.category).glob('*.jpg'))
    if not files: raise ValueError('category dataset missing')
    args.run.mkdir(parents=True,exist_ok=True)
    config={'category':args.category,'class_id':label,'classes':list(CLASSES),'source':'highres-r1/state/ckpt-50',
            'batch_size':16,'learning_rate':0.0002,'r1_gamma':10,'r1_every':16,'ema_decay':0.999,'seed':49,'training_images':len(files)}
    if args.continue_from:
        original=args.continue_from.parent.parent
        if json.loads((original/'config.json').read_text())!=config: raise ValueError('source specialist config mismatch')
        manifest='\n'.join(str(x.relative_to(ROOT)) for x in files)+'\n'
        if (original/'manifest.txt').read_text()!=manifest: raise ValueError('source specialist manifest differs from dataset')
        config['continuation_checkpoint']=str(args.continue_from.resolve())
        config['manifest_sha256']=hashlib.sha256(manifest.encode()).hexdigest()
    config_path=args.run/'config.json'
    g,e,d=build_generator(),build_generator(),build_discriminator()
    go=keras.optimizers.Adam(0.0002,beta_1=0.5,beta_2=0.999); do=keras.optimizers.Adam(0.0002,beta_1=0.5,beta_2=0.999)
    go.build(g.trainable_variables); do.build(d.trainable_variables)
    epoch=tf.Variable(0,dtype=tf.int64,trainable=False); rng=tf.random.Generator.from_seed(49)
    ckpt=tf.train.Checkpoint(generator=g,ema=e,discriminator=d,g_optimizer=go,d_optimizer=do,epoch=epoch,rng=rng)
    manager=tf.train.CheckpointManager(ckpt,str(args.run/'state'),max_to_keep=None)
    if args.resume:
        if not manager.latest_checkpoint or not config_path.exists() or json.loads(config_path.read_text())!=config: raise ValueError('missing or mismatched specialist checkpoint')
        ckpt.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    else:
        if config_path.exists(): raise FileExistsError('run already exists')
        source=args.continue_from or ROOT/'artifacts/checkpoints/highres-r1/state/ckpt-50'
        ckpt.restore(str(source)).assert_existing_objects_matched()
        if int(epoch.numpy())!=(5 if args.continue_from else 50): raise ValueError('unexpected source epoch')
        if not args.continue_from: epoch.assign(0)
        config_path.write_text(json.dumps(config,indent=2))
        (args.run/'manifest.txt').write_text('\n'.join(str(x.relative_to(ROOT)) for x in files)+'\n')
    @tf.function(reduce_retracing=True)
    def step(real,labels):
        noise=rng.normal((tf.shape(labels)[0],LATENT_DIM))
        with tf.GradientTape() as gt,tf.GradientTape() as dt:
            fake=g([noise,labels],training=True); real_aug=augment(real,rng)
            rs=d([real_aug,labels],training=True); fs=d([augment(fake,rng),labels],training=True)
            gl=tf.reduce_mean(tf.nn.softplus(-fs)); dl=tf.reduce_mean(tf.nn.softplus(-rs)+tf.nn.softplus(fs))
            def r1():
                with tf.GradientTape() as tape:
                    tape.watch(real_aug); logits=tf.reduce_sum(d([real_aug,labels],training=True))
                return 80.*tf.reduce_mean(tf.reduce_sum(tf.square(tape.gradient(logits,real_aug)),axis=(1,2,3)))
            dl+=tf.cond(tf.equal(do.iterations%16,0),r1,lambda:tf.constant(0.))
        gg,dg=gt.gradient(gl,g.trainable_variables),dt.gradient(dl,d.trainable_variables)
        gn,dn=tf.linalg.global_norm(gg),tf.linalg.global_norm(dg)
        for value in (gl,dl,gn,dn,tf.reduce_mean(rs),tf.reduce_mean(fs)): tf.debugging.check_numerics(value,'specialist step')
        go.apply_gradients(zip(gg,g.trainable_variables));do.apply_gradients(zip(dg,d.trainable_variables))
        for avg,cur in zip(e.weights,g.weights): avg.assign(0.999*avg+0.001*cur)
        return gl,dl,gn,dn,tf.reduce_mean(rs),tf.reduce_mean(fs)
    if args.benchmark_steps:
        real=tf.random.stateless_uniform((16,128,128,3),[5,5],minval=-1,maxval=1); labels=tf.fill((16,1),label)
        for _ in range(3): step(real,labels)
        tf.config.experimental.reset_memory_stats('GPU:0'); start=time.monotonic()
        for _ in range(args.benchmark_steps): step(real,labels)
        elapsed=time.monotonic()-start
        print(json.dumps({'benchmark_images_per_second':args.benchmark_steps*16/elapsed,'peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576}),flush=True); return
    def decode(path):
        image=tf.io.decode_jpeg(tf.io.read_file(path),channels=3)
        image=tf.image.resize(image,(128,128),antialias=True)/127.5-1.
        return image,tf.constant([label],tf.int32)
    while int(epoch.numpy())<args.epochs:
        number=int(epoch.numpy())+1
        data=tf.data.Dataset.from_tensor_slices([str(f) for f in files]).shuffle(len(files),seed=49+number,reshuffle_each_iteration=False).map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)
        total=np.zeros(6); start=time.monotonic();tf.config.experimental.reset_memory_stats('GPU:0')
        for real,labels in data: total+=np.asarray([float(x) for x in step(real,labels)])*len(labels)
        elapsed=time.monotonic()-start;epoch.assign(number);manager.save(checkpoint_number=number)
        for kind,model in (('raw',g),('ema',e)):
            out=args.run/f'generator-{kind}-{number:03}.keras'
            metadata={'contract':{'version':2,'architecture':model.name,'classes':list(CLASSES),'supported_classes':[args.category],'latent_dim':128,'noise_distribution':'standard_normal','image_shape':[128,128,3],'color_mode':'RGB','resize':'bilinear_antialias','pixel_scale':127.5,'output_range':[-1,1]},'training':{'epoch':number,'source_epoch':50,'config':config,'weights':kind}}
            with TemporaryDirectory(dir=args.run) as tmp:
                staged=Path(tmp)/out.name;model.save(staged)
                with ZipFile(staged,'a') as archive: archive.writestr('assets/neuracanvas.json',json.dumps(metadata,indent=2))
                staged.replace(out)
            z=np.random.default_rng(49).standard_normal((16,128),dtype=np.float32); labels=np.full((16,1),label,dtype=np.int32)
            images=np.clip(np.rint((model([z,labels],training=False).numpy()+1)*127.5),0,255).astype(np.uint8)
            grid=np.concatenate([np.concatenate(images[i:i+4],axis=1) for i in (0,4,8,12)],axis=0)
            folder=args.run/'samples';folder.mkdir(exist_ok=True);Image.fromarray(grid).save(folder/f'{kind}-{number:03}.png')
        result=dict(zip(('g_loss','d_loss','g_grad','d_grad','real_logit','fake_logit'),(total/len(files)).tolist()))
        result.update({'category':args.category,'class_id':label,'epoch':number,'images':len(files),'optimizer_updates':int(go.iterations.numpy()),'seconds':elapsed,'images_per_second':len(files)/elapsed,'tf_peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576})
        (args.run/f'metrics-{number:03}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__': main()
