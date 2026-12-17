"""Controlled dog continuation: identical checkpoint, one generator LR change."""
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
from ml.gan.contract import ROOT, CLASSES, LATENT_DIM
from ml.gan.models.highres import build_generator, build_discriminator
from ml.gan.training.diffaugment import augment


def variable_digest(values):
    h=hashlib.sha256()
    for x in values:
        a=np.asarray(x.numpy());h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=('control','reduced-g'),required=True)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--seconds',type=int,default=1200);p.add_argument('--resume',action='store_true');p.add_argument('--initialize-only',action='store_true');a=p.parse_args()
    if a.epochs<21 or a.seconds<1:raise ValueError('invalid bounds')
    gpu=tf.config.list_physical_devices('GPU')
    if not gpu:raise RuntimeError('WSL2 CUDA GPU required')
    tf.config.experimental.set_memory_growth(gpu[0],True);keras.utils.set_random_seed(49)
    source=ROOT/'artifacts/checkpoints/phase7-1-dog';prefix=source/'state/ckpt-20'
    files=sorted((ROOT/'data/raw/afhq/train/dog').glob('*.jpg'))
    manifest=(source/'manifest.txt').read_text()
    if manifest.splitlines()!=[x.relative_to(ROOT).as_posix() for x in files]:raise ValueError('source dataset manifest changed')
    source_config=json.loads((source/'config.json').read_text())
    if source_config['category']!='dog' or source_config['learning_rate']!=.0002 or source_config['r1_gamma']!=10 or source_config['r1_every']!=16 or source_config['ema_decay']!=.999:raise ValueError('source configuration mismatch')
    g,e,d=build_generator(),build_generator(),build_discriminator()
    go=keras.optimizers.Adam(.0002,beta_1=.5,beta_2=.999);do=keras.optimizers.Adam(.0002,beta_1=.5,beta_2=.999)
    go.build(g.trainable_variables);do.build(d.trainable_variables)
    epoch=tf.Variable(0,dtype=tf.int64,trainable=False);rng=tf.random.Generator.from_seed(49)
    ckpt=tf.train.Checkpoint(generator=g,ema=e,discriminator=d,g_optimizer=go,d_optimizer=do,epoch=epoch,rng=rng)
    a.run.mkdir(parents=True,exist_ok=True);manager=tf.train.CheckpointManager(ckpt,str(a.run/'state'),max_to_keep=None)
    config={'arm':a.arm,'source_epoch':20,'source':'phase7-1-dog/state/ckpt-20','manifest_sha256':hashlib.sha256(manifest.encode()).hexdigest(),
            'generator_learning_rate':.0001 if a.arm=='reduced-g' else .0002,'discriminator_learning_rate':.0002,
            'batch_size':16,'r1_gamma':10,'r1_every':16,'ema_decay':.999,'seed':49}
    cfg=a.run/'config.json'
    if a.resume:
        if not manager.latest_checkpoint or not cfg.exists() or json.loads(cfg.read_text())!=config:raise ValueError('resume configuration mismatch')
        ckpt.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    else:
        if cfg.exists():raise FileExistsError('run already exists')
        ckpt.restore(str(prefix)).assert_existing_objects_matched()
        if int(epoch.numpy())!=20 or int(go.iterations.numpy())!=51690 or int(do.iterations.numpy())!=51690:raise ValueError('unexpected source counters')
        initial={'g_weights':variable_digest(g.weights),'ema_weights':variable_digest(e.weights),'d_weights':variable_digest(d.weights),
                 'g_optimizer':variable_digest(go.variables),'d_optimizer':variable_digest(do.variables),'rng':rng.state.numpy().tolist(),
                 'epoch':int(epoch.numpy()),'iterations':int(go.iterations.numpy())}
        (a.run/'initial-state.json').write_text(json.dumps(initial,indent=2));go.learning_rate.assign(config['generator_learning_rate'])
        cfg.write_text(json.dumps(config,indent=2));(a.run/'manifest.txt').write_text(manifest)
        if a.initialize_only:
            manager.save(checkpoint_number=20);print(json.dumps({'arm':a.arm,'initial_state':initial}),flush=True);return
    if a.initialize_only:raise ValueError('initialize-only cannot resume')
    if not np.isclose(float(go.learning_rate.numpy()),config['generator_learning_rate'],rtol=1e-6) or not np.isclose(float(do.learning_rate.numpy()),config['discriminator_learning_rate'],rtol=1e-6):
        raise ValueError('restored optimizer learning rate differs from the intended arm')
    @tf.function(reduce_retracing=True)
    def step(real,labels):
        noise=rng.normal((tf.shape(labels)[0],LATENT_DIM))
        with tf.GradientTape() as gt,tf.GradientTape() as dt:
            fake=g([noise,labels],training=True);real_aug=augment(real,rng)
            rs=d([real_aug,labels],training=True);fs=d([augment(fake,rng),labels],training=True)
            gl=tf.reduce_mean(tf.nn.softplus(-fs));dl=tf.reduce_mean(tf.nn.softplus(-rs)+tf.nn.softplus(fs))
            def r1():
                with tf.GradientTape() as tape:
                    tape.watch(real_aug); logits=tf.reduce_sum(d([real_aug,labels],training=True))
                return 80.*tf.reduce_mean(tf.reduce_sum(tf.square(tape.gradient(logits,real_aug)),axis=(1,2,3)))
            dl+=tf.cond(tf.equal(do.iterations%16,0),r1,lambda:tf.constant(0.))
        gg,dg=gt.gradient(gl,g.trainable_variables),dt.gradient(dl,d.trainable_variables)
        gn,dn=tf.linalg.global_norm(gg),tf.linalg.global_norm(dg)
        values=(gl,dl,gn,dn,tf.reduce_mean(rs),tf.reduce_mean(fs))
        for value in values:tf.debugging.check_numerics(value,'refinement')
        go.apply_gradients(zip(gg,g.trainable_variables));do.apply_gradients(zip(dg,d.trainable_variables))
        for avg,cur in zip(e.weights,g.weights):avg.assign(.999*avg+.001*cur)
        return values
    def decode(path):
        image=tf.io.decode_jpeg(tf.io.read_file(path),channels=3);image=tf.image.resize(image,(128,128),antialias=True)/127.5-1
        return image,tf.constant([1],tf.int32)
    started=time.monotonic()
    while int(epoch.numpy())<a.epochs:
        number=int(epoch.numpy())+1
        ds=tf.data.Dataset.from_tensor_slices([str(x) for x in files]).shuffle(len(files),seed=49+number,reshuffle_each_iteration=False).map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)
        total=np.zeros(6);seen=0;begin=time.monotonic();tf.config.experimental.reset_memory_stats('GPU:0')
        for real,labels in ds:
            if time.monotonic()-started>=a.seconds:
                print(json.dumps({'stopped':'time budget','incomplete_epoch':number,'uncheckpointed_images':seen}),flush=True);return
            values=step(real,labels);n=len(labels);total+=np.asarray([float(x) for x in values])*n;seen+=n
        seconds=time.monotonic()-begin;epoch.assign(number);manager.save(checkpoint_number=number)
        for kind,model in (('raw',g),('ema',e)):
            dest=a.run/f'generator-{kind}-{number:03}.keras'
            metadata={'contract':{'version':2,'architecture':model.name,'classes':list(CLASSES),'supported_classes':['dog'],
                'latent_dim':128,'noise_distribution':'standard_normal','image_shape':[128,128,3],'color_mode':'RGB',
                'resize':'bilinear_antialias','pixel_scale':127.5,'output_range':[-1,1]},
                'training':{'epoch':number,'source_epoch':20,'config':config,'weights':kind}}
            with TemporaryDirectory(dir=a.run) as tmp:
                staged=Path(tmp)/dest.name;model.save(staged)
                with ZipFile(staged,'a') as archive:archive.writestr('assets/neuracanvas.json',json.dumps(metadata,indent=2))
                staged.replace(dest)
            z=np.random.default_rng(49).standard_normal((16,128),dtype=np.float32);y=np.ones((16,1),dtype=np.int32)
            imgs=np.rint((model([z,y],training=False).numpy()+1)*127.5).clip(0,255).astype(np.uint8)
            grid=np.concatenate([np.concatenate(imgs[i:i+4],axis=1) for i in (0,4,8,12)],axis=0)
            folder=a.run/'samples';folder.mkdir(exist_ok=True);Image.fromarray(grid).save(folder/f'{kind}-{number:03}.png')
        result=dict(zip(('g_loss','d_loss','g_grad','d_grad','real_logit','fake_logit'),(total/seen).tolist()))
        result.update({'arm':a.arm,'epoch':number,'images':seen,'seconds':seconds,'images_per_second':seen/seconds,
                       'tf_peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576,
                       'g_updates':int(go.iterations.numpy()),'d_updates':int(do.iterations.numpy())})
        (a.run/f'metrics-{number:03}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
