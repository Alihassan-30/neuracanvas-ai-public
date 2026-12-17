"""Independent five-class Flowers GAN training from random initialization."""
import argparse
import json
import time
from pathlib import Path
from zipfile import ZipFile
import keras
import numpy as np
import tensorflow as tf
from PIL import Image
from ml.datasets.flowers import CLASSES
from ml.gan.contract import ROOT
from ml.gan.models.highres import build_generator, build_discriminator
from ml.gan.training.diffaugment import augment


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--manifest',type=Path,default=ROOT/'data/processed/flowers/manifest.json')
    p.add_argument('--run',type=Path,default=ROOT/'artifacts/checkpoints/flowers-r1');p.add_argument('--epochs',type=int,default=5);p.add_argument('--resume',action='store_true');p.add_argument('--smoke-steps',type=int,default=0)
    p.add_argument('--transfer-checkpoint',type=Path);p.add_argument('--learning-rate',type=float,default=.0002)
    args=p.parse_args();manifest=json.loads(args.manifest.read_text());
    if args.learning_rate<=0: p.error('learning rate must be positive')
    if manifest['classes']!=list(CLASSES): raise ValueError('class mapping mismatch')
    if not tf.config.list_physical_devices('GPU'): raise RuntimeError('GPU required')
    tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0],True)
    keras.utils.set_random_seed(6060)
    g=build_generator(5,'flowers_cgan_128_v1');ema=build_generator(5,'flowers_cgan_128_v1')
    d=build_discriminator(5,'flowers_discriminator_128')
    transfer_report=None
    if args.transfer_checkpoint and not args.resume:
        from ml.gan.models.flowers_transfer import transfer
        transfer_report=transfer(args.transfer_checkpoint,g,d)
    ema.set_weights(g.get_weights())
    go=keras.optimizers.Adam(args.learning_rate,beta_1=.5,beta_2=.999);do=keras.optimizers.Adam(args.learning_rate,beta_1=.5,beta_2=.999)
    go.build(g.trainable_variables);do.build(d.trainable_variables)
    epoch=tf.Variable(0,dtype=tf.int64,trainable=False);rng=tf.random.Generator.from_seed(6060)
    state=tf.train.Checkpoint(generator=g,ema=ema,discriminator=d,g_optimizer=go,d_optimizer=do,epoch=epoch,rng=rng)
    args.run.mkdir(parents=True,exist_ok=True);manager=tf.train.CheckpointManager(state,str(args.run/'state'),max_to_keep=None)
    config={'classes':list(CLASSES),'seed':6060,'batch_size':16,'learning_rate':args.learning_rate,'r1_gamma':10,'r1_every':16,'ema_decay':.999,'manifest':str(args.manifest.resolve()),'data':str(args.data.resolve())}
    if args.transfer_checkpoint:config['transfer_checkpoint']=str(args.transfer_checkpoint.resolve())
    cfg=args.run/'config.json'
    if args.resume:
        if not manager.latest_checkpoint or not cfg.exists() or json.loads(cfg.read_text())!=config: raise ValueError('missing checkpoint or config mismatch')
        state.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    else:
        if cfg.exists(): raise FileExistsError('run exists')
        cfg.write_text(json.dumps(config,indent=2))
        if transfer_report:(args.run/'transfer.json').write_text(json.dumps(transfer_report,indent=2))
    @tf.function(reduce_retracing=True)
    def step(real,labels):
        z=rng.normal((tf.shape(labels)[0],128))
        with tf.GradientTape() as gt,tf.GradientTape() as dt:
            fake=g([z,labels],training=True);real_aug=augment(real,rng)
            rs=d([real_aug,labels],training=True);fs=d([augment(fake,rng),labels],training=True)
            gl=tf.reduce_mean(tf.nn.softplus(-fs));dl=tf.reduce_mean(tf.nn.softplus(-rs)+tf.nn.softplus(fs))
            def penalty():
                with tf.GradientTape() as tape:
                    tape.watch(real_aug); logits=tf.reduce_sum(d([real_aug,labels],training=True))
                return 80.*tf.reduce_mean(tf.reduce_sum(tf.square(tape.gradient(logits,real_aug)),axis=(1,2,3)))
            dl+=tf.cond(tf.equal(do.iterations%16,0),penalty,lambda:tf.constant(0.))
        gg,dg=gt.gradient(gl,g.trainable_variables),dt.gradient(dl,d.trainable_variables)
        gn,dn=tf.linalg.global_norm(gg),tf.linalg.global_norm(dg)
        for v in (gl,dl,gn,dn,tf.reduce_mean(rs),tf.reduce_mean(fs)): tf.debugging.check_numerics(v,'flowers training')
        go.apply_gradients(zip(gg,g.trainable_variables));do.apply_gradients(zip(dg,d.trainable_variables))
        for a,b in zip(ema.weights,g.weights):a.assign(.999*a+.001*b)
        return gl,dl,gn,dn,tf.reduce_mean(rs),tf.reduce_mean(fs)
    if args.smoke_steps:
        assert all(np.array_equal(a,b) for a,b in zip(g.get_weights(),ema.get_weights()))
        real=tf.random.stateless_uniform((16,128,128,3),[6,1],minval=-1,maxval=1);labels=tf.reshape(tf.range(16)%5,(-1,1))
        initial=[v.numpy().copy() for v in g.trainable_variables]
        for _ in range(3):step(real,labels)
        assert any(not np.array_equal(a,b.numpy()) for a,b in zip(initial,g.trainable_variables)), 'generator did not update'
        tf.config.experimental.reset_memory_stats('GPU:0');start=time.monotonic()
        for _ in range(args.smoke_steps): vals=step(real,labels)
        seconds=time.monotonic()-start; saved=manager.save(checkpoint_number=0)
        before=g.get_weights();state.restore(saved).assert_existing_objects_matched()
        assert all(np.array_equal(a,b) for a,b in zip(before,g.get_weights()))
        print(json.dumps({'smoke_steps':args.smoke_steps,'images_per_second':16*args.smoke_steps/seconds,'peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576,'g_parameters':g.count_params(),'d_parameters':d.count_params(),'losses':[float(v) for v in vals],'restore':'passed'}),flush=True);return
    rows=manifest['manifest']['train'];paths=[str(args.data/x['path']) for x in rows];labels=[x['label'] for x in rows]
    if any(x['category']!=CLASSES[x['label']] for x in rows):raise ValueError('manifest label mismatch')
    def decode(path,label):
        image=tf.io.decode_jpeg(tf.io.read_file(path),channels=3);image=tf.image.resize(image,(128,128),antialias=True)/127.5-1
        return image,tf.reshape(label,(1,))
    while int(epoch.numpy())<args.epochs:
        number=int(epoch.numpy())+1;ds=tf.data.Dataset.from_tensor_slices((paths,labels)).shuffle(len(paths),seed=6060+number,reshuffle_each_iteration=False).map(decode,num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)
        start=time.monotonic();total=np.zeros(6);tf.config.experimental.reset_memory_stats('GPU:0')
        for x,y in ds:total+=np.asarray([float(v) for v in step(x,y)])*len(y)
        seconds=time.monotonic()-start;epoch.assign(number)
        z=np.random.default_rng(6060).standard_normal((20,128),dtype=np.float32);y=np.repeat(np.arange(5,dtype=np.int32),4).reshape(-1,1)
        folder=args.run/'samples';folder.mkdir(exist_ok=True)
        for kind,model in (('raw',g),('ema',ema)):
            imgs=np.clip(np.rint((model([z,y],training=False).numpy()+1)*127.5),0,255).astype(np.uint8)
            Image.fromarray(np.concatenate([np.concatenate(imgs[i:i+4],axis=1) for i in range(0,20,4)],axis=0)).save(folder/f'{kind}-{number:03}.png')
        result=dict(zip(('g_loss','d_loss','g_grad','d_grad','real_logit','fake_logit'),(total/len(paths)).tolist()))
        result.update({'epoch':number,'images':len(paths),'updates':int(go.iterations.numpy()),'seconds':seconds,'images_per_second':len(paths)/seconds,'tf_peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576})
        (args.run/f'metrics-{number:03}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        if number%5==0 or number==args.epochs:
            manager.save(checkpoint_number=number);out=args.run/f'generator-ema-{number:03}.keras';ema.save(out)
            metadata={'contract':{'version':2,'architecture':ema.name,'classes':list(CLASSES),'latent_dim':128,'noise_distribution':'standard_normal','image_shape':[128,128,3],'color_mode':'RGB','resize':'bilinear_antialias','pixel_scale':127.5,'output_range':[-1,1]},'training':{'epoch':number,'config':config,'weights':'ema'}}
            with ZipFile(out,'a') as archive:archive.writestr('assets/neuracanvas.json',json.dumps(metadata,indent=2))

if __name__=='__main__':main()
