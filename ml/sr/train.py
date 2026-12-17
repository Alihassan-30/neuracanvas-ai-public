"""Bounded WSL2 GPU training for the independent 2x SR model."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from ml.gan.contract import ROOT
from ml.sr.data import paired
from ml.sr.model import build_sr


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=ROOT/'data/processed/sr/manifest.json')
    p.add_argument('--run',type=Path,default=ROOT/'artifacts/checkpoints/phase8-sr');p.add_argument('--batch',type=int,default=8)
    p.add_argument('--epochs',type=int,default=20);p.add_argument('--seconds',type=int,default=2700);p.add_argument('--patience',type=int,default=3)
    p.add_argument('--benchmark-steps',type=int,default=0);p.add_argument('--resume',action='store_true');a=p.parse_args()
    gpu=tf.config.list_physical_devices('GPU')
    if not gpu:raise RuntimeError('WSL2 CUDA GPU required')
    tf.config.experimental.set_memory_growth(gpu[0],True);keras.utils.set_random_seed(8001)
    if a.batch<1 or a.seconds<1 or a.epochs<1 or a.patience<1:raise ValueError('invalid training settings')
    manifest=json.loads(a.manifest.read_text(encoding='utf-8'));manifest_hash=hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    train=[str(ROOT/x['path']) for x in manifest['train']];val=[str(ROOT/x['path']) for x in manifest['validation'] if x['split']=='tuning']
    model=build_sr();optimizer=keras.optimizers.Adam(1e-4);optimizer.build(model.trainable_variables)
    epoch=tf.Variable(0,dtype=tf.int64,trainable=False);best=tf.Variable(float('inf'),trainable=False);stale=tf.Variable(0,dtype=tf.int64,trainable=False)
    rng=tf.random.Generator.from_seed(8001);ckpt=tf.train.Checkpoint(model=model,optimizer=optimizer,epoch=epoch,best=best,stale=stale,rng=rng)
    a.run.mkdir(parents=True,exist_ok=True);manager=tf.train.CheckpointManager(ckpt,str(a.run/'state'),max_to_keep=None)
    config={'manifest_sha256':manifest_hash,'batch':a.batch,'learning_rate':.0001,'seed':8001,'loss':'MAE','patience':a.patience}
    config_path=a.run/'config.json'
    if a.resume:
        if not manager.latest_checkpoint or not config_path.exists() or json.loads(config_path.read_text())!=config:raise ValueError('missing or mismatched checkpoint')
        ckpt.restore(manager.latest_checkpoint).assert_existing_objects_matched()
    else:
        if config_path.exists():raise FileExistsError('run exists')
        config_path.write_text(json.dumps(config,indent=2))
    @tf.function(reduce_retracing=True)
    def step(low,high):
        with tf.GradientTape() as tape:
            pred=model(low,training=True);loss=tf.reduce_mean(tf.abs(pred-high))
        grad=tape.gradient(loss,model.trainable_variables);norm=tf.linalg.global_norm(grad)
        tf.debugging.check_numerics(loss,'loss');tf.debugging.check_numerics(norm,'gradient')
        optimizer.apply_gradients(zip(grad,model.trainable_variables))
        return loss,norm
    if a.benchmark_steps:
        high=tf.random.stateless_uniform((a.batch,256,256,3),[8,1]);low=tf.clip_by_value(tf.image.resize(high,(128,128),method='bicubic',antialias=True),0.,1.)
        for _ in range(3):step(low,high)
        tf.config.experimental.reset_memory_stats('GPU:0');start=time.monotonic()
        for _ in range(a.benchmark_steps):loss,norm=step(low,high)
        if float(norm)<=0:raise RuntimeError('Benchmark generator gradient is zero')
        elapsed=time.monotonic()-start;state=manager.save(checkpoint_number=0)
        before=[x.numpy().copy() for x in model.weights];ckpt.restore(state).assert_existing_objects_matched()
        assert all(np.array_equal(x,y.numpy()) for x,y in zip(before,model.weights))
        out={'batch':a.batch,'parameters':model.count_params(),'images_per_second':a.batch*a.benchmark_steps/elapsed,
             'peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576,'loss':float(loss),'gradient_norm':float(norm),'restore':'passed'}
        (a.run/'benchmark.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True);return
    def val_decode(path):return paired(path)
    val_ds=tf.data.Dataset.from_tensor_slices(val).map(val_decode,num_parallel_calls=tf.data.AUTOTUNE).batch(a.batch).prefetch(tf.data.AUTOTUNE)
    start_all=time.monotonic()
    while int(epoch.numpy())<a.epochs and int(stale.numpy())<a.patience:
        number=int(epoch.numpy())+1;shuffle_seed=int(rng.uniform((),maxval=2**30,dtype=tf.int32).numpy())
        ds=tf.data.Dataset.from_tensor_slices(train).shuffle(len(train),seed=shuffle_seed,reshuffle_each_iteration=False).enumerate()
        ds=ds.map(lambda i,path:paired(path,tf.stack([tf.cast(number,tf.int32),tf.cast(i,tf.int32)])),num_parallel_calls=tf.data.AUTOTUNE).batch(a.batch).prefetch(tf.data.AUTOTUNE)
        start=time.monotonic();total=norms=0.;seen=0;tf.config.experimental.reset_memory_stats('GPU:0');interrupted=False
        for low,high in ds:
            if time.monotonic()-start_all>=a.seconds:interrupted=True;break
            loss,norm=step(low,high);n=int(tf.shape(low)[0]);total+=float(loss)*n;norms+=float(norm)*n;seen+=n
        if interrupted:
            print(json.dumps({'stopped':'time budget','incomplete_epoch':number,'discarded_presentations':seen}),flush=True);break
        val_total=0.;val_count=0
        for low,high in val_ds:
            pred=model(low,training=False);loss=tf.reduce_mean(tf.abs(pred-high));tf.debugging.check_numerics(loss,'validation')
            n=int(tf.shape(low)[0]);val_total+=float(loss)*n;val_count+=n
        validation=val_total/val_count;improved=validation<float(best.numpy())
        if improved:best.assign(validation);stale.assign(0)
        else:stale.assign_add(1)
        epoch.assign(number);manager.save(checkpoint_number=number)
        model.save(a.run/f'sr-{number:03}.keras')
        if improved:(a.run/'best.json').write_text(json.dumps({'epoch':number,'validation_mae':validation},indent=2))
        elapsed=time.monotonic()-start
        metrics={'epoch':number,'train_mae':total/seen,'validation_mae':validation,'gradient_norm':norms/seen,
                 'train_images':seen,'validation_images':val_count,'seconds_including_validation':elapsed,
                 'images_per_second_including_validation':seen/elapsed,'tf_peak_mib':tf.config.experimental.get_memory_info('GPU:0')['peak']/1048576,
                 'optimizer_updates':int(optimizer.iterations.numpy()),'improved':improved}
        (a.run/f'metrics-{number:03}.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics),flush=True)
        if time.monotonic()-start_all>=a.seconds:break


if __name__=='__main__':main()
