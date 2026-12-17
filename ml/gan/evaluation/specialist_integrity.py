"""Restore and inspect complete epoch-five specialist states without mutation."""
import hashlib
import json
import keras
import tensorflow as tf
from ml.gan.contract import ROOT, CLASSES
from ml.gan.models.highres import build_generator, build_discriminator


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    result={}
    for category in ('dog','cat','wild'):
        run=ROOT/f'artifacts/checkpoints/phase5-5-{category}'
        cfg=json.loads((run/'config.json').read_text())
        files=sorted((ROOT/'data/raw/afhq/train'/category).glob('*.jpg'))
        expected='\n'.join(x.relative_to(ROOT).as_posix() for x in files)+'\n'
        manifest=(run/'manifest.txt').read_text()
        if manifest!=expected or cfg['category']!=category or cfg['class_id']!=CLASSES.index(category):raise ValueError('manifest/config mismatch')
        g,ema,d=build_generator(),build_generator(),build_discriminator()
        go=keras.optimizers.Adam(.0002,beta_1=.5,beta_2=.999);do=keras.optimizers.Adam(.0002,beta_1=.5,beta_2=.999)
        go.build(g.trainable_variables);do.build(d.trainable_variables)
        epoch=tf.Variable(0,dtype=tf.int64,trainable=False);rng=tf.random.Generator.from_seed(49)
        state=tf.train.Checkpoint(generator=g,ema=ema,discriminator=d,g_optimizer=go,d_optimizer=do,epoch=epoch,rng=rng)
        prefix=run/'state/ckpt-5'
        state.restore(str(prefix)).assert_existing_objects_matched()
        if int(epoch.numpy())!=5 or int(go.iterations.numpy())!=int(do.iterations.numpy()):raise ValueError('invalid state counters')
        report={'epoch':int(epoch.numpy()),'g_updates':int(go.iterations.numpy()),'d_updates':int(do.iterations.numpy()),
                'rng_algorithm':int(rng.algorithm),'rng_state':rng.state.numpy().tolist(),
                'manifest_count':len(files),'manifest_sha256':hashlib.sha256(manifest.encode()).hexdigest(),
                'checkpoint_index_sha256':digest(prefix.with_suffix('.index')),
                'checkpoint_data_sha256':digest(run/'state/ckpt-5.data-00000-of-00001'),
                'raw_sha256':digest(run/'generator-raw-005.keras'),'ema_sha256':digest(run/'generator-ema-005.keras')}
        result[category]=report;print(category,json.dumps(report),flush=True)
    path=ROOT/'artifacts/metrics/phase7-1-integrity.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
