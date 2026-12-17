"""Read-only audit of selected specialist states and existing AFHQ photographs."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import keras
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageOps
from ml.gan.contract import ROOT, CLASSES
from ml.gan.models.highres import build_generator, build_discriminator


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def read_photo(path):
    try:
        with Image.open(path) as im:
            im.load();return {'path':str(path.relative_to(ROOT)), 'width':im.width,'height':im.height,'mode':im.mode}
    except (OSError,ValueError) as exc:return {'path':str(path.relative_to(ROOT)),'error':str(exc)}


def main():
    tf.config.set_visible_devices([], 'GPU')
    output=ROOT/'artifacts/metrics/phase8-1-audit';output.mkdir(parents=True,exist_ok=True)
    selected={'cat':25,'dog':20,'wild':15};report={'models':{},'dataset':{}}
    for category,number in selected.items():
        run=ROOT/f'artifacts/checkpoints/phase7-1-{category}';prefix=run/'state'/f'ckpt-{number}'
        manifest=(run/'manifest.txt').read_text();files=sorted((ROOT/'data/raw/afhq/train'/category).glob('*.jpg'))
        assert manifest.splitlines()==[x.relative_to(ROOT).as_posix() for x in files]
        g,e,d=build_generator(),build_generator(),build_discriminator()
        go=keras.optimizers.Adam(.0002,beta_1=.5,beta_2=.999);do=keras.optimizers.Adam(.0002,beta_1=.5,beta_2=.999)
        go.build(g.trainable_variables);do.build(d.trainable_variables)
        epoch=tf.Variable(0,dtype=tf.int64,trainable=False);rng=tf.random.Generator.from_seed(49)
        tf.train.Checkpoint(generator=g,ema=e,discriminator=d,g_optimizer=go,d_optimizer=do,epoch=epoch,rng=rng).restore(str(prefix)).assert_existing_objects_matched()
        assert int(epoch.numpy())==number
        modelpath=run/f'generator-ema-{number:03}.keras';archive=keras.models.load_model(modelpath,compile=False)
        z=np.random.default_rng(88101).standard_normal((8,128),dtype=np.float32);labels=np.full((8,1),CLASSES.index(category),np.int32)
        np.testing.assert_array_equal(e([z,labels],training=False).numpy(),archive([z,labels],training=False).numpy())
        rng_np=np.random.default_rng(88102);samples={}
        for split in ('train','val'):
            paths=sorted((ROOT/'data/raw/afhq'/split/category).glob('*.jpg'))
            chosen=[paths[i] for i in rng_np.choice(len(paths),size=32,replace=False)]
            real=[]
            for path in chosen:
                image=tf.io.decode_jpeg(tf.io.read_file(str(path)),channels=3)
                real.append(tf.image.resize(image,(128,128),antialias=True)/127.5-1)
            real=tf.stack(real);labs=tf.fill((32,1),CLASSES.index(category))
            samples[split]=float(tf.reduce_mean(d([real,labs],training=False)))
        fake_z=tf.constant(np.random.default_rng(88103).standard_normal((32,128),dtype=np.float32));lab=tf.fill((32,1),CLASSES.index(category))
        fake=g([fake_z,lab],training=False);samples['fake_raw']=float(tf.reduce_mean(d([fake,lab],training=False)))
        report['models'][category]={'epoch':number,'ema_sha256':sha(modelpath),'state_index_sha256':sha(Path(str(prefix)+'.index')),
          'state_data_sha256':sha(Path(str(prefix)+'.data-00000-of-00001')),'g_optimizer_iterations':int(go.iterations.numpy()),
          'd_optimizer_iterations':int(do.iterations.numpy()),'g_lr':float(go.learning_rate.numpy()),'d_lr':float(do.learning_rate.numpy()),
          'rng_algorithm':int(rng.algorithm),'rng_state':rng.state.numpy().tolist(),'manifest_sha256':hashlib.sha256(manifest.encode()).hexdigest(),
          'ema_state_export_exact':True,'mean_unaugmented_d_logits_32':samples}
        with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(read_photo,files))
        errors=[x for x in results if 'error' in x];good=[x for x in results if 'error' not in x]
        report['dataset'][category]={'files':len(files),'decode_errors':errors,'minimum_width':min(x['width'] for x in good),
             'minimum_height':min(x['height'] for x in good),'non_rgb_modes':sum(x['mode']!='RGB' for x in good)}
        pick=np.random.default_rng(88104).choice(len(files),size=16,replace=False)
        grid=Image.new('RGB',(4*128,4*150),'white');draw=ImageDraw.Draw(grid)
        for i,index in enumerate(pick):
            with Image.open(files[index]) as im:
                im=ImageOps.contain(im.convert('RGB'),(128,128));x=(i%4)*128;y=(i//4)*150
                draw.text((x+2,y+2),str(files[index].name)[:19],fill='black');grid.paste(im,(x,y+22))
        grid.save(output/f'{category}-training-sample.png')
        print(category,json.dumps(report['models'][category]),'decode_errors',len(errors),flush=True)
    (output/'audit.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
