"""Verify registered specialist pairs against direct CPU inference and save grids."""
import base64
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image, ImageDraw
from backend.app.inference.gan.runtime import Generator
from ml.gan.contract import ROOT
from tests.backend.model_paths import model_path

BASE = os.environ.get('STUDIO_URL', 'http://127.0.0.1:8005').rstrip('/')
OUT = Path(os.environ.get('NEURACANVAS_VERIFY_OUTPUT', ROOT / 'artifacts/generated/phase7-1-integration'))
EPOCHS = {'cat':25,'dog':20,'wild':15}


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    with urlopen(Request(BASE + path, data=data, headers={'Content-Type':'application/json'}), timeout=120) as response:
        return response.read(), response.headers


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for category, epoch in EPOCHS.items():
        original = f'afhq-specialist-{category}'
        optimized = f'{original}-epoch-{epoch}'
        pairs = []
        for model_id in (original, optimized):
            metadata = json.loads(call('/api/models/' + model_id)[0])
            assert 'model_path' not in metadata
            direct = Generator(model_path(model_id), 'cpu')
            assert metadata['sha256'] == direct.sha256 and metadata['training_epoch'] == (5 if model_id == original else epoch)
            assert direct.contract['classes'] == ['cat','dog','wild'] and direct.contract['supported_classes'] == [category]
            assert direct.contract['latent_dim'] == 128 and direct.model.output_shape == (None,128,128,3)
            assert metadata['evaluation']['classes'][category]['kid'] >= 0
            response = json.loads(call('/api/generate/batch', {'model_id':model_id,'class_name':category,'seed':42,'count':16})[0])
            assert response['sha256'] == direct.sha256 and response['training_epoch'] == metadata['training_epoch']
            images=[]
            for index, item in enumerate(response['images']):
                seed=42+index; png=base64.b64decode(item['png_base64']); assert item['seed']==seed
                assert png==direct.generate_png(category,seed)
                single, headers=call('/api/generate', {'model_id':model_id,'class_name':category,'seed':seed})
                assert single==png and headers['X-Model-SHA256']==direct.sha256
                with Image.open(io.BytesIO(png)) as image:
                    assert image.size==(128,128) and image.mode=='RGB'
                    images.append(image.copy())
                folder=OUT/category/model_id;folder.mkdir(parents=True,exist_ok=True);(folder/f'{seed}.png').write_bytes(png)
            pairs.append(images)
            for count in range(1,17):
                batch=json.loads(call('/api/generate/batch', {'model_id':model_id,'class_name':category,'seed':42,'count':count})[0])
                assert len(batch['images'])==count and batch['sha256']==direct.sha256
            wrong=next(value for value in EPOCHS if value!=category)
            try:call('/api/generate', {'model_id':model_id,'class_name':wrong,'seed':42})
            except HTTPError as exc:assert exc.code==422
            else:raise AssertionError('unsupported category accepted')
            results[model_id]={'sha256':direct.sha256,'epoch':metadata['training_epoch'],'count_1_to_16':'passed','direct_api_16':'exact'}
        grid=Image.new('RGB',(4*256,4*150),'white');draw=ImageDraw.Draw(grid)
        for i in range(16):
            x=(i%4)*256;y=(i//4)*150
            draw.text((x+2,y+3),f'seed {42+i}: original / optimized',fill='black')
            grid.paste(pairs[0][i],(x,y+22));grid.paste(pairs[1][i],(x+128,y+22))
        grid.save(OUT/f'{category}-comparison.png')
        originals = [(path.name, path.read_bytes()) for model_id in (original, optimized) for path in sorted((OUT/category/model_id).glob('*.png'))]
        items=[{'filename':f'{i:02}-{name}','png_base64':base64.b64encode(data).decode()} for i,(name,data) in enumerate(originals)]
        archive=call('/api/export/comparison-zip',{'images':items})[0]
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            assert len(zipped.namelist())==32
            for item,(_,data) in zip(items,originals):assert zipped.read(item['filename'])==data
        print(category,'16 matched pairs; direct/API PNGs exact; counts 1–16 passed',flush=True)
    (OUT/'verification.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()
