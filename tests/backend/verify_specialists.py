"""Verify specialist routing, deterministic PNGs and model identities on a local API."""
import base64
import io
import json
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image
from pathlib import Path
from backend.app.inference.gan.runtime import Generator
from tests.backend.model_paths import model_path

BASE=os.environ.get('STUDIO_URL','http://127.0.0.1:8000').rstrip('/')
def call(path,body=None):
    data=json.dumps(body).encode() if body is not None else None
    with urlopen(Request(BASE+path,data=data,headers={'Content-Type':'application/json'}),timeout=120) as response:
        return response.read(),{key.lower(): value for key, value in response.headers.items()}

def main():
    models=json.loads(call('/api/models')[0]); specs=[m for m in models if m.get('family')=='afhq-specialists']
    assert specs, 'No verified specialists installed'
    for model in specs:
        category=model['classes'][0]; body={'model_id':'afhq-specialists','class_name':category,'seed':42,'count':4}
        detail=json.loads(call('/api/models/'+model['id'])[0]); direct=Generator(model_path(model['id']))
        assert 'model_path' not in detail
        start=time.perf_counter(); batch=json.loads(call('/api/generate/batch',body)[0]); elapsed=time.perf_counter()-start
        assert batch['model_id']==model['id'] and batch['sha256']==model['sha256'] and batch['category']==category
        for item in batch['images']:
            png=base64.b64decode(item['png_base64']); single,headers=call('/api/generate',{'model_id':model['id'],'class_name':category,'seed':item['seed']})
            assert png==single and headers['x-model-id']==model['id'] and headers['x-model-sha256']==model['sha256']
            assert png==direct.generate_png(category,item['seed'])
            with Image.open(io.BytesIO(png)) as im: assert im.size==(128,128) and im.mode=='RGB'
        bad=next(x for x in ('cat','dog','wild') if x!=category)
        try: call('/api/generate',{'model_id':model['id'],'class_name':bad,'seed':42})
        except HTTPError as exc: assert exc.code==422
        else: raise AssertionError('Unsupported category accepted')
        print(model['id'],category,'4-image CPU batch seconds',round(elapsed,3),flush=True)
    print('Specialist family routing, identity, native PNG, deterministic repeat and rejection passed')

if __name__=='__main__': main()
