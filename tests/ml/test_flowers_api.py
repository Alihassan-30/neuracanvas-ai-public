"""Exercise domain contracts with a local research archive, never registering it."""
import hashlib
import io
import unittest
import numpy as np
from PIL import Image
from fastapi import HTTPException
from backend.app.main import app, GenerationRequest, BatchRequest, generate, generate_batch
from backend.app.inference.registry import ModelRegistry
from ml.datasets.flowers import CLASSES
from ml.gan.contract import ROOT


class FlowersApiTest(unittest.TestCase):
    def test_research_archive_direct_api_and_domain_guard(self):
        path=ROOT/'artifacts/checkpoints/phase6-flowers/generator-ema-020.keras'
        if not path.exists(): self.skipTest('local unpromoted research artifact not installed')
        registry=ModelRegistry();digest=hashlib.sha256(path.read_bytes()).hexdigest()
        registry.records['test-flowers']={'id':'test-flowers','path':str(path),'sha256':digest,'domain':'flowers','display_name':'Test Flowers','dataset':'Flowers','release_status':'internal'}
        previous=getattr(app.state,'registry',None);app.state.registry=registry
        try:
            generator,_=registry.get('test-flowers')
            for index,category in enumerate(CLASSES):
                request=GenerationRequest(model_id='test-flowers',domain='flowers',class_name=category,seed=42)
                response=generate(request); self.assertEqual(response.body,generator.generate_png(category,42))
                self.assertEqual(response.headers['x-generation-domain'],'flowers')
                self.assertEqual(response.headers['x-model-version'],'20')
                self.assertEqual(response.headers['x-native-resolution'],'128x128')
                with Image.open(io.BytesIO(response.body)) as img:self.assertEqual((img.mode,img.size),('RGB',(128,128)))
                z=np.random.default_rng(42).standard_normal((1,128),dtype=np.float32)
                actual=generator.model([z,np.array([[index]],dtype=np.int32)],training=False).numpy()[0]
                expected=np.rint((actual+1)*127.5).clip(0,255).astype(np.uint8)
                with Image.open(io.BytesIO(response.body)) as img:np.testing.assert_array_equal(np.asarray(img),expected)
            batch=generate_batch(BatchRequest(model_id='test-flowers',domain='flowers',class_name='roses',seed=42,count=2))
            self.assertEqual((batch['domain'],batch['model_id'],len(batch['images'])),('flowers','test-flowers',2))
            self.assertEqual(batch['model_version'],20)
            with self.assertRaises(HTTPException):generate(GenerationRequest(model_id='test-flowers',domain='animals',class_name='roses',seed=42))
            with self.assertRaises(HTTPException):generate(GenerationRequest(model_id='test-flowers',domain='flowers',class_name='dog',seed=42))
        finally:app.state.registry=previous

if __name__=='__main__':unittest.main()
