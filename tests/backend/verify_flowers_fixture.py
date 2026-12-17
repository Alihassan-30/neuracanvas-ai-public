"""Exercise domains in a temporary test-only server with an unpromoted archive."""
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
import websocket

ROOT=Path(__file__).resolve().parents[2]


def main():
    model=ROOT/'artifacts/checkpoints/phase6-flowers/generator-ema-020.keras'
    if not model.is_file(): raise FileNotFoundError('Research archive required for isolated fixture test')
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        temporary=Path(temp);records=json.loads((ROOT/'backend/app/model_registry.json').read_text())
        records.append({'id':'test-flowers','display_name':'TEST Flowers (unpromoted)','path':str(model),
                        'sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'domain':'flowers','dataset':'Flowers','release_status':'experimental'})
        cfg=temporary/'registry.json';cfg.write_text(json.dumps(records))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        env=os.environ.copy();env['NEURACANVAS_MODEL_REGISTRY']=str(cfg)
        python=ROOT/'.venv/Scripts/python.exe';chrome=Path(os.environ['ProgramFiles'])/'Google/Chrome/Application/chrome.exe'
        server=subprocess.Popen([str(python),'-m','uvicorn','backend.app.main:app','--host','127.0.0.1','--port',str(port)],cwd=ROOT,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        browser=None;ws=None
        try:
            url=f'http://127.0.0.1:{port}/'
            for _ in range(200):
                try:
                    with urlopen(url+'api/domains',timeout=1) as response:
                        domains=json.load(response)
                    break
                except OSError:time.sleep(.1)
            else:raise RuntimeError('test server did not start')
            assert {'animals','flowers'} <= {x['id'] for x in domains}
            browser=subprocess.Popen([str(chrome),'--headless=new','--disable-background-networking','--no-first-run','--remote-debugging-port=0','--user-data-dir='+str(temporary/'chrome'),url],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
            active=temporary/'chrome'/'DevToolsActivePort'
            for _ in range(150):
                if active.exists():break
                time.sleep(.1)
            debug=int(active.read_text().splitlines()[0]);pages=json.load(urlopen(f'http://127.0.0.1:{debug}/json/list'))
            ws=websocket.create_connection(next(x for x in pages if x['type']=='page')['webSocketDebuggerUrl'],suppress_origin=True,timeout=120)
            seq=0
            def command(method,params=None):
                nonlocal seq
                seq+=1;ws.send(json.dumps({'id':seq,'method':method,'params':params or {}}))
                while True:
                    msg=json.loads(ws.recv())
                    if msg.get('id')==seq:
                        if 'error' in msg:raise RuntimeError(msg['error'])
                        return msg['result']
            def evaluate(expression):
                result=command('Runtime.evaluate',{'expression':expression,'returnByValue':True,'awaitPromise':True})
                if 'exceptionDetails' in result:raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')
            command('Page.enable');command('Network.enable');command('Network.setBlockedURLs',{'urls':['https://*']})
            for _ in range(100):
                try:
                    if evaluate("document.readyState === 'complete' && location.href.startsWith('http')"):break
                except RuntimeError:pass
                time.sleep(.1)
            result=evaluate("""(async()=>{
              const wait=async(fn)=>{for(let i=0;i<500;i++){if(fn())return;await new Promise(r=>setTimeout(r,40));}throw Error('timeout '+document.body.innerText)};
              await wait(()=>document.querySelector('select[aria-label=Domain]') && [...document.querySelector('select[aria-label=Domain]').options].some(o=>o.value==='flowers'));
              const domain=document.querySelector('select[aria-label=Domain]');domain.value='flowers';domain.dispatchEvent(new Event('change',{bubbles:true}));
              await wait(()=>document.querySelector('input[name=class]')?.nextElementSibling.textContent==='roses');
              const results=[];
              for(const category of ['roses','daisy','dandelion','sunflowers','tulips']){
                [...document.querySelectorAll('input[name=class]')].find(x=>x.nextElementSibling.textContent===category).click();
                await new Promise(r=>setTimeout(r,40));document.querySelector('form').requestSubmit();
                await wait(()=>document.querySelector('.image-card img')?.alt===`${category}, seed 42` && document.querySelector('.image-card img')?.naturalWidth>0 && !document.querySelector('.generate-button').disabled);
                const img=document.querySelector('.image-card img');if(img.naturalWidth!==128)throw Error('wrong native dimensions');
                const api=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model_id:'test-flowers',domain:'flowers',class_name:category,seed:42})});
                const a=new Uint8Array(await(await fetch(img.src)).arrayBuffer()),b=new Uint8Array(await api.arrayBuffer());
                if(!api.ok||a.length!==b.length||!a.every((v,i)=>v===b[i]))throw Error('PNG mismatch');results.push(category);
              }
              domain.value='animals';domain.dispatchEvent(new Event('change',{bubbles:true}));await wait(()=>document.querySelector('input[name=class]')?.nextElementSibling.textContent==='cat');
              return results;
            })()""")
            assert result==['roses','daisy','dandelion','sunflowers','tulips'],result
            print('Temporary fixture: five class labels, direct/API PNGs, domain switching and offline browser assets passed',flush=True)
        finally:
            if ws:ws.close()
            if browser:browser.terminate();browser.wait(timeout=10)
            server.terminate();server.wait(timeout=10)

if __name__=='__main__':main()
