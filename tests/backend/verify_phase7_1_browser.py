"""Exercise the experimental comparison studio in an isolated browser."""
import base64
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen
import websocket


def main():
    output=Path(os.environ.get('NEURACANVAS_VERIFY_OUTPUT',Path(__file__).resolve().parents[2]/'artifacts/generated/phase7-1-integration'))
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        chrome=Path(os.environ['ProgramFiles'])/'Google/Chrome/Application/chrome.exe'
        process=subprocess.Popen([str(chrome),'--headless=new','--disable-background-networking','--no-first-run',
                                  '--remote-debugging-port=0','--user-data-dir='+temp,os.environ.get('STUDIO_URL','http://127.0.0.1:8005/')],
                                 stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        socket=None
        try:
            port_file=Path(temp)/'DevToolsActivePort'
            for _ in range(150):
                if port_file.exists():break
                time.sleep(.1)
            port=int(port_file.read_text().splitlines()[0]);pages=json.load(urlopen(f'http://127.0.0.1:{port}/json/list'))
            socket=websocket.create_connection(next(p for p in pages if p['type']=='page')['webSocketDebuggerUrl'],suppress_origin=True,timeout=120)
            sequence=0
            def command(method,params=None):
                nonlocal sequence
                sequence+=1;socket.send(json.dumps({'id':sequence,'method':method,'params':params or {}}))
                while True:
                    reply=json.loads(socket.recv())
                    if reply.get('id')==sequence:
                        if 'error' in reply:raise RuntimeError(reply['error'])
                        return reply['result']
            def evaluate(expression):
                result=command('Runtime.evaluate',{'expression':expression,'returnByValue':True,'awaitPromise':True})
                if 'exceptionDetails' in result:raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')
            command('Page.enable');command('Emulation.setDeviceMetricsOverride',{'width':1440,'height':900,'deviceScaleFactor':1,'mobile':False})
            for _ in range(150):
                try:
                    if evaluate("document.readyState === 'complete' && location.href.startsWith('http')"):break
                except RuntimeError:pass
                time.sleep(.1)
            evaluate("""window.waitFor=async(p)=>{for(let i=0;i<900;i++){await new Promise(r=>setTimeout(r,30));if(p())return;}throw Error('timeout '+document.body.innerText)};
                window.setNum=(field,value)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(field,String(value));field.dispatchEvent(new Event('input',{bubbles:true}))};""")
            evaluate("waitFor(()=>document.querySelector('select[aria-label=Model]')?.options.length>3)")
            for category in ('cat','dog','wild'):
                result=evaluate("""(async()=>{
                    const category=CAT;const select=document.querySelector('select[aria-label=Model]');
                    select.value='afhq-specialist-'+category;select.dispatchEvent(new Event('change',{bubbles:true}));
                    await waitFor(()=>document.body.innerText.includes('Compare original and optimized'));
                    const checkbox=[...document.querySelectorAll('input[type=checkbox]')].find(x=>x.parentElement.textContent.includes('Compare original'));
                    if(!checkbox.checked)checkbox.click();setNum(document.querySelector('input[aria-label="Image count"]'),2);setNum(document.querySelector('input[aria-label=Seed]'),42);
                    document.querySelector('form').requestSubmit();
                    await waitFor(()=>document.querySelectorAll('.comparison-grid .image-card').length===4 && !document.querySelector('.generate-button').disabled);
                    const cards=[...document.querySelectorAll('.comparison-grid .image-card')];
                    if(!cards[0].innerText.includes('Seed 42')||!cards[1].innerText.includes('Seed 42')||!cards[2].innerText.includes('Seed 43')||!cards[3].innerText.includes('Seed 43'))throw Error('unmatched captions');
                    const images=cards.map(x=>x.querySelector('img'));if(images.some(x=>x.naturalWidth!==128||x.naturalHeight!==128))throw Error('incorrect dimensions');
                    const ids=['afhq-specialist-'+category,'afhq-specialist-'+category+'-epoch-'+({'cat':25,'dog':20,'wild':15}[category])];
                    const meta=await Promise.all(ids.map(async id=>await (await fetch('/api/models/'+id)).json()));
                    const summary=document.querySelector('.comparison-models').innerText;
                    for(const m of meta)if(!summary.includes(m.sha256.slice(0,12))||!summary.includes('Epoch '+m.training_epoch)||!summary.includes(m.evaluation.classes[category].kid.toFixed(4)))throw Error('comparison metadata mismatch');
                    for(let i=0;i<2;i++){const response=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model_id:ids[i],class_name:category,seed:42})});
                        const a=new Uint8Array(await (await fetch(images[i].src)).arrayBuffer()),b=new Uint8Array(await response.arrayBuffer());if(a.length!==b.length||!a.every((v,j)=>v===b[j]))throw Error('browser/API mismatch');}
                    return cards.map(x=>x.innerText);
                })()""".replace('CAT',json.dumps(category)))
                assert len(result)==4
                (output/f'studio-{category}.png').write_bytes(base64.b64decode(command('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})['data']))
                print(category,'comparison UI, captions, native PNGs and API agreement passed',flush=True)
            evaluate("""(async()=>{setNum(document.querySelector('input[aria-label=Seed]'),4294967295);document.querySelector('form').requestSubmit();
                await waitFor(()=>document.querySelectorAll('.comparison-grid .image-card').length===4 && document.querySelector('.image-card img')?.alt.includes('4294967295') && !document.querySelector('.generate-button').disabled);
                const cards=[...document.querySelectorAll('.image-card')];if(!cards[2].innerText.includes('Seed 0')||!cards[3].innerText.includes('Seed 0'))throw Error('wraparound failed');
                const mode=document.querySelector('select[aria-label="Seed mode"]');mode.value='automatic';mode.dispatchEvent(new Event('change',{bubbles:true}));
                const previous=document.querySelector('.image-card img').alt;document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.comparison-grid .image-card').length===4 && document.querySelector('.image-card img').alt!==previous && !document.querySelector('.generate-button').disabled);
                const imgs=[...document.querySelectorAll('.image-card img')];if(imgs[0].alt!==imgs[1].alt||imgs[2].alt!==imgs[3].alt)throw Error('automatic seeds differ');
                mode.value='manual';mode.dispatchEvent(new Event('change',{bubbles:true}));setNum(document.querySelector('input[aria-label=Seed]'),42);})()""")
            evaluate("""(async()=>{setNum(document.querySelector('input[aria-label="Image count"]'),16);document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.comparison-grid .image-card').length===32 && !document.querySelector('.generate-button').disabled);})()""")
            (output/'studio-comparison.png').write_bytes(base64.b64decode(command('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False})['data']))
            result=evaluate("""(async()=>{const saved=[];const create=URL.createObjectURL;URL.createObjectURL=b=>{saved.push(b);return create(b)};const click=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){};
                [...document.querySelectorAll('button')].find(x=>x.textContent.includes('Download ZIP')).click();await waitFor(()=>saved.length===1);
                [...document.querySelectorAll('button')].find(x=>x.textContent.includes('Export JSON')).click();await waitFor(()=>saved.length===2);
                const count=JSON.parse(await saved[1].text()).length;const magic=Array.from(new Uint8Array(await saved[0].arrayBuffer()).slice(0,4));
                URL.createObjectURL=create;HTMLAnchorElement.prototype.click=click;return {count,magic};})()""")
            assert result=={'count':32,'magic':[80,75,3,4]},result
            history=evaluate("JSON.parse(localStorage.getItem('neuracanvas-history')||'[]').length")
            assert history>=32
            print('16 pairs, ZIP export, 32-entry JSON and local history passed',flush=True)
        finally:
            if socket:
                try:socket.send(json.dumps({'id':9999,'method':'Browser.close'}));socket.close()
                except OSError:pass
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=5)


if __name__=='__main__':main()
