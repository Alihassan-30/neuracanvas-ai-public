"""Exercise the actual explorer in headless Chrome against the staging API."""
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
    out = Path('artifacts/generated/phase9')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        chrome = Path(os.environ['ProgramFiles']) / 'Google/Chrome/Application/chrome.exe'
        process = subprocess.Popen([str(chrome), '--headless=new', '--disable-background-networking', '--no-first-run',
            '--remote-debugging-port=0', '--user-data-dir='+temp, os.environ.get('STUDIO_URL', 'http://127.0.0.1:8007/')],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        socket = None
        try:
            portfile = Path(temp) / 'DevToolsActivePort'
            for _ in range(150):
                if portfile.exists(): break
                time.sleep(.1)
            port = int(portfile.read_text().splitlines()[0])
            pages = json.load(urlopen(f'http://127.0.0.1:{port}/json/list'))
            socket = websocket.create_connection(next(p for p in pages if p['type']=='page')['webSocketDebuggerUrl'], suppress_origin=True, timeout=120)
            number = 0
            def command(method, params=None):
                nonlocal number
                number += 1
                socket.send(json.dumps({'id':number,'method':method,'params':params or {}}))
                while True:
                    reply = json.loads(socket.recv())
                    if reply.get('id') == number:
                        if 'error' in reply: raise RuntimeError(reply['error'])
                        return reply['result']
            def evaluate(js):
                result = command('Runtime.evaluate', {'expression':js,'returnByValue':True,'awaitPromise':True})
                if 'exceptionDetails' in result: raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')
            command('Page.enable')
            command('Emulation.setDeviceMetricsOverride', {'width':1440,'height':900,'deviceScaleFactor':1,'mobile':False})
            time.sleep(3)
            evaluate("""window.waitFor=async(p)=>{for(let i=0;i<1200;i++){if(p())return;await new Promise(r=>setTimeout(r,25))}throw Error('timeout: '+document.body.innerText)};
            window.setValue=(e,v)=>{let d=Object.getOwnPropertyDescriptor(e.tagName==='SELECT'?HTMLSelectElement.prototype:HTMLInputElement.prototype,'value');d.set.call(e,String(v));e.dispatchEvent(new Event(e.tagName==='SELECT'?'change':'input',{bubbles:true}))};
            [...document.querySelectorAll('nav button')].find(e=>e.textContent.includes('Latent Explorer')).click();""")
            evaluate("waitFor(()=>document.querySelector('[aria-label=\"Explorer model\"]')?.options.length>3)")
            for category, epoch in [('cat',25),('dog',20),('wild',15)]:
                js = """(async()=>{let model=document.querySelector('[aria-label="Explorer model"]');setValue(model,ID);await new Promise(r=>setTimeout(r,100));await waitFor(()=>document.querySelector('img[alt="Ending image"]'));document.querySelectorAll('button').forEach(b=>{if(b.textContent==='Generate sequence')b.click()});await waitFor(()=>document.querySelectorAll('.explorer-grid img').length===8);return {category:document.querySelector('[aria-label="Explorer category"]').value,shape:[document.querySelector('.explorer-grid img').naturalWidth,document.querySelector('.explorer-grid img').naturalHeight],caption:document.querySelector('.explorer-main').innerText}})()""".replace('ID',json.dumps(f'afhq-specialist-{category}-epoch-{epoch}'))
                result = evaluate(js)
                assert result['category'] == category and result['shape'] == [128,128] and f'Epoch {epoch}' in result['caption']
            screenshot = command('Page.captureScreenshot', {'format':'png'})['data']
            (out/'browser-explorer.png').write_bytes(base64.b64decode(screenshot))
            export = evaluate("""(async()=>{
              window.savedBlobs=[];let original=URL.createObjectURL;URL.createObjectURL=function(blob){window.savedBlobs.push(blob);return original.call(URL,blob)};
              let originalClick=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){if(!this.download)return originalClick.call(this)};
              [...document.querySelectorAll('button')].find(b=>b.textContent==='Export JSON').click();
              await waitFor(()=>window.savedBlobs.length===1);let meta=JSON.parse(await window.savedBlobs[0].text());
              let response=await fetch('/api/interpolate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model_id:meta.model_id,class_name:meta.category,seed_a:meta.seed_a,seed_b:meta.seed_b,coefficients:meta.frames.map(f=>f.coefficient)})});
              let reproduced=await response.json();let images=[...document.querySelectorAll('.explorer-grid img')].map(i=>i.src.split(',')[1]);
              [...document.querySelectorAll('button')].find(b=>b.textContent==='Download ZIP').click();await waitFor(()=>window.savedBlobs.length===2);
              let links=[...document.querySelectorAll('.explorer-grid a')];
              return {matches:images.every((v,i)=>v===reproduced.frames[i].png_base64),pngLinks:links.every((a,i)=>a.download===`frame-${String(i+1).padStart(2,'0')}.png` && a.href.split(',')[1]===images[i]),meta,zipType:window.savedBlobs[1].type,zipSize:window.savedBlobs[1].size};
            })()""")
            assert export['matches'] and export['pngLinks'] and export['zipType'] == 'application/zip' and export['zipSize'] > 1000
            assert export['meta']['sha256'] and len(export['meta']['frames']) == 8
            evaluate("""window.realFetch=window.fetch; window.fetch=async (...args)=>{let r=await window.realFetch(...args);if(String(args[0])==='/api/interpolate' && JSON.parse(args[1].body).coefficients[1]===0.2) await new Promise(x=>setTimeout(x,1500)); return r};
            setValue(document.querySelector('[aria-label=Interpolation]'),.2);""")
            time.sleep(.5)
            evaluate("setValue(document.querySelector('[aria-label=Interpolation]'),.8)")
            evaluate("waitFor(()=>document.querySelector('img[alt=\"Interpolated image at 0.80\"]'))")
            time.sleep(2)
            assert evaluate("!!document.querySelector('img[alt=\"Interpolated image at 0.80\"]')")
            evaluate("""window.fetch=async (...args)=>{if(String(args[0])==='/api/interpolate')throw Error('Intentional backend failure');return window.realFetch(...args)};setValue(document.querySelector('[aria-label=Interpolation]'),.4);""")
            evaluate("waitFor(()=>document.querySelector('[role=alert]')?.textContent.includes('Intentional backend failure'))")
            screenshot = command('Page.captureScreenshot', {'format':'png'})['data']
            (out/'browser-failure-handling.png').write_bytes(base64.b64decode(screenshot))
            print('Phase 9 browser: three specialists, native dimensions, sequence, rapid slider and backend failure passed')
        finally:
            if socket: socket.close()
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__': main()
