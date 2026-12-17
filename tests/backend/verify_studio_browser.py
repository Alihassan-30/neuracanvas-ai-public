"""Exercise the real local studio and capture screenshots with headless Chrome."""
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
    url = os.environ.get("STUDIO_URL", "http://127.0.0.1:8000/")
    output = Path(__file__).resolve().parents[2] / "artifacts/generated/phase5"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
        process = subprocess.Popen([str(chrome), "--headless=new", "--disable-background-networking", "--no-first-run",
                                    "--remote-debugging-port=0", "--user-data-dir=" + temp, url],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        socket = None
        try:
            port_file = Path(temp) / "DevToolsActivePort"
            for _ in range(150):
                if port_file.exists(): break
                time.sleep(.1)
            port = int(port_file.read_text().splitlines()[0])
            pages = json.load(urlopen(f"http://127.0.0.1:{port}/json/list"))
            socket = websocket.create_connection(next(p for p in pages if p["type"] == "page")["webSocketDebuggerUrl"], suppress_origin=True, timeout=90)
            sequence = 0

            def command(method, params=None):
                nonlocal sequence
                sequence += 1
                socket.send(json.dumps({"id": sequence, "method": method, "params": params or {}}))
                while True:
                    reply = json.loads(socket.recv())
                    if reply.get("id") == sequence:
                        if "error" in reply: raise RuntimeError(reply["error"])
                        return reply["result"]

            def evaluate(expression):
                result = command("Runtime.evaluate", {"expression": expression, "returnByValue": True, "awaitPromise": True})
                if "exceptionDetails" in result: raise RuntimeError(result["exceptionDetails"])
                return result["result"].get("value")

            def viewport(width, height):
                command("Emulation.setDeviceMetricsOverride", {"width": width, "height": height, "deviceScaleFactor": 1, "mobile": False})

            def screenshot(name):
                data = command("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})["data"]
                (output / name).write_bytes(base64.b64decode(data))

            viewport(1440, 1000)
            command("Page.enable")
            command("Network.enable")
            command("Network.setBlockedURLs", {"urls": ["https://*"]})
            for _ in range(100):
                try:
                    if evaluate("document.readyState === 'complete' && location.href.startsWith('http')"): break
                except RuntimeError:
                    pass
                time.sleep(.1)
            evaluate("""window.waitFor=async(p)=>{for(let i=0;i<500;i++){await new Promise(r=>setTimeout(r,30));if(p())return;}throw Error('Timeout: '+document.body.innerText)};
                window.setNumber=(field,value)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(field,String(value));field.dispatchEvent(new Event('input',{bubbles:true}))};
                window.go=(name)=>[...document.querySelectorAll('nav button')].find(b=>b.textContent.trim()===name).click();""")
            evaluate("waitFor(()=>document.body.innerText.includes('Local backend online') && document.querySelector('select[aria-label=Model]'))")
            screenshot("after-studio-empty.png")
            batch = evaluate("""(async()=>{
                const results=[];
                for(const [id,width] of [['afhq-diffaugment-64',64],['afhq-r1-128',128]]){
                    const select=document.querySelector('select[aria-label=Model]');select.value=id;select.dispatchEvent(new Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,50));
                    for(const category of ['cat','dog','wild']){
                        const radio=[...document.querySelectorAll('input[name=class]')].find(x=>x.nextElementSibling.textContent===category);radio.click();
                        for(const count of [1,2,4,8,16]){
                            const seed=100+count;setNumber(document.querySelector('input[aria-label="Image count"]'),count);setNumber(document.querySelector('input[aria-label=Seed]'),seed);
                            document.querySelector('form').requestSubmit();
                            await waitFor(()=>document.querySelectorAll('.image-card').length===count && document.querySelector('.image-card img')?.alt===`${category}, seed ${seed}` && !document.querySelector('.generate-button').disabled);
                            const img=document.querySelector('.image-card img');if(img.naturalWidth!==width)throw Error('incorrect dimensions');
                            const response=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model_id:id,class_name:category,seed})});
                            const a=new Uint8Array(await (await fetch(img.src)).arrayBuffer()),b=new Uint8Array(await response.arrayBuffer());
                            if(a.length!==b.length || !a.every((v,i)=>v===b[i]))throw Error('image mismatch');
                            results.push(`${id}/${category}/${count}`);
                        }
                    }
                }
                return results;
            })()""")
            assert len(batch) == 30
            print("Both models, three categories and five batch sizes matched individual PNGs", flush=True)
            family = evaluate("""(async()=>{
                const results=[];const select=document.querySelector('select[aria-label=Model]');
                if (![...select.options].some(o=>o.value==='afhq-specialists')) return results;
                select.value='afhq-specialists';select.dispatchEvent(new Event('change',{bubbles:true}));
                await new Promise(r=>setTimeout(r,50));
                for(const category of ['cat','dog','wild']){
                    const radio=[...document.querySelectorAll('input[name=class]')].find(x=>x.nextElementSibling.textContent===category);
                    if(!radio) continue;radio.click();await new Promise(r=>setTimeout(r,50));
                    setNumber(document.querySelector('input[aria-label="Image count"]'),1);setNumber(document.querySelector('input[aria-label=Seed]'),42);
                    document.querySelector('form').requestSubmit();
                    await waitFor(()=>document.querySelectorAll('.image-card').length===1 && document.querySelector('.image-card img')?.alt===`${category}, seed 42` && !document.querySelector('.generate-button').disabled);
                    const img=document.querySelector('.image-card img');if(img.naturalWidth!==128)throw Error('incorrect native dimensions');
                    const response=await fetch('/api/generate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model_id:'afhq-specialists',class_name:category,seed:42})});
                    if(!response.ok || response.headers.get('X-Model-ID')!==`afhq-specialist-${category}`)throw Error('family route failed');
                    const a=new Uint8Array(await (await fetch(img.src)).arrayBuffer()),b=new Uint8Array(await response.arrayBuffer());
                    if(a.length!==b.length||!a.every((v,i)=>v===b[i]))throw Error('family PNG mismatch');
                    if(!document.querySelector('.image-card').innerText.toLowerCase().includes('specialist'))throw Error('missing caption');
                    results.push(category);
                }return results;
            })()""")
            assert set(family) == {m["classes"][0] for m in json.load(urlopen(url.rstrip('/') + '/api/models')) if m.get("family") == "afhq-specialists"}, family
            print("Specialist family browser routing passed:", family, flush=True)
            automatic = evaluate("""(async()=>{
                const mode=document.querySelector('select[aria-label="Seed mode"]');mode.value='automatic';mode.dispatchEvent(new Event('change',{bubbles:true}));
                setNumber(document.querySelector('input[aria-label="Image count"]'),2);await new Promise(r=>setTimeout(r,50));
                const old=window.fetch;let calls=0;window.fetch=(u,o)=>{if(String(u).startsWith('/api/generate'))calls++;return old(u,o)};
                document.querySelector('form').requestSubmit();document.querySelector('form').requestSubmit();
                await waitFor(()=>document.querySelectorAll('.image-card').length===2 && !document.querySelector('.generate-button').disabled);
                const seeds=[...document.querySelectorAll('.image-card img')].map(x=>x.alt);window.fetch=old;
                const random=document.querySelector('[aria-label="Randomize seed"]');random.click();await waitFor(()=>mode.value==='manual');
                return {calls,seeds,random:document.querySelector('input[aria-label=Seed]').value};
            })()""")
            assert automatic["calls"] == 1 and len(set(automatic["seeds"])) == 2 and automatic["random"], automatic
            print("Automatic/random seeds and overlapping-request protection passed", flush=True)
            evaluate("""(async()=>{setNumber(document.querySelector('input[aria-label="Image count"]'),4);setNumber(document.querySelector('input[aria-label=Seed]'),42);document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.image-card').length===4 && document.querySelector('.image-card img')?.alt.includes('seed 42') && !document.querySelector('.generate-button').disabled)})()""")
            screenshot("after-studio-desktop.png")
            preview = evaluate("""(async()=>{
                const original=document.querySelector('.image-card img').src;document.querySelector('.image-card-media').focus();document.querySelector('.image-card-media').click();
                await waitFor(()=>document.querySelector('[role=dialog] img')?.complete);
                const img=document.querySelector('[role=dialog] img');const width=img.naturalWidth;
                const smooth=getComputedStyle(img).imageRendering;const select=document.querySelector('select[aria-label="Preview size"]');select.value='native';select.dispatchEvent(new Event('change',{bubbles:true}));
                await new Promise(r=>setTimeout(r,50));const rendered=img.getBoundingClientRect().width;
                document.querySelector('.preview-controls input[type=checkbox]').click();await new Promise(r=>setTimeout(r,50));const pixel=getComputedStyle(img).imageRendering;
                const download=document.querySelector('[role=dialog] a[download]').download;
                document.querySelector('[aria-label="Close preview"]').click();
                await waitFor(()=>!document.querySelector('[role=dialog]'));
                const focusReturned=document.activeElement.classList.contains('image-card-media');
                document.querySelector('.card-actions button').click();await waitFor(()=>!document.querySelector('.generate-button').disabled && document.querySelector('.image-card img')?.src===original);
                return {width,smooth,rendered,pixel,download,focusReturned};
            })()""")
            assert preview["width"] == 128 and preview["rendered"] == 128 and preview["smooth"] != "pixelated" and preview["pixel"] == "pixelated" and preview["download"].endswith('.png') and preview["focusReturned"], preview
            print("Preview, PNG download, pixel inspection and exact regeneration passed", flush=True)
            exports = evaluate("""(async()=>{
                const downloads=[];const create=URL.createObjectURL;const click=HTMLAnchorElement.prototype.click;
                URL.createObjectURL=(blob)=>{downloads.push(blob);return create(blob)};HTMLAnchorElement.prototype.click=function(){};
                [...document.querySelectorAll('button')].find(x=>x.textContent.includes('Download ZIP')).click();await waitFor(()=>downloads.length===1);
                const zip=[...new Uint8Array(await downloads[0].arrayBuffer()).slice(0,4)];
                [...document.querySelectorAll('button')].find(x=>x.textContent.includes('Export JSON')).click();await waitFor(()=>downloads.length===2);
                const metadata=JSON.parse(await downloads[1].text());URL.createObjectURL=create;HTMLAnchorElement.prototype.click=click;
                return {zip,count:metadata.length,seed:metadata[0].seed};
            })()""")
            assert exports == {"zip": [80, 75, 3, 4], "count": 4, "seed": 42}, exports
            evaluate("""(async()=>{document.querySelector('details summary').click();document.querySelector('details input[type=checkbox]').click();await waitFor(()=>[...document.querySelector('select[aria-label=Model]').options].some(o=>o.value==='afhq-r1-128-epoch-60'));const s=document.querySelector('select[aria-label=Model]');s.value='afhq-r1-128-epoch-60';s.dispatchEvent(new Event('change',{bubbles:true}));await waitFor(()=>document.body.innerText.includes('Epoch 60'));setNumber(document.querySelector('input[aria-label="Image count"]'),1);setNumber(document.querySelector('input[aria-label=Seed]'),49);document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.image-card').length===1 && document.querySelector('.image-card img')?.alt.includes('seed 49') && !document.querySelector('.generate-button').disabled);if(!document.querySelector('.image-card').innerText.includes('epoch 60'))throw Error('wrong checkpoint');s.value='afhq-r1-128';s.dispatchEvent(new Event('change',{bubbles:true}));await new Promise(r=>setTimeout(r,50));setNumber(document.querySelector('input[aria-label="Image count"]'),4);setNumber(document.querySelector('input[aria-label=Seed]'),42);document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.image-card').length===4 && document.querySelector('.image-card img')?.alt.includes('seed 42') && !document.querySelector('.generate-button').disabled);})()""")
            evaluate("""(async()=>{go('Overview');await waitFor(()=>document.body.innerText.includes('Recent activity'));})()""")
            screenshot("after-overview.png")
            evaluate("""(async()=>{go('Models');await waitFor(()=>document.body.innerText.includes('INTERNAL RESEARCH'));})()""")
            screenshot("after-models.png")
            evaluate("""(async()=>{go('Analytics');await waitFor(()=>document.querySelector('.chart polyline'));})()""")
            screenshot("after-analytics.png")
            evaluate("""(async()=>{go('Gallery');await waitFor(()=>document.querySelectorAll('.image-card').length===4);go('History');await waitFor(()=>document.querySelector('tbody button'));document.querySelector('tbody button').click();await waitFor(()=>document.body.innerText.includes('Image studio') && document.querySelector('.image-card'));})()""")
            evaluate("""(async()=>{go('History');await waitFor(()=>document.body.innerText.includes('Clear history'));window.confirm=()=>true;[...document.querySelectorAll('button')].find(x=>x.textContent==='Clear history').click();await waitFor(()=>document.body.innerText.includes('No saved generation history yet.'));go('Settings');await waitFor(()=>document.body.innerText.includes('Compact navigation'));document.querySelector('.setting-row input[type=checkbox]').click();await waitFor(()=>document.querySelector('.app-shell').classList.contains('sidebar-collapsed'));})()""")
            print("Navigation, history regeneration/clearing, analytics and settings passed", flush=True)
            assert evaluate("performance.getEntriesByType('resource').filter(x=>/^https?:/.test(x.name) && new URL(x.name).origin!==location.origin).length") == 0
            print("No external browser resources; local generation passed with HTTPS blocked", flush=True)
            evaluate("go('Studio')")
            viewport(1024, 768); screenshot("after-laptop.png")
            viewport(390, 844); screenshot("after-small.png")
            assert evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Small viewport has horizontal overflow"
            blocked = command("Page.addScriptToEvaluateOnNewDocument", {"source": "const oldFetch=window.fetch;window.fetch=(u,o)=>String(u).startsWith('/api/')?Promise.reject(new TypeError('offline')):oldFetch(u,o);"})["identifier"]
            command("Page.reload", {"ignoreCache": True})
            evaluate("new Promise(r=>setTimeout(r,1000))")
            offline_text = evaluate("document.body.innerText")
            assert "Backend unavailable" in offline_text, offline_text
            command("Page.removeScriptToEvaluateOnNewDocument", {"identifier": blocked})
            print("Responsive viewports and backend failure state passed", flush=True)
        finally:
            if socket:
                try: socket.send(json.dumps({"id": 9999, "method": "Browser.close"})); socket.close()
                except OSError: pass
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.terminate(); process.wait(timeout=5)


if __name__ == "__main__":
    main()
