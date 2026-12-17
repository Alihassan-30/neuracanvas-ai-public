"""Capture and verify the explorer and comparison UI in isolated Chrome."""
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
    out = Path('artifacts/generated/phase9-1')
    out.mkdir(parents=True, exist_ok=True)
    before = os.environ.get('PHASE91_BEFORE') == '1'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        chrome = Path(os.environ['ProgramFiles']) / 'Google/Chrome/Application/chrome.exe'
        process = subprocess.Popen([str(chrome), '--headless=new', '--disable-background-networking', '--no-first-run',
            '--remote-debugging-port=0', '--user-data-dir='+temp, os.environ.get('STUDIO_URL', 'http://127.0.0.1:8008/')],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        socket = None
        try:
            portfile = Path(temp) / 'DevToolsActivePort'
            for _ in range(150):
                if portfile.exists(): break
                time.sleep(.1)
            port = int(portfile.read_text().splitlines()[0])
            socket = websocket.create_connection(json.load(urlopen(f'http://127.0.0.1:{port}/json/list'))[0]['webSocketDebuggerUrl'], suppress_origin=True, timeout=120)
            number = 0
            def command(method, params=None):
                nonlocal number
                number += 1
                socket.send(json.dumps({'id':number, 'method':method, 'params':params or {}}))
                while True:
                    reply = json.loads(socket.recv())
                    if reply.get('id') == number:
                        if 'error' in reply: raise RuntimeError(reply['error'])
                        return reply['result']
            def evaluate(js):
                result = command('Runtime.evaluate', {'expression':js,'returnByValue':True,'awaitPromise':True,'userGesture':True})
                if 'exceptionDetails' in result: raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')
            def screenshot(name):
                (out/name).write_bytes(base64.b64decode(command('Page.captureScreenshot', {'format':'png'})['data']))
            command('Page.enable')
            command('Emulation.setDeviceMetricsOverride', {'width':1440,'height':900,'deviceScaleFactor':1,'mobile':False})
            time.sleep(3)
            evaluate("""window.waitFor=async(p)=>{for(let i=0;i<1200;i++){if(p())return;await new Promise(r=>setTimeout(r,25))}throw Error('timeout '+document.body.innerText)};
              window.setValue=(e,v)=>{let d=Object.getOwnPropertyDescriptor(e.tagName==='SELECT'?HTMLSelectElement.prototype:HTMLInputElement.prototype,'value');d.set.call(e,String(v));e.dispatchEvent(new Event(e.tagName==='SELECT'?'change':'input',{bubbles:true}))};
              [...document.querySelectorAll('nav button')].find(e=>e.textContent.includes('Latent Explorer')).click();""")
            evaluate("waitFor(()=>document.querySelector('[aria-label=\"Explorer model\"]')?.options.length>3)")
            evaluate("""(async()=>{setValue(document.querySelector('[aria-label="Explorer model"]'),'afhq-specialist-cat-epoch-25');await waitFor(()=>document.querySelector('img[alt="Ending image"]'));[...document.querySelectorAll('button')].find(b=>b.textContent==='Generate sequence').click();await waitFor(()=>document.querySelectorAll('.explorer-grid img').length===8)})()""")
            screenshot(('before' if before else 'after')+'-explorer.png')
            if not before:
                details = evaluate("""(async()=>{
                  let buttons=[...document.querySelectorAll('.explorer-image-button')];
                  if(buttons.length!==11)throw Error('Missing image controls');
                  for(let i=0;i<buttons.length;i++){
                    buttons[i].focus();buttons[i].click();await waitFor(()=>document.querySelector('.image-viewer'));
                    let dialog=document.querySelector('.image-viewer');let img=buttons[i].querySelector('img');
                    if(dialog.querySelector('.viewer-stage img').src!==img.src || dialog.querySelector('a[download]').href!==img.src)throw Error('PNG differs '+i);
                    if(!dialog.innerText.includes('SHA-256')||!dialog.innerText.includes('Seeds 42 → 1000'))throw Error('Missing metadata');
                    dialog.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));await waitFor(()=>!document.querySelector('.image-viewer'));
                    if(document.activeElement!==buttons[i])throw Error('Focus not restored '+i);
                  }
                  buttons[1].click();await waitFor(()=>document.querySelector('.image-viewer'));
                  return {focused:document.activeElement.getAttribute('aria-label'),count:buttons.length};
                })()""")
                assert details == {'focused':'Close viewer','count':11}, details
                screenshot('after-viewer.png')
                downloads = Path(temp) / 'downloads'
                downloads.mkdir(exist_ok=True)
                command('Page.setDownloadBehavior', {'behavior':'allow', 'downloadPath':str(downloads)})
                png = evaluate("""(()=>{let a=document.querySelector('.image-viewer a[download]');let result={name:a.download,data:a.href.split(',')[1]};a.click();return result})()""")
                target = downloads / png['name']
                for _ in range(100):
                    if target.exists(): break
                    time.sleep(.05)
                assert target.read_bytes() == base64.b64decode(png['data']), 'Downloaded PNG bytes changed'
                focus = evaluate("""(()=>{let d=document.querySelector('.image-viewer');let first=d.querySelector('button'),last=d.querySelector('a[download]');last.focus();d.dispatchEvent(new KeyboardEvent('keydown',{key:'Tab',bubbles:true,cancelable:true}));let forward=document.activeElement===first;first.focus();d.dispatchEvent(new KeyboardEvent('keydown',{key:'Tab',shiftKey:true,bubbles:true,cancelable:true}));return forward && document.activeElement===last})()""")
                assert focus, 'Focus did not stay inside the dialog'
                result = evaluate("""(async()=>{let dialog=document.querySelector('.image-viewer'), image=dialog.querySelector('.viewer-stage img');
                  let start=image.src;dialog.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight',bubbles:true}));await waitFor(()=>image.src!==start);
                  dialog.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true}));await waitFor(()=>image.src===start);
                  [...dialog.querySelectorAll('button')].find(b=>b.textContent==='Native 1:1').click();await waitFor(()=>image.getBoundingClientRect().width===128);
                  let native=image.getBoundingClientRect().width;dialog.querySelector('[aria-label="Zoom in"]').click();await waitFor(()=>image.getBoundingClientRect().width>native);let zoomed=image.getBoundingClientRect().width;
                  dialog.querySelector('[aria-label="Zoom out"]').click();await waitFor(()=>Math.abs(image.getBoundingClientRect().width-native)<1);
                  [...dialog.querySelectorAll('button')].find(b=>b.textContent==='Fit to screen').click();await waitFor(()=>image.classList.contains('viewer-fit'));
                  let style=getComputedStyle(image), box=image.getBoundingClientRect(), stage=dialog.querySelector('.viewer-stage').getBoundingClientRect();
                  return {native,zoomed,fit:style.objectFit,fitWidth:box.width,stageWidth:stage.width,fitHeight:box.height,stageHeight:stage.height};})()""")
                assert result['native']==128 and result['zoomed']>128 and result['fit']=='contain' and result['fitWidth']<=result['stageWidth']+1 and result['fitHeight']<=result['stageHeight']+1, result
                evaluate("document.querySelector('[aria-label=\"Enter fullscreen\"]').click()")
                evaluate("waitFor(()=>document.fullscreenElement?.classList.contains('image-viewer'))")
                evaluate("document.querySelector('[aria-label=\"Exit fullscreen\"]').click()")
                evaluate("waitFor(()=>!document.fullscreenElement)")
                evaluate("document.querySelector('[aria-label=\"Close viewer\"]').click()")
                for width,height in ((1920,1080),(1440,900),(1280,800),(1024,768),(390,844)):
                    command('Emulation.setDeviceMetricsOverride', {'width':width,'height':height,'deviceScaleFactor':1,'mobile':False})
                    result=evaluate("""(()=>{let figures=[...document.querySelectorAll('.explorer-previews figure')].map(x=>x.getBoundingClientRect());return {overflow:document.documentElement.scrollWidth>innerWidth,primary:figures[1].width,endpoints:[figures[0].width,figures[2].width]}})()""")
                    assert not result['overflow'] and result['primary']>=max(result['endpoints']), (width,result)
                command('Emulation.setDeviceMetricsOverride', {'width':1440,'height':900,'deviceScaleFactor':1,'mobile':False})
            evaluate("""(async()=>{[...document.querySelectorAll('nav button')].find(e=>e.textContent==='Studio').click();await waitFor(()=>document.querySelector('select[aria-label=Model]'));setValue(document.querySelector('select[aria-label=Model]'),'afhq-specialist-cat');await waitFor(()=>document.body.innerText.includes('Compare original and optimized'));let c=[...document.querySelectorAll('input[type=checkbox]')].find(x=>x.parentElement.textContent.includes('Compare original'));if(!c.checked)c.click();setValue(document.querySelector('input[aria-label="Image count"]'),1);setValue(document.querySelector('input[aria-label=Seed]'),42);document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.comparison-grid .image-card').length===2&&!document.querySelector('.generate-button').disabled)})()""")
            screenshot(('before' if before else 'after')+'-comparison.png')
            if not before:
                checked=evaluate("""(async()=>{let cards=[...document.querySelectorAll('.comparison-grid .image-card')], sizes=cards.map(c=>{let r=c.querySelector('img').getBoundingClientRect();return [r.width,r.height,getComputedStyle(c.querySelector('img')).objectFit]});
                  for(let i=0;i<2;i++){let button=cards[i].querySelector('.image-card-media'), src=button.querySelector('img').src;button.focus();button.click();await waitFor(()=>document.querySelector('.image-viewer'));let dialog=document.querySelector('.image-viewer');if(dialog.querySelector('img').src!==src||dialog.querySelector('a[download]').href!==src||!dialog.innerText.includes('Epoch'))throw Error('comparison identity');dialog.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape',bubbles:true}));await waitFor(()=>!document.querySelector('.image-viewer'));if(document.activeElement!==button)throw Error('comparison focus');}
                  return sizes;})()""")
                assert abs(checked[0][0]-checked[1][0])<1 and all(abs(x[0]-x[1])<1 and x[2]=='contain' for x in checked), checked
                for width,height in ((1920,1080),(1440,900),(1280,800),(1024,768),(390,844)):
                    command('Emulation.setDeviceMetricsOverride', {'width':width,'height':height,'deviceScaleFactor':1,'mobile':False})
                    result=evaluate("""(()=>{let cards=[...document.querySelectorAll('.comparison-grid .image-card-media')].map(x=>x.getBoundingClientRect());return {overflow:document.documentElement.scrollWidth>innerWidth,stacked:cards[1].top>cards[0].bottom,widths:cards.map(x=>x.width)}})()""")
                    assert not result['overflow'] and abs(result['widths'][0]-result['widths'][1])<1 and (width!=390 or result['stacked']), (width,result)
                print('Viewer clicks, metadata, source PNGs, focus, keyboard, zoom, fullscreen and responsive comparison passed')
            print('Captured', 'before' if before else 'after', 'screenshots')
        finally:
            if socket: socket.close()
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__': main()
