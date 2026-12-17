"""Capture and verify the Phase 5.1 UI on the actual local application."""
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
    output = Path(__file__).resolve().parents[2] / "artifacts/generated/phase5_1"
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        chrome = Path(os.environ["ProgramFiles"]) / "Google/Chrome/Application/chrome.exe"
        process = subprocess.Popen([str(chrome), "--headless=new", "--disable-background-networking", "--no-first-run",
                                    "--remote-debugging-port=0", "--user-data-dir=" + temp,
                                    os.environ.get("STUDIO_URL", "http://127.0.0.1:8000/")],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        socket = None
        try:
            path = Path(temp) / "DevToolsActivePort"
            for _ in range(150):
                if path.exists(): break
                time.sleep(.1)
            port = int(path.read_text().splitlines()[0])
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

            def screenshot(name, full=False):
                params = {"format": "png", "captureBeyondViewport": full}
                if full:
                    size = command("Page.getLayoutMetrics")["cssContentSize"]
                    params["clip"] = {"x": 0, "y": 0, "width": size["width"], "height": size["height"], "scale": 1}
                (output / name).write_bytes(base64.b64decode(command("Page.captureScreenshot", params)["data"]))

            command("Page.enable")
            viewport(1440, 900)
            for _ in range(100):
                try:
                    if evaluate("document.readyState === 'complete' && location.href.startsWith('http')"): break
                except RuntimeError: pass
                time.sleep(.1)
            evaluate("""window.waitFor=async(p)=>{for(let i=0;i<500;i++){await new Promise(r=>setTimeout(r,30));if(p())return;}throw Error('Timeout: '+document.body.innerText)};
                window.go=(name)=>[...document.querySelectorAll('nav button')].find(b=>b.textContent.trim()===name).click();
                window.setNumber=(el,value)=>{Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(el,String(value));el.dispatchEvent(new Event('input',{bubbles:true}))};""")
            evaluate("waitFor(()=>document.body.innerText.includes('Local backend online') && document.querySelector('select[aria-label=Model]'))")
            screenshot("studio-empty.png")
            contrast = evaluate("""(()=>{
                const rgb=x=>x.match(/[\\d.]+/g).slice(0,3).map(Number).map(v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4});
                const lum=x=>{const [r,g,b]=rgb(x);return .2126*r+.7152*g+.0722*b};
                const ratio=(fg,bg)=>{let a=lum(fg),b=lum(bg);if(a<b)[a,b]=[b,a];return (a+.05)/(b+.05)};
                const background=el=>{while(el){const color=getComputedStyle(el).backgroundColor;if(color!=='rgba(0, 0, 0, 0)' && color!=='transparent')return color;el=el.parentElement}return 'rgb(255, 255, 255)'};
                const pairs=[['.field-label','.settings-panel'],['.model-summary','.settings-panel'],['.page-title p','.page'],['.nav-item','.sidebar']];
                return pairs.map(([fg,bg])=>({fg,ratio:ratio(getComputedStyle(document.querySelector(fg)).color,background(document.querySelector(bg)))}));
            })()""")
            assert all(item["ratio"] >= 4.5 for item in contrast), contrast
            print("Text contrast checks:", contrast, flush=True)
            evaluate("document.querySelector('nav button').focus()")
            command("Input.dispatchKeyEvent", {"type": "keyDown", "key": "Tab", "code": "Tab", "windowsVirtualKeyCode": 9})
            command("Input.dispatchKeyEvent", {"type": "keyUp", "key": "Tab", "code": "Tab", "windowsVirtualKeyCode": 9})
            assert evaluate("document.activeElement.matches('nav button') && getComputedStyle(document.activeElement).outlineStyle !== 'none'")
            result = evaluate("""(async()=>{
                const input=document.querySelector('input[aria-label="Image count"]');setNumber(input,17);await new Promise(r=>setTimeout(r,30));const invalid=!document.querySelector('form').checkValidity();
                setNumber(input,3);await new Promise(r=>setTimeout(r,30));const custom=document.querySelector('form').checkValidity();
                const model=document.querySelector('select[aria-label=Model]');model.value='afhq-r1-128';model.dispatchEvent(new Event('change',{bubbles:true}));
                return {invalid,custom};
            })()""")
            assert result == {"invalid": True, "custom": True}
            for count, name in ((1, "studio-one.png"), (4, "studio-four.png"), (16, "studio-sixteen.png")):
                evaluate(f"""(async()=>{{[...document.querySelectorAll('.count-presets button')].find(b=>b.textContent==='{count}').click();await new Promise(r=>setTimeout(r,30));document.querySelector('form').requestSubmit();await waitFor(()=>document.querySelectorAll('.image-card').length==={count} && !document.querySelector('.generate-button').disabled);}})()""")
                assert evaluate(f"document.querySelector('.gallery-grid').dataset.count === '{count}'")
                screenshot(name, full=count == 16)
                if count == 4:
                    evaluate("document.querySelector('.image-card-media').click()")
                    evaluate("waitFor(()=>document.querySelector('[role=dialog] img')?.complete)")
                    assert evaluate("document.querySelector('[role=dialog]').innerText.includes('SHA-256') && document.querySelector('[role=dialog] img').naturalWidth===128")
                    screenshot("expanded-preview.png")
                    evaluate("document.querySelector('[aria-label="+json.dumps('Close preview')+"]').click()")
            for name, needle in (("Overview", "Recent activity"), ("Gallery", "current session"), ("Models", "MODEL REGISTRY"), ("Analytics", "Training loss"), ("Settings", "Appearance & preview")):
                evaluate(f"go({json.dumps(name)})")
                evaluate(f"waitFor(()=>document.body.innerText.toLowerCase().includes({json.dumps(needle.lower())}))")
                screenshot(name.lower() + ".png")
            evaluate("go('Studio')")
            for width, height in ((1920,1080),(1440,900),(1280,800),(1024,768)):
                viewport(width, height)
                evaluate("new Promise(r=>setTimeout(r,100))")
                assert evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (width, height)
                screenshot(f"viewport-{width}x{height}.png")
            print("Presets, custom validation, contrast, keyboard focus and four viewports passed", flush=True)
        finally:
            if socket:
                try: socket.send(json.dumps({"id": 9999, "method": "Browser.close"})); socket.close()
                except OSError: pass
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.terminate(); process.wait(timeout=5)


if __name__ == "__main__":
    main()
