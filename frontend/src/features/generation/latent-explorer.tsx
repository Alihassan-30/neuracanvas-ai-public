import {useEffect, useRef, useState} from "react";
import {PageTitle} from "../../app/shell";
import {ImageViewer, type ViewerImage} from "../../components/ui/image-viewer";

type Model = {id:string; display_name:string; classes:string[]; latent_dim:number; domain?:string};
type Frame = {coefficient:number; png_base64:string};
type Result = {model_id:string; model_name:string; sha256:string; training_epoch:number|null; category:string; seed_a:number; seed_b:number; latent_dim:number; method:string; image_shape:number[]; duration_seconds:number; frames:Frame[]};
const validSeed = (s:string) => /^\d+$/.test(s) && Number(s) <= 4294967295;
const dataUrl = (f:Frame) => `data:image/png;base64,${f.png_base64}`;
function download(data:Blob, filename:string) {const url=URL.createObjectURL(data); const a=document.createElement("a"); a.href=url; a.download=filename; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);}

export function LatentExplorer({models}:{models:Model[]}) {
  const choices=models.filter(m => (m.domain ?? "animals") === "animals" && m.latent_dim === 128);
  const [id,setId]=useState(""); const selected=choices.find(m=>m.id===id) ?? choices[0];
  const [category,setCategory]=useState(""); const actualCategory=selected?.classes.includes(category) ? category : selected?.classes[0];
  const [a,setA]=useState("42"); const [b,setB]=useState("1000"); const [t,setT]=useState(0.5); const [count,setCount]=useState(8);
  const [preview,setPreview]=useState<Result>(); const [sequence,setSequence]=useState<Result>(); const [error,setError]=useState(""); const [loading,setLoading]=useState(false); const [busy,setBusy]=useState(false);
  const [viewer,setViewer]=useState<{images:ViewerImage[]; index:number}>();
  const serial=useRef(0); const seqSerial=useRef(0); const active=useRef<AbortController | null>(null);
  const ready=!!selected && !!actualCategory && validSeed(a) && validSeed(b);
  async function invoke(coefficients:number[], signal:AbortSignal):Promise<Result> {
    const response=await fetch("/api/interpolate",{method:"POST",headers:{"Content-Type":"application/json"},signal,body:JSON.stringify({model_id:selected!.id,class_name:actualCategory,seed_a:Number(a),seed_b:Number(b),coefficients})});
    if (!response.ok) {const body=await response.json().catch(()=>({})); throw Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);}
    return response.json();
  }
  useEffect(()=>{
    const n=++serial.current; const controller=new AbortController(); setPreview(undefined); setError("");
    if (!ready) {setLoading(false); return ()=>controller.abort();}
    setLoading(true);
    const timer=setTimeout(()=>{void invoke([0,t,1],controller.signal).then(r=>{if(n===serial.current) setPreview(r);}).catch(e=>{if(!controller.signal.aborted && n===serial.current) setError(e instanceof Error ? e.message : "Preview failed");}).finally(()=>{if(n===serial.current) setLoading(false);});},250);
    return ()=>{clearTimeout(timer); controller.abort();};
  },[selected?.id,actualCategory,a,b,t]);
  useEffect(()=>{setSequence(undefined); active.current?.abort(); seqSerial.current++; setBusy(false);},[selected?.id,actualCategory,a,b,count]);
  useEffect(()=>()=>{active.current?.abort();},[]);
  async function generate() {
    if(!ready) return; active.current?.abort(); const controller=new AbortController(); active.current=controller; const n=++seqSerial.current; setBusy(true); setError("");
    try {const r=await invoke(Array.from({length:count},(_,i)=>i/(count-1)),controller.signal); if(n===seqSerial.current) setSequence(r);}
    catch(e){if(!controller.signal.aborted && n===seqSerial.current) setError(e instanceof Error ? e.message : "Sequence failed");}
    finally{if(n===seqSerial.current) setBusy(false);}
  }
  const randomize=(set:(s:string)=>void)=>{const value=new Uint32Array(1); crypto.getRandomValues(value); set(String(value[0]));};
  async function zip() {if(!sequence) return; try {const response=await fetch("/api/export/zip",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({images:sequence.frames.map((f,i)=>({filename:`frame-${String(i+1).padStart(2,"0")}.png`,png_base64:f.png_base64}))})}); if(!response.ok) throw Error("ZIP export failed"); download(await response.blob(),"latent-sequence.zip");} catch(e){setError(e instanceof Error ? e.message : "ZIP export failed");}}
  function json() {if(!sequence) return; const {frames,...metadata}=sequence; download(new Blob([JSON.stringify({...metadata,frames:frames.map((f,i)=>({filename:`frame-${String(i+1).padStart(2,"0")}.png`,coefficient:f.coefficient}))},null,2)],{type:"application/json"}),"latent-sequence.json");}
  function openViewer(result:Result, index:number, isPreview:boolean) {
    const images = result.frames.map((frame,i) => ({url:dataUrl(frame), title:isPreview ? ["Starting image", `Interpolated image at ${frame.coefficient.toFixed(2)}`, "Ending image"][i] : `Frame ${i+1} · t = ${frame.coefficient.toFixed(3)}`,
      details:`${result.category} · Seeds ${result.seed_a} → ${result.seed_b} · t = ${frame.coefficient} · Epoch ${result.training_epoch ?? "—"} · Native ${result.image_shape[1]} × ${result.image_shape[0]}`,
      identity:`${result.model_name} · ${result.model_id} · SHA-256 ${result.sha256}`, filename:`${result.model_id}-${result.category}-t-${frame.coefficient}.png`, width:result.image_shape[1], height:result.image_shape[0]}));
    setViewer({images,index});
  }
  return <div className="page"><PageTitle eyebrow="CREATE / EXPLORE" title="Latent Explorer" description="Move between two seeded latent vectors. Every frame is generated by the selected model."/>
    <div className="studio-layout"><section className="settings-panel"><h2>Interpolation settings</h2><br/>
      <label className="field-label">MODEL<select aria-label="Explorer model" value={selected?.id ?? ""} onChange={e=>setId(e.target.value)}>{choices.map(m=><option value={m.id} key={m.id}>{m.display_name}</option>)}</select></label>
      <label className="field-label">CATEGORY<select aria-label="Explorer category" value={actualCategory ?? ""} onChange={e=>setCategory(e.target.value)}>{selected?.classes.map(c=><option key={c} value={c}>{c}</option>)}</select></label>
      <label className="field-label">STARTING SEED<input aria-label="Starting seed" type="number" min="0" max="4294967295" value={a} onChange={e=>setA(e.target.value)}/></label><button className="button secondary" onClick={()=>randomize(setA)}>Randomize start</button><br/><br/>
      <label className="field-label">ENDING SEED<input aria-label="Ending seed" type="number" min="0" max="4294967295" value={b} onChange={e=>setB(e.target.value)}/></label><button className="button secondary" onClick={()=>randomize(setB)}>Randomize end</button><br/><br/>
      <label className="field-label">SEQUENCE LENGTH<select aria-label="Sequence length" value={count} onChange={e=>setCount(Number(e.target.value))}>{Array.from({length:14},(_,i)=>i+3).map(n=><option key={n}>{n}</option>)}</select></label>
      {!ready && <p role="alert">Choose a model and enter seeds from 0 to 4294967295.</p>}
      <button className="button primary" disabled={!ready || busy} onClick={()=>void generate()}>{busy ? "Generating sequence…" : "Generate sequence"}</button>
    </section><section className="panel explorer-main"><h2>Explore the space</h2><p className="hint">Linear interpolation · native model output · no image blending</p>
      <label className="explorer-slider">Interpolation: {t.toFixed(2)}<input aria-label="Interpolation" type="range" min="0" max="1" step="0.01" value={t} onChange={e=>setT(Number(e.target.value))}/></label>
      {loading && <p role="status">Generating preview…</p>}{error && <p role="alert">{error}</p>}
      {preview && <div className="explorer-previews">{preview.frames.map((f,i)=><figure key={i}><button className="explorer-image-button" aria-label={`Expand ${["starting image", "interpolated image", "ending image"][i]}`} onClick={()=>openViewer(preview,i,true)}><img src={dataUrl(f)} alt={["Starting image",`Interpolated image at ${t.toFixed(2)}`,"Ending image"][i]}/></button><figcaption>{["Start",`t = ${t.toFixed(2)}`,"End"][i]}</figcaption></figure>)}</div>}
      {sequence && <><div className="explorer-actions"><h2>Generated sequence</h2><button className="button secondary" onClick={()=>void zip()}>Download ZIP</button><button className="button secondary" onClick={json}>Export JSON</button></div><p className="hint">{sequence.model_name} · Epoch {sequence.training_epoch ?? "—"} · SHA-256 {sequence.sha256.slice(0,12)} · {sequence.image_shape[1]} × {sequence.image_shape[0]}</p><div className="explorer-grid">{sequence.frames.map((f,i)=><figure key={i}><button className="explorer-image-button" aria-label={`Expand frame ${i+1}`} onClick={()=>openViewer(sequence,i,false)}><img src={dataUrl(f)} alt={`Frame ${i+1}, t ${f.coefficient}`}/></button><figcaption>t = {f.coefficient.toFixed(3)} <a href={dataUrl(f)} download={`frame-${String(i+1).padStart(2,"0")}.png`}>PNG</a></figcaption></figure>)}</div></>}
    </section></div>{viewer && <ImageViewer images={viewer.images} initialIndex={viewer.index} onClose={()=>setViewer(undefined)}/>}</div>;
}
