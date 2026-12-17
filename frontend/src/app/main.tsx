import { FormEvent, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import "@fontsource/inter/latin-400.css";
import "@fontsource/inter/latin-500.css";
import "@fontsource/inter/latin-600.css";
import "@fontsource/inter/latin-700.css";
import { ArrowDownToLine, ArrowRight, Check, ChevronDown, Download, Image as ImageIcon, Layers3, Maximize2, PanelLeftClose, PanelLeftOpen, RefreshCw, Shuffle, SlidersHorizontal, Sparkles, X } from "lucide-react";
import { Shell, PageTitle, SectionTitle, type Page } from "./shell";
import { LatentExplorer } from "../features/generation/latent-explorer";
import { ImageViewer, type ViewerImage } from "../components/ui/image-viewer";
import "../styles/studio.css";
import "../styles/image-viewer.css";

type ModelInfo = { id: string; classes: string[]; image_shape: number[]; latent_dim: number; display_name: string; training_epoch: number | null; sha256: string; release_status: string; domain?: string; family?: string | null; category?: string | null; comparison_role?: string | null; architecture?: string; dataset?: string; training_config?: Record<string, unknown>; evaluation?: {protocol: string; classes: Record<string, {kid: number}>} | null };
type Metric = {epoch: number; g_loss: number; d_loss: number; seconds: number};
type Sample = { url: string; name: string; seed: number; modelName: string; modelId: string; sha256: string; epoch: number | null; modelVersion?: string | number | null; domain?: string; imageShape: number[]; timestamp: string; duration: number };
type HistoryEntry = Omit<Sample, "url">;
const filename = (s: Sample) => `${s.modelId}-${s.name}-${s.seed}.png`;
function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob); const link = document.createElement("a");
  link.href = url; link.download = name; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function apiError(response: Response) {
  const body = await response.json().catch(() => ({}));
  return typeof body.detail === "string" ? body.detail : `Request failed (${response.status}).`;
}

function LossChart({rows}: {rows: Metric[]}) {
  const valid = rows.filter(row => Number.isFinite(row.g_loss) && Number.isFinite(row.d_loss));
  if (!valid.length) return <div className="empty-inline">No loss data available.</div>;
  const max = Math.max(...valid.flatMap(row => [row.g_loss, row.d_loss]), 1);
  const line = (key: "g_loss" | "d_loss") => valid.map((row, i) => `${30 + i * 650 / Math.max(valid.length - 1, 1)},${180 - row[key] / max * 160}`).join(" ");
  return <div className="chart-wrap"><div className="chart-legend"><span><i className="legend-g"/> Generator</span><span><i className="legend-d"/> Discriminator</span></div><svg className="chart" viewBox="0 0 700 210" role="img" aria-label="Generator and discriminator loss by training epoch">{[20, 60, 100, 140, 180].map(y => <line key={y} x1="30" x2="680" y1={y} y2={y} stroke="currentColor" opacity=".12"/>)}<polyline fill="none" stroke="#c5f477" strokeWidth="2.5" points={line("g_loss")}/><polyline fill="none" stroke="#81a5ec" strokeWidth="2.5" points={line("d_loss")}/><text x="30" y="205">Epoch {valid[0].epoch}</text><text x="630" y="205">Epoch {valid[valid.length - 1].epoch}</text></svg></div>;
}

function GalleryCard({item, open, regenerate, busy}: {item: Sample; open: (item: Sample) => void; regenerate: (item: Sample) => void; busy: boolean}) {
  return <article className="image-card"><button type="button" className="image-card-media" onClick={() => open(item)} aria-label={`Preview ${item.name}, seed ${item.seed}`}><img style={{maxWidth: `${item.imageShape[1] * 2.5}px`}} src={item.url} alt={`${item.name}, seed ${item.seed}`}/><span className="image-expand"><Maximize2 size={16}/></span></button><div className="image-card-info"><div><strong>{item.name} <span>·</span> {item.imageShape[0]} × {item.imageShape[1]}</strong><small>{item.modelName} · Seed {item.seed}</small></div><div className="card-actions"><button type="button" title="Regenerate image" aria-label={`Regenerate ${item.name}, seed ${item.seed}`} disabled={busy} onClick={() => regenerate(item)}><RefreshCw size={16}/></button><a href={item.url} download={filename(item)} title="Download PNG" aria-label={`Download ${item.name}, seed ${item.seed}`}><Download size={16}/></a></div></div></article>;
}

function ModelConfiguration({id}: {id: string}) {
  const [configuration, setConfiguration] = useState<Record<string, unknown> | null>(null);
  useEffect(() => {const controller = new AbortController(); setConfiguration(null); fetch(`/api/models/${encodeURIComponent(id)}`, {signal: controller.signal}).then(response => {if (!response.ok) throw Error(); return response.json();}).then(data => setConfiguration(data.training_config || {})).catch(() => {}); return () => controller.abort();}, [id]);
  return configuration && Object.keys(configuration).length ? <div className="config-list">{Object.entries(configuration).filter(([, value]) => typeof value !== "object").map(([key, value]) => <div className="stat-line" key={key}><span>{key.replaceAll("_", " ")}</span><strong>{String(value)}</strong></div>)}</div> : <div className="empty-inline">No training configuration is available for this model.</div>;
}

function Studio() {
  const [page, setPage] = useState<Page>("Studio");
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("neuracanvas-compact-nav") === "true");
  const [settingsOpen, setSettingsOpen] = useState(true);
  const [online, setOnline] = useState(false);
  const [allModels, setAllModels] = useState<ModelInfo[]>([]);
  const [metrics, setMetrics] = useState<Metric[]>([]);
  const [metricState, setMetricState] = useState("Loading training metrics…");
  const [modal, setModal] = useState<Sample>();
  const [comparisonViewer, setComparisonViewer] = useState<{images: ViewerImage[]; index: number}>();
  const [notice, setNotice] = useState("");
  const [saveHistory, setSaveHistory] = useState(() => localStorage.getItem("neuracanvas-save-history") !== "false");
  const [model, setModel] = useState<ModelInfo>();
  const [domain, setDomain] = useState("animals");
  const [specialistFamily, setSpecialistFamily] = useState(false);
  const [compare, setCompare] = useState(false);
  const [comparisonView, setComparisonView] = useState(false);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [name, setName] = useState("");
  const [seed, setSeed] = useState("42");
  const [gallery, setGallery] = useState<Sample[]>([]);
  const [count, setCount] = useState(() => localStorage.getItem("neuracanvas-default-count") || "1");
  const [seedMode, setSeedMode] = useState(() => localStorage.getItem("neuracanvas-default-seed-mode") === "automatic" ? "automatic" : "manual");
  const [internal, setInternal] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>(() => {
    try { const value = JSON.parse(localStorage.getItem("neuracanvas-history") || "[]"); return Array.isArray(value) ? value.slice(0, 50) : []; } catch { return []; }
  });
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [previewSize, setPreviewSize] = useState<"enlarged" | "native">(() => localStorage.getItem("neuracanvas-preview") === "native" ? "native" : "enlarged");
  const [inspectPixels, setInspectPixels] = useState(() => localStorage.getItem("neuracanvas-pixels") === "true");
  const request = useRef<AbortController | null>(null);
  const requestNumber = useRef(0);
  const modalReturnFocus = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        let response = await fetch(internal ? "/api/models?include_internal=true" : "/api/models", { signal: controller.signal, cache: "no-store" });
        let options: ModelInfo[];
        if (response.status === 404) {
          response = await fetch("/api/model", { signal: controller.signal, cache: "no-store" });
          if (!response.ok) throw new Error(await apiError(response));
          const legacy = await response.json();
          options = [{ ...legacy, id: "afhq-diffaugment-64", display_name: legacy.model_name, release_status: "default" }];
        } else {
          if (!response.ok) throw new Error(await apiError(response));
          options = await response.json();
        }
        const info = options.find(option => option.release_status === "default");
        if (!info) throw new Error("Default model unavailable.");
        setModels(options);
        setOnline(true);
        setModel(previous => options.find(option => option.id === previous?.id) ?? info);
        setName(previous => previous || info.classes[0]);
      } catch (e) {
        if (!controller.signal.aborted) { setOnline(false); setError(e instanceof Error ? e.message : "Model unavailable."); }
      }
    }
    void load();
    return () => { controller.abort(); request.current?.abort(); };
  }, [internal]);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/models?include_internal=true", {signal: controller.signal, cache: "no-store"}).then(r => {if (!r.ok) throw Error(); return r.json();}).then(setAllModels).catch(() => {});
    fetch("/api/training/metrics", {signal: controller.signal}).then(r => {if (!r.ok) throw Error(); return r.json();}).then((rows: Metric[]) => {setMetrics(rows); setMetricState(rows.length ? "" : "No training metrics are available.");}).catch(() => {if (!controller.signal.aborted) setMetricState("Training metrics are unavailable.");});
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    const probe = () => fetch("/api/models", {signal: controller.signal, cache: "no-store"}).then(response => setOnline(response.ok)).catch(() => {if (!controller.signal.aborted) setOnline(false);});
    const timer = window.setInterval(probe, 30000);
    return () => {controller.abort(); window.clearInterval(timer);};
  }, []);

  useEffect(() => {if (!modal) return; const key = (event: KeyboardEvent) => {if (event.key === "Escape") setModal(undefined);}; window.addEventListener("keydown", key); return () => {window.removeEventListener("keydown", key); modalReturnFocus.current?.focus();};}, [modal]);
  useEffect(() => {if (!notice) return; const timer = window.setTimeout(() => setNotice(""), 3000); return () => window.clearTimeout(timer);}, [notice]);

  function record(samples: Sample[]) {
    if (!saveHistory) return;
    const entries = samples.map(({url: _url, ...entry}) => entry);
    setHistory(previous => {
      const next = [...entries, ...previous].slice(0, 50);
      try { localStorage.setItem("neuracanvas-history", JSON.stringify(next)); } catch { /* storage is optional */ }
      return next;
    });
  }

  async function generate(event?: FormEvent, repeat?: Sample) {
    event?.preventDefault();
    if (!model || request.current) return;
    if (compare && !repeat && models.some(item => item.category === name && item.comparison_role === "original") && models.some(item => item.category === name && item.comparison_role === "optimized")) { await generateComparison(); return; }
    setBusy(true);
    setError("");
    const controller = new AbortController();
    request.current = controller;
    const currentRequest = ++requestNumber.current;
    try {
      const selectedModel = repeat ? [...models, ...allModels].find(item => item.id === repeat.modelId && item.sha256 === repeat.sha256) : model;
      if (!selectedModel) throw new Error("The original model is unavailable or has changed.");
      const value = repeat ? repeat.seed : Number(seed);
      const category = repeat ? repeat.name : name;
      const requestedCount = repeat ? 1 : Number(count);
      const useSingle = !repeat && requestedCount === 1 && seedMode === "manual";
      const start = performance.now();
      const response = await fetch(useSingle ? "/api/generate" : "/api/generate/batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(useSingle ? { class_name: category, seed: value, model_id: selectedModel.id, domain: selectedModel.domain ?? "animals" } :
          { class_name: category, seed: repeat || seedMode === "manual" ? value : null, model_id: selectedModel.id, domain: selectedModel.domain ?? "animals", count: requestedCount }),
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(await apiError(response));
      let created: Sample[];
      if (useSingle) {
        if (response.headers.get("X-Model-SHA256") !== selectedModel.sha256) throw new Error("The loaded model changed. Reload the page.");
        const blob = await response.blob();
        const dataUrl = await new Promise<string>((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.onerror = reject; reader.readAsDataURL(blob); });
        created = [{url: dataUrl, name: category, seed: value, modelName: selectedModel.display_name, modelId: selectedModel.id,
          sha256: selectedModel.sha256, epoch: selectedModel.training_epoch, modelVersion: response.headers.get("X-Model-Version") ?? selectedModel.training_epoch, domain: selectedModel.domain ?? "animals", imageShape: selectedModel.image_shape,
          timestamp: new Date().toISOString(), duration: Number(response.headers.get("X-Generation-Duration-Seconds")) || (performance.now() - start) / 1000}];
      } else {
        const batch = await response.json();
        if (batch.sha256 !== selectedModel.sha256 || batch.model_id !== selectedModel.id) throw new Error("The loaded model changed. Reload the page.");
        created = batch.images.map((item: {seed: number; png_base64: string}) => ({url: `data:image/png;base64,${item.png_base64}`,
          name: batch.category, seed: item.seed, modelName: batch.model_name, modelId: batch.model_id, sha256: batch.sha256,
          epoch: batch.training_epoch, modelVersion: batch.model_version ?? batch.training_epoch, domain: batch.domain ?? "animals", imageShape: batch.image_shape, timestamp: batch.timestamp, duration: batch.duration_seconds}));
      }
      if (currentRequest !== requestNumber.current || controller.signal.aborted) return;
      setGallery(previous => repeat && previous.includes(repeat) ? previous.map(item => item === repeat ? created[0] : item) : created);
      if (!repeat || !gallery.includes(repeat)) setComparisonView(false);
      record(created); setNotice(repeat ? "Image regenerated" : `${created.length} image${created.length === 1 ? "" : "s"} generated`);
    } catch (e) {
      if (!controller.signal.aborted) {setError(e instanceof Error ? e.message : "Generation failed."); if (e instanceof TypeError) setOnline(false);}
    } finally {
      if (currentRequest === requestNumber.current) {
        request.current = null;
        setBusy(false);
      }
    }
  }

  async function generateComparison() {
    const original = models.find(item => item.category === name && item.comparison_role === "original");
    const optimized = models.find(item => item.category === name && item.comparison_role === "optimized");
    if (!original || !optimized || request.current) {setError("Both specialist checkpoints are required for comparison."); return;}
    setBusy(true); setError("");
    const controller = new AbortController(); request.current = controller; const currentRequest = ++requestNumber.current;
    try {
      let baseSeed: number | null = seedMode === "manual" ? Number(seed) : null;
      const groups: Sample[][] = [];
      for (const selected of [original, optimized]) {
        const response = await fetch("/api/generate/batch", {method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({class_name: name, seed: baseSeed, model_id: selected.id, domain: selected.domain ?? "animals", count: Number(count)}), signal: controller.signal});
        if (!response.ok) throw new Error(await apiError(response));
        const batch = await response.json();
        if (batch.model_id !== selected.id || batch.sha256 !== selected.sha256 || batch.training_epoch !== selected.training_epoch || batch.category !== name) throw new Error("The loaded model identity changed. Reload the page.");
        if (baseSeed === null) baseSeed = batch.base_seed;
        if (batch.base_seed !== baseSeed || batch.images.length !== Number(count)) throw new Error("Comparison seeds do not match.");
        groups.push(batch.images.map((item: {seed: number; png_base64: string}, index: number) => {
          if (item.seed !== ((baseSeed! + index) % 4294967296)) throw new Error("Comparison seed mismatch.");
          return {url: `data:image/png;base64,${item.png_base64}`, name: batch.category, seed: item.seed, modelName: batch.model_name,
            modelId: batch.model_id, sha256: batch.sha256, epoch: batch.training_epoch, modelVersion: batch.model_version,
            domain: batch.domain ?? "animals", imageShape: batch.image_shape, timestamp: batch.timestamp, duration: batch.duration_seconds};
        }));
      }
      if (currentRequest !== requestNumber.current || controller.signal.aborted) return;
      const pairs = groups[0].flatMap((item, index) => [item, groups[1][index]]);
      setGallery(pairs); setComparisonView(true); record(pairs); setNotice(`${groups[0].length} matched comparison pairs generated`);
    } catch (e) { if (!controller.signal.aborted) setError(e instanceof Error ? e.message : "Comparison failed."); }
    finally {if (currentRequest === requestNumber.current) {request.current = null; setBusy(false);}}
  }

  async function downloadZip() {
    try {
      const response = await fetch(gallery.length > 16 ? "/api/export/comparison-zip" : "/api/export/zip", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({images: gallery.map(item => ({filename: filename(item), png_base64: item.url.split(",")[1]}))})});
      if (!response.ok) throw new Error(await apiError(response));
      saveBlob(await response.blob(), "neuracanvas-images.zip");
    } catch (e) { setError(e instanceof Error ? e.message : "ZIP export failed."); }
  }

  const availableDomains = Array.from(new Set(models.filter(item => item.release_status !== "internal").map(item => item.domain ?? "animals")));
  const visibleModels = models.filter(item => (internal || item.release_status !== "internal") && (item.domain ?? "animals") === domain);
  const specialists = visibleModels.filter(item => item.family === "afhq-specialists");
  const selectModel = (item: ModelInfo) => {setDomain(item.domain ?? "animals"); setSpecialistFamily(false); setModel(item); setName(item.classes[0]); if (item.release_status === "internal") setInternal(true); setPage("Studio");};
  const clearHistory = () => {if (window.confirm("Clear generation history from this browser?")) {setHistory([]); localStorage.removeItem("neuracanvas-history"); setNotice("History cleared");}};
  const regenerate = (item: Sample) => {setPage("Studio"); void generate(undefined, item);};
  const galleryCards = <div className={comparisonView ? "gallery-grid comparison-grid" : "gallery-grid"} data-count={gallery.length}>{gallery.map((item,index) => <GalleryCard key={`${item.modelId}-${item.seed}`} item={item} open={value => {if(comparisonView) {setComparisonViewer({index, images:gallery.map(sample => ({url:sample.url, title:`${sample.name} · seed ${sample.seed}`, details:`${sample.modelName} · Epoch ${sample.epoch ?? "—"} · Native ${sample.imageShape[1]} × ${sample.imageShape[0]}`, identity:`${sample.modelId} · SHA-256 ${sample.sha256}`, filename:filename(sample), width:sample.imageShape[1], height:sample.imageShape[0]}))});} else {modalReturnFocus.current = document.activeElement as HTMLElement; setModal(value);}}} regenerate={regenerate} busy={busy}/>)}</div>;
  const galleryActions = <div className="action-row"><button className="button secondary" type="button" onClick={() => void downloadZip()} disabled={!gallery.length}><Download size={15}/> Download ZIP</button><button className="button ghost" type="button" disabled={!gallery.length} onClick={() => saveBlob(new Blob([JSON.stringify(gallery.map(({url: _url, ...entry}) => entry), null, 2)], {type: "application/json"}), "neuracanvas-metadata.json")}>Export JSON</button></div>;
  return <Shell page={page} setPage={setPage} collapsed={collapsed} setCollapsed={value => {setCollapsed(value); localStorage.setItem("neuracanvas-compact-nav", String(value));}} online={online} model={model?.display_name}>
    {page === "Latent Explorer" && <LatentExplorer models={models}/>}
    {notice && <div className="toast" role="status"><Check size={15}/> {notice}</div>}
    {error && <div className="alert" role="alert"><span>{error} {!online && <button className="text-button" onClick={() => window.location.reload()}>Retry connection</button>}</span><button aria-label="Dismiss error" onClick={() => setError("")}><X size={16}/></button></div>}

    {page === "Overview" && <div className="page overview-page"><PageTitle eyebrow="YOUR WORKSPACE" title="Good to see you." description="Everything you need to explore and create, in one place." action={<button className="button primary" onClick={() => setPage("Studio")}><Sparkles size={16}/> Open studio <ArrowRight size={16}/></button>}/>
      <div className="overview-hero"><div className="hero-copy"><span className="micro-label"><span className="status-dot on"/> YOUR CREATIVE WORKSPACE</span><h2>Make something<br/><em>unexpected.</em></h2><p>Explore what your models can create. Pick a model, choose a category, and start generating.</p><button className="button primary" onClick={() => setPage("Studio")}>Start creating <ArrowRight size={16}/></button></div><div className="hero-art" aria-hidden="true"><div className="hero-orbit orbit-one"/><div className="hero-orbit orbit-two"/><div className="hero-cross">✳</div><span>IDEAS IN MOTION<br/>NEURACANVAS / LOCAL</span></div></div>
      <div className="overview-grid"><div className="panel"><SectionTitle title="Your models" detail="Available on this device" action={<button className="text-button" onClick={() => setPage("Models")}>View all <ArrowRight size={14}/></button>}/>{models.filter(m => m.release_status !== "internal").map(m => <button key={m.id} className="model-row" onClick={() => selectModel(m)}><span className="model-icon"><Layers3 size={16}/></span><span><strong>{m.display_name}</strong><small>{m.classes.join(" · ")} · {m.image_shape[0]} × {m.image_shape[1]}</small></span><ArrowRight size={15}/></button>)}{!models.length && <div className="empty-inline">No models available.</div>}</div>
      <div className="panel"><SectionTitle title="Recent activity" detail="Stored locally on this browser" action={<button className="text-button" onClick={() => setPage("History")}>View history <ArrowRight size={14}/></button>}/>{history.length ? history.slice(0, 4).map((item, i) => <div className="activity-row" key={i}><span className="activity-dot"/><div><strong>{item.name} · seed {item.seed}</strong><small>{item.modelName}</small></div><time>{new Date(item.timestamp).toLocaleDateString()}</time></div>) : <div className="empty-inline">Your generated images will appear here.</div>}</div></div>
      <div className="overview-foot"><span><span className={`status-dot ${online ? "on" : ""}`}/> {online ? "Local inference ready" : "Backend unavailable"}</span><span>Selected model <strong>{model?.display_name ?? "—"}</strong></span></div>
    </div>}

    {page === "Studio" && <div className="page studio-page"><PageTitle eyebrow="CREATE / GENERATE" title="Image studio" description="Turn a little randomness into something worth keeping." action={<button className="button secondary panel-toggle" onClick={() => setSettingsOpen(!settingsOpen)}>{settingsOpen ? <PanelLeftClose size={16}/> : <PanelLeftOpen size={16}/>} {settingsOpen ? "Hide settings" : "Show settings"}</button>}/>
      <div className={`studio-layout ${settingsOpen ? "" : "settings-hidden"}`}>
        {settingsOpen && <form className="settings-panel" onSubmit={generate}><div className="panel-heading"><div className="heading-icon"><SlidersHorizontal size={17}/></div><div><h2>Generation settings</h2><p>Set up your next creation</p></div></div>
          <label className="field-label">DOMAIN<select aria-label="Domain" value={domain} disabled={!model || busy} onChange={event => {const next = event.target.value; const item = models.find(option => (option.domain ?? "animals") === next && option.release_status !== "internal"); if (item) {setDomain(next); setSpecialistFamily(false); setModel(item); setName(item.classes[0]);}}}>{availableDomains.map(item => <option key={item} value={item}>{item === "animals" ? "Animals" : item === "flowers" ? "Flowers" : item}</option>)}</select></label>
          <label className="field-label">MODEL <span title="Models run locally on this device">ⓘ</span><select aria-label="Model" value={specialistFamily ? "afhq-specialists" : model?.id ?? ""} disabled={!model || busy} onChange={event => {if (event.target.value === "afhq-specialists") {const item = specialists.find(option => option.classes.includes(name)) ?? specialists[0]; if (item) {setSpecialistFamily(true); setModel(item); setName(item.classes[0]);} return;} const item = visibleModels.find(option => option.id === event.target.value); if (item) {setSpecialistFamily(false); setModel(item); setName(item.classes[0]);}}}>{visibleModels.map(option => <option key={option.id} value={option.id}>{option.display_name}{option.release_status === "experimental" ? " · experimental" : ""}</option>)}{specialists.length > 0 && <option value="afhq-specialists">AFHQ Specialists · experimental</option>}</select></label>
          {model && <div className="model-summary"><span className="status-dot on"/><span>{model.image_shape[0]} × {model.image_shape[1]} native</span><span className="summary-separator"/> <span>Epoch {model.training_epoch ?? "—"}</span><span> · {model.release_status} · SHA-256 {model.sha256.slice(0,12)}</span>{model.evaluation?.classes[name] && <span title={model.evaluation.protocol}> · KID {model.evaluation.classes[name].kid.toFixed(4)}</span>}</div>}
          <fieldset className="category-field" disabled={!model || busy}><legend>CATEGORY</legend><div className="classes">{(specialistFamily ? specialists.flatMap(item => item.classes) : model?.classes ?? []).map(item => <label key={item}><input type="radio" name="class" checked={name === item} onChange={() => {if (specialistFamily) {const next = specialists.find(option => option.classes.includes(item)); if (!next) return; setModel(next);} setName(item);}}/><span>{item}</span></label>)}</div></fieldset>
          {models.some(item => item.category === name && item.comparison_role === "original") && models.some(item => item.category === name && item.comparison_role === "optimized") && <label className="check-row"><input type="checkbox" checked={compare} disabled={busy} onChange={event => setCompare(event.target.checked)}/> Compare original and optimized using the same seeds</label>}
          {compare && <div className="comparison-models">{["original", "optimized"].map(role => models.find(item => item.category === name && item.comparison_role === role)).filter((item): item is ModelInfo => !!item).map(item => <div key={item.id}><strong>{item.comparison_role === "original" ? "Original" : "Optimized"}: {item.display_name}</strong><span>Epoch {item.training_epoch ?? "—"} · {item.image_shape[0]} × {item.image_shape[1]} · {item.release_status}</span><span title={item.sha256}>SHA-256 {item.sha256.slice(0,12)}{item.evaluation?.classes[name] && <> · <span title={item.evaluation.protocol}>KID {item.evaluation.classes[name].kid.toFixed(4)}</span></>}</span></div>)}</div>}
          <div className="rule"/><div className="field-label count-field">NUMBER OF IMAGES <span>1–16</span><div className="count-presets" role="group" aria-label="Image count presets">{[1, 2, 4, 8, 16].map(value => <button key={value} type="button" aria-pressed={count === String(value)} disabled={busy} onClick={() => setCount(String(value))}>{value}</button>)}</div><label className="custom-count">Custom count<input aria-label="Image count" type="number" min="1" max="16" step="1" required value={count} disabled={busy} onChange={event => setCount(event.target.value)}/></label></div>
          <label className="field-label">SEED MODE <span title="A seed lets you reproduce an image">ⓘ</span><select aria-label="Seed mode" value={seedMode} disabled={busy} onChange={event => setSeedMode(event.target.value)}><option value="manual">Manual seed</option><option value="automatic">Automatic</option></select></label>
          <label className="field-label">SEED <span>32-BIT</span><div className="seed-input"><input aria-label="Seed" type="number" min="0" max="4294967295" step="1" required value={seed} disabled={busy || seedMode === "automatic"} onChange={event => setSeed(event.target.value)}/><button type="button" title="Randomize seed" aria-label="Randomize seed" disabled={busy} onClick={() => {setSeed(String(crypto.getRandomValues(new Uint32Array(1))[0])); setSeedMode("manual");}}><Shuffle size={16}/></button></div></label>
          <details className="advanced"><summary>Advanced options <ChevronDown size={15}/></summary><label className="check-row"><input type="checkbox" checked={internal} disabled={busy} onChange={event => {const show = event.target.checked; if (!show && model?.release_status === "internal") {const fallback = models.find(item => item.release_status === "default"); if (fallback) {setModel(fallback); setName(fallback.classes[0]);}} setInternal(show);}}/> Show internal checkpoints</label><p>Research checkpoints are for comparison and are not promoted models.</p>{model && <p>Latent dimension {model.latent_dim} · SHA-256 {model.sha256.slice(0, 12)}</p>}</details>
          <button className="button primary generate-button" disabled={!model || busy || !online}>{busy ? <><span className="spinner"/> Generating…</> : <><Sparkles size={17}/> {compare && models.some(item => item.category === name && item.comparison_role === "optimized") ? "Generate comparison" : "Generate images"} <ArrowRight size={16}/></>}</button><p className="panel-footnote">Runs locally · No prompt or network required</p>
        </form>}
        <section className="results-area" aria-busy={busy}><div className="results-heading"><div><div className="eyebrow">YOUR OUTPUT</div><h2>Creation canvas <span>{gallery.length ? String(gallery.length).padStart(2, "0") : ""}</span></h2><p>Your generated images will appear here.</p></div><span className="workspace-tag"><span className={`status-dot ${online ? "on" : ""}`}/> LOCAL SESSION</span></div>
          {gallery.length ? <><div className="result-toolbar"><span><span className="status-dot on"/> {busy ? "Generating new images..." : `${gallery.length} image${gallery.length === 1 ? "" : "s"} generated`}</span>{galleryActions}</div>{galleryCards}</> : <div className="creation-empty"><div className="empty-art"><div className="empty-square square-one"/><div className="empty-square square-two"/><div className="empty-symbol"><Sparkles size={28}/></div></div><h3>{busy ? "Creating your images..." : "A blank canvas, for now."}</h3><p>{busy ? "Your model is generating locally. This may take a moment." : <>Choose your settings and generate an image<br/>to see what comes to life.</>}</p><span>{busy ? "GENERATING LOCALLY" : "YOUR CREATIONS LIVE HERE"}</span></div>}
          <div className="results-footer"><span><span className="status-dot on"/> {model?.display_name ?? "Waiting for model"}</span><span>Images stay on this device</span></div>
        </section>
      </div>
    </div>}

    {page === "Gallery" && <div className="page"><PageTitle eyebrow="YOUR WORK / CURRENT SESSION" title="Gallery" description="A closer look at the images you’ve created in this session." action={galleryActions}/>{gallery.length ? galleryCards : <div className="panel empty-page"><ImageIcon size={30}/><h2>Nothing here yet</h2><p>Generate your first images in the studio. Images are kept for this session.</p><button className="button primary" onClick={() => setPage("Studio")}>Go to studio <ArrowRight size={16}/></button></div>}</div>}

    {page === "History" && <div className="page"><PageTitle eyebrow="YOUR WORK / LOCAL HISTORY" title="History" description="Revisit the settings behind your recent creations." action={<button className="button secondary" disabled={!history.length} onClick={clearHistory}>Clear history</button>}/><div className="panel"><SectionTitle title="Recent generations" detail="Metadata only · Images are not saved after the session"/>{history.length ? <div className="table-wrap"><table><thead><tr><th>CATEGORY / SEED</th><th>MODEL</th><th>RESOLUTION</th><th>CREATED</th><th/></tr></thead><tbody>{history.map((item, i) => <tr key={`${item.timestamp}-${i}`}><td><strong className="capitalize">{item.name}</strong><small>Seed {item.seed}</small></td><td>{item.modelName}<small>Epoch {item.epoch ?? "—"} · {item.sha256.slice(0, 12)}</small></td><td>{item.imageShape[0]} × {item.imageShape[1]}</td><td>{new Date(item.timestamp).toLocaleString()}<small>{item.duration.toFixed(2)} seconds</small></td><td><button className="text-button" disabled={busy} onClick={() => regenerate({...item, url: ""})}><RefreshCw size={14}/> Regenerate</button></td></tr>)}</tbody></table></div> : <div className="empty-inline">No saved generation history yet.</div>}</div></div>}

    {page === "Models" && <div className="page"><PageTitle eyebrow="LIBRARY / MODEL REGISTRY" title="Models" description="Explore the generators available on this device."/><div className="model-grid">{allModels.length ? allModels.map(item => <article className="panel model-card" key={item.id}><div className="model-card-top"><div className="model-icon large"><Layers3 size={19}/></div><span className={`badge ${item.release_status === "default" ? "badge-accent" : ""}`}>{item.release_status === "internal" ? "INTERNAL RESEARCH" : item.release_status.toUpperCase()}</span></div><h2>{item.display_name}</h2><p>{item.dataset ?? "Dataset unspecified"} · {item.classes.join(" / ")}</p><div className="model-stats"><div><small>NATIVE SIZE</small><strong>{item.image_shape[0]} × {item.image_shape[1]}</strong></div><div><small>EPOCH</small><strong>{item.training_epoch ?? "—"}</strong></div><div><small>LATENT</small><strong>{item.latent_dim}</strong></div></div><div className="model-meta"><span>Architecture</span><strong>{item.architecture ?? "—"}</strong><span>SHA-256</span><strong title={item.sha256}>{item.sha256.slice(0, 16)}…</strong></div>{item.evaluation && <div className="model-eval">KID · {Object.entries(item.evaluation.classes).map(([category, data]) => `${category} ${data.kid.toFixed(3)}`).join("  /  ")}</div>}<button className="button secondary model-use" onClick={() => selectModel(item)}>Use in studio <ArrowRight size={15}/></button></article>) : <div className="panel empty-inline">No validated model artifacts are available.</div>}</div></div>}

    {page === "Analytics" && <div className="page"><PageTitle eyebrow="INSIGHTS / TRAINING" title="Analytics" description="A closer look at the training and evaluation data available locally."/><div className="analytics-grid"><div className="panel chart-panel"><SectionTitle title="Training loss" detail="Full baseline · generator and discriminator by epoch"/><LossChart rows={metrics}/>{!metrics.length && <p className="hint">{metricState}</p>}</div><div className="panel training-panel"><SectionTitle title="Training overview" detail="Full baseline run"/><div className="stat-line"><span>Recorded epochs</span><strong>{metrics.length || "—"}</strong></div><div className="stat-line"><span>Total recorded time</span><strong>{metrics.length ? `${(metrics.reduce((sum, row) => sum + row.seconds, 0) / 60).toFixed(1)} min` : "—"}</strong></div><div className="stat-line"><span>Latest generator loss</span><strong>{metrics.length ? metrics[metrics.length - 1].g_loss.toFixed(3) : "—"}</strong></div><div className="stat-line"><span>Latest discriminator loss</span><strong>{metrics.length ? metrics[metrics.length - 1].d_loss.toFixed(3) : "—"}</strong></div><p className="hint">Loss values describe training behavior, not visual quality.</p></div></div><div className="panel kid-panel"><SectionTitle title="Evaluation by category" detail="KID is a feature-distribution metric; lower is better only under comparable protocols."/>{allModels.some(item => item.evaluation) ? <div className="table-wrap"><table><thead><tr><th>MODEL / CHECKPOINT</th><th>CATEGORY</th><th>KID ↓</th><th>PROTOCOL</th></tr></thead><tbody>{allModels.flatMap(item => item.evaluation ? Object.entries(item.evaluation.classes).map(([category, value]) => <tr key={`${item.id}-${category}`}><td>{item.display_name}<small>Epoch {item.training_epoch ?? "—"}</small></td><td className="capitalize">{category}</td><td>{value.kid.toFixed(4)}</td><td>{item.evaluation?.protocol}</td></tr>) : [])}</tbody></table></div> : <div className="empty-inline">No compatible evaluation data is available.</div>}</div><div className="panel"><SectionTitle title="Selected model configuration" detail="Values embedded in the loaded model archive"/>{model ? <ModelConfiguration id={model.id}/> : <div className="empty-inline">Select an available model.</div>}</div></div>}

    {page === "Settings" && <div className="page settings-page"><PageTitle eyebrow="WORKSPACE / PREFERENCES" title="Settings" description="Make this workspace feel like yours."/><div className="panel settings-group"><SectionTitle title="Appearance & preview" detail="Controls for your workspace and generated images"/><div className="setting-row"><div><strong>Compact navigation</strong><p>Collapse the sidebar to create more room.</p></div><label className="switch"><input type="checkbox" checked={collapsed} onChange={event => {setCollapsed(event.target.checked); localStorage.setItem("neuracanvas-compact-nav", String(event.target.checked));}}/><span/></label></div><div className="setting-row"><div><strong>Default preview size</strong><p>Downloads always retain the model’s native resolution.</p></div><select aria-label="Default preview size" value={previewSize} onChange={event => {const value = event.target.value as "native" | "enlarged"; setPreviewSize(value); localStorage.setItem("neuracanvas-preview", value);}}><option value="enlarged">Enlarged</option><option value="native">Native size</option></select></div><div className="setting-row"><div><strong>Pixel inspection</strong><p>Display enlarged pixels without interpolation.</p></div><label className="switch"><input type="checkbox" checked={inspectPixels} onChange={event => {setInspectPixels(event.target.checked); localStorage.setItem("neuracanvas-pixels", String(event.target.checked));}}/><span/></label></div></div><div className="panel settings-group"><SectionTitle title="Generation defaults" detail="Used when you next open the studio"/><div className="setting-row"><div><strong>Default image count</strong><p>Choose between 1 and 16 images.</p></div><input aria-label="Default image count" type="number" min="1" max="16" value={count} onChange={event => {setCount(event.target.value); if (Number(event.target.value) >= 1 && Number(event.target.value) <= 16) localStorage.setItem("neuracanvas-default-count", event.target.value);}}/></div><div className="setting-row"><div><strong>Default seed mode</strong><p>Automatic creates a fresh starting seed.</p></div><select aria-label="Default seed mode" value={seedMode} onChange={event => {setSeedMode(event.target.value); localStorage.setItem("neuracanvas-default-seed-mode", event.target.value);}}><option value="manual">Manual</option><option value="automatic">Automatic</option></select></div><div className="setting-row"><div><strong>Save generation history</strong><p>Store up to 50 metadata entries in this browser.</p></div><label className="switch"><input type="checkbox" checked={saveHistory} onChange={event => {setSaveHistory(event.target.checked); localStorage.setItem("neuracanvas-save-history", String(event.target.checked));}}/><span/></label></div></div><div className="panel settings-group"><SectionTitle title="Connection" detail="Inference runs through the local application backend"/><div className="stat-line"><span>Backend</span><strong>{window.location.origin}</strong></div><div className="stat-line"><span>Status</span><strong>{online ? "Online" : "Unavailable"}</strong></div><div className="stat-line"><span>Appearance</span><strong>Dark</strong></div></div></div>}

    {comparisonViewer && <ImageViewer images={comparisonViewer.images} initialIndex={comparisonViewer.index} onClose={()=>setComparisonViewer(undefined)}/>}
    {modal && <div className="modal-backdrop" onMouseDown={event => {if (event.target === event.currentTarget) setModal(undefined);}}><div role="dialog" aria-modal="true" aria-labelledby="modal-title" className="preview-modal" onKeyDown={event => {if (event.key !== "Tab") return; const elements = Array.from(event.currentTarget.querySelectorAll<HTMLElement>('button:not([disabled]), a[href], select:not([disabled]), input:not([disabled])')); if (!elements.length) return; const first = elements[0], last = elements[elements.length - 1]; if (event.shiftKey && document.activeElement === first) {event.preventDefault(); last.focus();} else if (!event.shiftKey && document.activeElement === last) {event.preventDefault(); first.focus();}}}><div className="modal-header"><div><h2 id="modal-title">{modal.name} <span>· seed {modal.seed}</span></h2><p>{modal.modelName} · Epoch {modal.epoch ?? "—"} · Native {modal.imageShape[0]} × {modal.imageShape[1]}</p><p className="preview-identity">{modal.modelId} / SHA-256 <span title={modal.sha256}>{modal.sha256.slice(0, 16)}...</span></p></div><button autoFocus className="icon-button" aria-label="Close preview" onClick={() => setModal(undefined)}><X size={20}/></button></div><div className="modal-image"><img style={{maxWidth: previewSize === "enlarged" ? `${Math.min(modal.imageShape[1] * 3, 512)}px` : undefined}} className={`${previewSize}${inspectPixels ? " pixel-inspection" : ""}`} src={modal.url} alt={`Generated ${modal.name}, seed ${modal.seed}`}/></div><div className="modal-footer"><div className="preview-controls"><label>Preview <select aria-label="Preview size" value={previewSize} onChange={event => setPreviewSize(event.target.value as "native" | "enlarged")}><option value="enlarged">Enlarged</option><option value="native">Native size</option></select></label><label className="check-row"><input type="checkbox" checked={inspectPixels} onChange={event => setInspectPixels(event.target.checked)}/> Inspect pixels</label></div><div className="action-row"><button className="button secondary" disabled={busy} onClick={() => {setModal(undefined); regenerate(modal);}}><RefreshCw size={15}/> Regenerate</button><a className="button primary" href={modal.url} download={filename(modal)}><ArrowDownToLine size={15}/> Save PNG</a></div></div></div></div>}
  </Shell>;
}

createRoot(document.getElementById("root")!).render(<Studio />);
