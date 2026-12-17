import {useEffect, useRef, useState} from "react";
import {ArrowDownToLine, ChevronLeft, ChevronRight, Maximize, X, ZoomIn, ZoomOut} from "lucide-react";

export type ViewerImage = {url: string; title: string; details: string; identity: string; filename: string; width: number; height: number};

export function ImageViewer({images, initialIndex, onClose}: {images: ViewerImage[]; initialIndex: number; onClose: () => void}) {
  const [index, setIndex] = useState(initialIndex);
  const [mode, setMode] = useState<"fit" | "native" | "zoom">("fit");
  const [scale, setScale] = useState(1);
  const [fullscreen, setFullscreen] = useState(false);
  const [fullscreenError, setFullscreenError] = useState("");
  const dialog = useRef<HTMLDivElement>(null);
  const close = useRef<HTMLButtonElement>(null);
  const imageElement = useRef<HTMLImageElement>(null);
  const image = images[index];

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const element = dialog.current;
    close.current?.focus();
    return () => {if (document.fullscreenElement === element) void document.exitFullscreen().catch(() => {}); previous?.focus();};
  }, []);
  useEffect(() => {
    const change = () => setFullscreen(document.fullscreenElement === dialog.current);
    document.addEventListener("fullscreenchange", change);
    return () => document.removeEventListener("fullscreenchange", change);
  }, []);
  function go(delta: number) {setIndex(i => (i + delta + images.length) % images.length);}
  function zoom(delta: number) {const rect = imageElement.current?.getBoundingClientRect(); const current = mode === "fit" && rect ? Math.min(rect.width / image.width, rect.height / image.height) : mode === "native" ? 1 : scale; setMode("zoom"); setScale(Math.min(12, Math.max(.25, current * delta)));}
  async function toggleFullscreen() {
    try {setFullscreenError(""); if (document.fullscreenElement === dialog.current) await document.exitFullscreen(); else await dialog.current?.requestFullscreen();}
    catch {setFullscreenError("Fullscreen is unavailable in this browser.");}
  }
  return <div className="modal-backdrop" onMouseDown={e => {if(e.target === e.currentTarget) onClose();}}>
    <div ref={dialog} role="dialog" aria-modal="true" aria-labelledby="viewer-title" className="image-viewer" onKeyDown={e => {
      if (e.key === "Escape" && !document.fullscreenElement) {e.preventDefault(); onClose();}
      if (e.key === "ArrowLeft") {e.preventDefault(); go(-1);}
      if (e.key === "ArrowRight") {e.preventDefault(); go(1);}
      if (e.key === "Tab") {const elements = Array.from(e.currentTarget.querySelectorAll<HTMLElement>('button:not([disabled]), a[href], input:not([disabled])')); if(!elements.length) return; const first=elements[0], last=elements[elements.length-1]; if(e.shiftKey && document.activeElement===first){e.preventDefault();last.focus();} else if(!e.shiftKey && document.activeElement===last){e.preventDefault();first.focus();}}
    }}>
      <div className="viewer-header"><div><h2 id="viewer-title">{image.title}</h2><p>{image.details}</p><p className="viewer-identity">{image.identity}</p></div><button ref={close} className="icon-button" aria-label="Close viewer" onClick={onClose}><X size={20}/></button></div>
      <div className="viewer-stage"><img ref={imageElement} src={image.url} alt={image.title} className={mode === "fit" ? "viewer-fit" : "viewer-scaled"} style={mode === "fit" ? undefined : {width: image.width * (mode === "native" ? 1 : scale), height: image.height * (mode === "native" ? 1 : scale)}}/></div>
      <div className="viewer-footer"><div className="viewer-controls"><button className="button secondary" aria-label="Previous image" disabled={images.length < 2} onClick={() => go(-1)}><ChevronLeft size={16}/> Previous</button><span aria-live="polite">{index+1} / {images.length}</span><button className="button secondary" aria-label="Next image" disabled={images.length < 2} onClick={() => go(1)}>Next <ChevronRight size={16}/></button></div>
      <div className="viewer-controls"><button className="button secondary" aria-label="Zoom out" onClick={() => zoom(1/1.5)}><ZoomOut size={16}/></button><button className="button secondary" aria-label="Zoom in" onClick={() => zoom(1.5)}><ZoomIn size={16}/></button><button className="button secondary" onClick={() => setMode("fit")} aria-pressed={mode === "fit"}>Fit to screen</button><button className="button secondary" onClick={() => {setMode("native");setScale(1);}} aria-pressed={mode === "native"}>Native 1:1</button><button className="button secondary" onClick={() => void toggleFullscreen()} aria-label={fullscreen ? "Exit fullscreen" : "Enter fullscreen"}><Maximize size={16}/></button><a className="button primary" href={image.url} download={image.filename}><ArrowDownToLine size={16}/> Save PNG</a></div></div>
      {fullscreenError && <p role="alert" className="viewer-error">{fullscreenError}</p>}
    </div>
  </div>;
}
