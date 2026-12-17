import { type ComponentType, type ReactNode } from "react";
import { Activity, Boxes, ChevronLeft, ChevronRight, Clock3, GalleryHorizontal, LayoutDashboard, Settings2, Sparkles } from "lucide-react";

export type Page = "Overview" | "Studio" | "Latent Explorer" | "Gallery" | "History" | "Models" | "Analytics" | "Settings";
const navigation: {name: Page; icon: ComponentType<{size?: number}>}[] = [
  {name: "Overview", icon: LayoutDashboard}, {name: "Studio", icon: Sparkles}, {name: "Latent Explorer", icon: Activity},
  {name: "Gallery", icon: GalleryHorizontal}, {name: "History", icon: Clock3},
  {name: "Models", icon: Boxes}, {name: "Analytics", icon: Activity}, {name: "Settings", icon: Settings2},
];

export function Shell({page, setPage, collapsed, setCollapsed, online, model, children}: {
  page: Page; setPage: (page: Page) => void; collapsed: boolean; setCollapsed: (value: boolean) => void;
  online: boolean; model?: string; children: ReactNode;
}) {
  return <div className={`app-shell ${collapsed ? "sidebar-collapsed" : ""}`}>
    <aside className="sidebar">
      <div className="brand-row"><div className="brand-mark"><span /> <span /> <span /> <span /></div><div className="brand-copy"><strong>neura<span>canvas</span></strong><small>CREATIVE STUDIO</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <nav aria-label="Main navigation">{navigation.map(({name, icon: Icon}) => <button key={name} title={name} aria-current={page === name ? "page" : undefined} className={`nav-item ${page === name ? "active" : ""}`} onClick={() => setPage(name)}><Icon size={18}/><span>{name}</span>{page === name && <i />}</button>)}</nav>
      <div className="sidebar-bottom"><div className="local-note"><span className={`status-dot ${online ? "on" : ""}`}/><div><strong>Local workspace</strong><small>{online ? "Ready to create" : "Backend unavailable"}</small></div></div><button className="collapse" aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={() => setCollapsed(!collapsed)}>{collapsed ? <ChevronRight size={16}/> : <ChevronLeft size={16}/>}</button></div>
    </aside>
    <div className="workspace"><header className="topbar"><div className="breadcrumbs"><span>Workspace</span><span className="slash">/</span><strong>{page}</strong></div><div className="top-status"><span className="model-status"><span className={`status-dot ${online && model ? "on" : ""}`}/>{model ?? "No model selected"}</span><span className={`connection ${online ? "online" : "offline"}`}><span className={`status-dot ${online ? "on" : ""}`}/>{online ? "Local backend online" : "Backend unavailable"}</span></div></header><main>{children}</main></div>
  </div>;
}

export function PageTitle({eyebrow, title, description, action}: {eyebrow: string; title: string; description: string; action?: ReactNode}) {
  return <div className="page-title"><div><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}

export function SectionTitle({title, detail, action}: {title: string; detail?: string; action?: ReactNode}) {
  return <div className="section-title"><div><h2>{title}</h2>{detail && <p>{detail}</p>}</div>{action}</div>;
}
