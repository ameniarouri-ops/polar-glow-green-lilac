import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowDownToLine, ArrowUpRight, BarChart3, BrainCircuit, Check, ChevronDown, CircleHelp, Clock3, Database, FileSpreadsheet, Gauge, LayoutDashboard, LoaderCircle, Menu, Moon, Play, ScanLine, ShieldCheck, Sparkles, Upload, Waves, X } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

export const Route = createFileRoute("/")({ component: SmartMoveApp });

type ActivityInfo = { id: number; name: string; display_name: string; description: string };
type Prediction = { observation: number; class_id: number; activity: string; display_name: string; description: string; decision_scores?: { activity: string; score: number }[] };
type Metric = { model: string; accuracy: number; precision_macro: number; recall_macro: number; f1_macro: number; training_time_s?: number; inference_time_s?: number };
type Meta = { observations: number; training_observations: number; test_observations: number; features: number; subjects: number; sampling_rate_hz: number; window_seconds: number; activities: ActivityInfo[]; model: string };
const API = import.meta.env.VITE_SMARTMOVE_API_URL || "http://127.0.0.1:8000";
const colors = ["#55d6be", "#70a7ff", "#a78bfa", "#f6bd60", "#f28482", "#62c5df"];
const iconFor = (id: number) => [Waves, ArrowUpRight, ArrowDownToLine, Activity, Gauge, Moon][id - 1] || Activity;
const pct = (n?: number) => typeof n === "number" ? (n * 100).toFixed(1) + "%" : "—";

function SmartMoveApp() {
  const [page, setPage] = useState("Overview");
  const [meta, setMeta] = useState<Meta | null>(null);
  const [health, setHealth] = useState<any>(null);
  const [metrics, setMetrics] = useState<Metric[]>([]);
  const [samples, setSamples] = useState<any[]>([]);
  const [sampleId, setSampleId] = useState("1");
  const [prediction, setPrediction] = useState<Prediction[] | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [fileName, setFileName] = useState("");
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    Promise.all([
      fetch(API + "/api/metadata").then(r => { if (!r.ok) throw new Error("API metadata unavailable"); return r.json(); }),
      fetch(API + "/api/health").then(r => r.json()),
      fetch(API + "/api/metrics").then(r => r.json()),
      fetch(API + "/api/samples").then(r => r.json()),
    ]).then(([m, h, met, sam]) => {
      setMeta(m); setHealth(h); setMetrics(met.test_metrics || []); setSamples(sam.samples || []);
    }).catch(e => setError(e.message + ". Start the SmartMove Python API to connect the interface."));
  }, []);

  const selectedSample = useMemo(() => samples.find(s => String(s.id) === sampleId), [samples, sampleId]);
  const bestMetric = useMemo(() => metrics.reduce<Metric | null>((best, row) => !best || Number(row.f1_macro) > Number(best.f1_macro) ? row : best, null), [metrics]);

  async function predictSample() {
    if (!selectedSample) return;
    setBusy(true); setError(""); setPrediction(null);
    try {
      const response = await fetch(API + "/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ rows: [selectedSample.values] }) });
      const data = await response.json(); if (!response.ok) throw new Error(data.detail || "Prediction failed");
      setPrediction(data.predictions);
    } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  }

  async function uploadCsv(file?: File) {
    if (!file) return;
    setBusy(true); setError(""); setPrediction(null); setFileName(file.name);
    try {
      const body = new FormData(); body.append("file", file);
      const response = await fetch(API + "/api/predict-csv", { method: "POST", body });
      const data = await response.json(); if (!response.ok) throw new Error(data.detail || "CSV validation failed");
      setPrediction(data.predictions);
    } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  }

  const nav = [
    { label: "Overview", icon: LayoutDashboard, group: "WORKSPACE" },
    { label: "Activity classifier", icon: ScanLine, group: "WORKSPACE" },
    { label: "Model performance", icon: BarChart3, group: "INTELLIGENCE" },
    { label: "Dataset explorer", icon: Database, group: "INTELLIGENCE" },
  ];
  const go = (label: string) => { setPage(label); setMobileOpen(false); setPrediction(null); setError(""); };

  return <div className="app-shell">
    <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}>
      <div className="brand"><div className="brand-icon"><Activity size={21}/></div><div><b>SMARTMOVE</b><span>ACTIVITY INTELLIGENCE</span></div><button className="mobile-close" onClick={() => setMobileOpen(false)}><X size={18}/></button></div>
      <div className="workspace-tag"><span className="live-dot"/><span>ML WORKSPACE</span><span className="tag-version">v1.0</span></div>
      {["WORKSPACE", "INTELLIGENCE"].map(group => <div className="nav-group" key={group}><p>{group}</p>{nav.filter(n => n.group === group).map(item => <button key={item.label} onClick={() => go(item.label)} className={page === item.label ? "nav-item active" : "nav-item"}><item.icon size={17}/><span>{item.label}</span>{page === item.label && <span className="nav-active"/>}</button>)}</div>)}
      <div className="sidebar-bottom"><div className="pipeline-status"><div className="status-icon"><ShieldCheck size={17}/></div><div><b>Model pipeline</b><span>{health?.model_loaded ? "Loaded and ready" : "Waiting for API"}</span></div><span className={health?.model_loaded ? "status-light ready" : "status-light"}/></div><div className="sidebar-foot">UCI HAR DATASET <span>·</span> 6 ACTIVITIES</div></div>
    </aside>
    {mobileOpen && <button className="mobile-scrim" onClick={() => setMobileOpen(false)} aria-label="Close navigation"/>}
    <main className="main-area">
      <header className="topbar"><button className="mobile-menu" onClick={() => setMobileOpen(true)}><Menu size={20}/></button><div className="breadcrumb">SmartMove <span>/</span> <b>{page}</b></div><div className="topbar-right"><div className="secure-label"><span className="live-dot"/> LOCAL INFERENCE</div><div className="avatar">AA</div></div></header>
      <div className="page-wrap">
        {error && <div className="notice error"><CircleHelp size={17}/><span>{error}</span><button onClick={() => setError("")}><X size={16}/></button></div>}
        {page === "Overview" && <><div className="hero-row"><div><div className="eyebrow"><Sparkles size={14}/> HUMAN ACTIVITY RECOGNITION</div><h1>Movement, <em>understood.</em></h1><p className="hero-copy">An intelligent activity-recognition workspace powered by smartphone sensor features and supervised machine learning.</p></div><div className="hero-chip"><span className="live-dot"/><span>{health?.model_loaded ? "MODEL ONLINE" : "CONNECTING TO MODEL"}</span></div></div>
          <div className="stat-grid"><Stat icon={<Database/>} label="Total observations" value={meta ? meta.observations.toLocaleString() : "—"} note="UCI HAR dataset"/><Stat icon={<ScanLine/>} label="Engineered features" value={meta?.features?.toString() || "—"} note="Per 2.56-second window"/><Stat icon={<Activity/>} label="Activity classes" value={meta?.activities?.length?.toString() || "6"} note="Six human movements"/><Stat icon={<BrainCircuit/>} label="Selected model" value="Linear SVM" note="Saved scikit-learn pipeline"/></div>
          <div className="content-grid"><section className="panel welcome-panel"><div className="panel-top"><div><div className="eyebrow">START HERE</div><h2>Explore the classifier</h2></div><span className="panel-icon"><ScanLine size={19}/></span></div><p>Run a prediction on a predefined observation or upload your own feature file. Every input is checked against the exact 561-feature schema before inference.</p><button className="primary-btn" onClick={() => go("Activity classifier")}>Open activity classifier <ArrowUpRight size={16}/></button><div className="panel-meta"><span><Check size={14}/> Feature-order validation</span><span><Check size={14}/> No model retraining</span></div></section>
          <section className="panel model-panel"><div className="panel-top"><div><div className="eyebrow">MODEL STATUS</div><h2>Inference engine</h2></div><span className="model-symbol"><BrainCircuit size={22}/></span></div><div className="model-name">Linear Support Vector Machine</div><div className="model-caption">Five-classifier benchmark · GroupKFold validation</div><div className="model-divider"/><div className="model-line"><span>Pipeline state</span><b className={health?.model_loaded ? "text-green" : ""}>{health?.model_loaded ? "Ready" : "Unavailable"}</b></div><div className="model-line"><span>Input dimensions</span><b>561 features</b></div><div className="model-line"><span>Output classes</span><b>6 activities</b></div></section></div>
          <section className="section-block"><div className="section-heading"><div><div className="eyebrow">RECOGNITION SPACE</div><h2>Six activities. One model.</h2></div><span className="section-note">UCI HUMAN ACTIVITY RECOGNITION</span></div><div className="activity-grid">{(meta?.activities || []).map((a, i) => { const Icon = iconFor(a.id); return <div className="activity-card" key={a.id}><div className="activity-icon" style={{color: colors[i], background: colors[i] + "16"}}><Icon size={20}/></div><b>{a.display_name}</b><span>{a.description}</span><div className="activity-index">CLASS 0{a.id}</div></div>; })}</div></section>
        </>}
        {page === "Activity classifier" && <><PageHeading eyebrow="PREDICTION WORKSPACE" title="Activity classifier" copy="Choose a known sensor window or upload a CSV. The saved pipeline performs inference without retraining."/><div className="classifier-grid"><section className="panel input-panel"><div className="panel-top"><div><div className="eyebrow">INPUT SOURCE 01</div><h2>Predefined observation</h2></div><span className="panel-icon"><ScanLine size={18}/></span></div><label className="field-label" htmlFor="sample">Select a test observation</label><div className="select-wrap"><select id="sample" value={sampleId} onChange={e => setSampleId(e.target.value)}>{samples.map(s => <option key={s.id} value={s.id}>Test observation #{s.id}</option>)}</select><ChevronDown size={16}/></div><div className="input-facts"><div><span>FEATURE VECTOR</span><b>561 dimensions</b></div><div><span>DATA TYPE</span><b>Numeric sensor features</b></div></div><button className="primary-btn full" disabled={!selectedSample || busy} onClick={predictSample}>{busy ? <LoaderCircle className="spin" size={16}/> : <Play size={16}/>} Run prediction</button><div className="divider-label"><span>OR</span></div><div className="eyebrow">INPUT SOURCE 02</div><h2 className="upload-title">Upload your CSV</h2><label className="upload-zone"><input type="file" accept=".csv,text/csv" onChange={e => uploadCsv(e.target.files?.[0])}/><div className="upload-icon"><Upload size={21}/></div><b>{fileName || "Choose a CSV file"}</b><span>561 named columns · One or more rows</span><small>CSV only · Numeric values · Exact feature order</small></label></section>
          <section className="panel result-panel"><div className="panel-top"><div><div className="eyebrow">MODEL OUTPUT</div><h2>Prediction results</h2></div><span className="panel-icon"><Waves size={18}/></span></div>{!prediction && <div className="empty-result"><div className="empty-orbit"><BrainCircuit size={29}/></div><b>Ready when you are</b><span>Your predicted activity will appear here after you run the classifier.</span><div className="empty-checks"><span><Check size={14}/> 561-feature schema</span><span><Check size={14}/> Numeric validation</span><span><Check size={14}/> Saved model inference</span></div></div>}{prediction && <div className="predictions">{prediction.map(p => { const color = colors[p.class_id - 1] || colors[0]; const Icon = iconFor(p.class_id); return <div className="prediction-result" key={p.observation}><div className="result-kicker">OBSERVATION {String(p.observation).padStart(2,"0")} <span>CLASS {p.class_id}</span></div><div className="result-activity"><div className="result-icon" style={{background:color+"18",color}}><Icon size={24}/></div><div><h3>{p.display_name}</h3><p>{p.description}</p></div></div>{p.decision_scores && <div className="score-list"><span className="field-label">SVM DECISION SCORES · NOT PROBABILITIES</span>{p.decision_scores.map(s => <div className="score-row" key={s.activity}><span>{s.activity.replaceAll("_"," ")}</span><b>{s.score.toFixed(3)}</b></div>)}</div>}</div>; })}<div className="validated-banner"><ShieldCheck size={16}/> Input validated · {prediction.length} observation{prediction.length === 1 ? "" : "s"} classified</div></div>}</section></div><div className="info-strip"><ShieldCheck size={17}/><span><b>Validation first.</b> The API rejects missing, unexpected, duplicate, misordered, non-numeric and non-finite feature values. Invalid rows are never silently dropped.</span></div></>}
        {page === "Model performance" && <><PageHeading eyebrow="EVALUATION & COMPARISON" title="Model performance" copy="Compare the five supervised classifiers using the official held-out test metrics recorded by the training pipeline."/><section className="panel chart-panel"><div className="panel-top"><div><div className="eyebrow">OFFICIAL TEST SPLIT</div><h2>Macro F1 by model</h2></div><span className="chart-unit">SCORE / 100</span></div>{metrics.length ? <div className="chart-wrap"><ResponsiveContainer width="100%" height={300}><BarChart data={metrics.map(m => ({...m, label: String(m.model).replaceAll("_"," ").toUpperCase(), score: Number(m.f1_macro)*100}))} margin={{top:10,right:20,left:0,bottom:30}}><CartesianGrid strokeDasharray="3 3" stroke="#23354a" vertical={false}/><XAxis dataKey="label" tick={{fill:"#91a4b9",fontSize:11}} angle={-12} textAnchor="end" axisLine={false} tickLine={false}/><YAxis domain={[0,100]} tick={{fill:"#91a4b9",fontSize:11}} axisLine={false} tickLine={false}/><Tooltip contentStyle={{background:"#101e30",border:"1px solid #294057",borderRadius:12,color:"#e8eef7"}} formatter={(v:any) => [Number(v).toFixed(2)+"%","Macro F1"]}/><Bar dataKey="score" radius={[7,7,0,0]}>{metrics.map((m,i)=><Cell key={m.model} fill={m.model === "svm_linear" ? "#55d6be" : colors[i%colors.length]} />)}</Bar></BarChart></ResponsiveContainer></div> : <EmptyState text="Model metrics will appear when the Python API is connected and results/test_metrics.csv is available."/>}</section><section className="panel table-panel"><div className="panel-top"><div><div className="eyebrow">MODEL LEADERBOARD</div><h2>Evaluation metrics</h2></div></div><div className="table-scroll"><table><thead><tr><th>MODEL</th><th>ACCURACY</th><th>MACRO PRECISION</th><th>MACRO RECALL</th><th>MACRO F1</th></tr></thead><tbody>{metrics.map(m=><tr key={m.model}><td><b>{String(m.model).replaceAll("_"," ").toUpperCase()}</b>{m.model==="svm_linear" && <span className="best-tag">SELECTED</span>}</td><td>{pct(Number(m.accuracy))}</td><td>{pct(Number(m.precision_macro))}</td><td>{pct(Number(m.recall_macro))}</td><td className="metric-strong">{pct(Number(m.f1_macro))}</td></tr>)}</tbody></table></div></section></>}
        {page === "Dataset explorer" && <><PageHeading eyebrow="DATA INTELLIGENCE" title="Dataset explorer" copy="A quick overview of the UCI HAR benchmark and the sensor-feature representation used by SmartMove."/><div className="stat-grid"><Stat icon={<Database/>} label="Total windows" value={meta?.observations?.toLocaleString() || "10,299"} note="2.56-second windows"/><Stat icon={<Activity/>} label="Participants" value={String(meta?.subjects || 30)} note="Human subjects"/><Stat icon={<Waves/>} label="Sampling frequency" value={String(meta?.sampling_rate_hz || 50)+" Hz"} note="Smartphone inertial sensors"/><Stat icon={<Clock3/>} label="Window overlap" value="50%" note="Adjacent time windows"/></div><section className="panel feature-panel"><div className="eyebrow">FEATURE SPACE</div><h2>561 engineered sensor features</h2><p>The model does not consume raw accelerometer or gyroscope streams. Each input row represents features already extracted from a fixed sensor window, including time-domain and frequency-domain statistics.</p><div className="feature-chips"><span>Body acceleration</span><span>Gravity acceleration</span><span>Body acceleration jerk</span><span>Gyroscope</span><span>Magnitude features</span><span>Frequency-domain features</span></div><div className="dataset-split"><div><span>TRAINING SPLIT</span><b>7,352</b><small>observations</small></div><div><span>OFFICIAL TEST SPLIT</span><b>2,947</b><small>observations</small></div><div><span>ACTIVITY CLASSES</span><b>06</b><small>target categories</small></div></div></section><div className="info-strip"><CircleHelp size={17}/><span>To classify new phone sensor readings, the original UCI feature-extraction pipeline must first be reproduced. This app accepts the 561 engineered features, not arbitrary raw sensor data.</span></div></>}
        <footer className="footer"><span>SMARTMOVE <i>·</i> HUMAN ACTIVITY RECOGNITION</span><span>PYTHON · SCIKIT-LEARN · VITE</span></footer>
      </div>
    </main>
  </div>;
}

function Stat({icon,label,value,note}:{icon:React.ReactNode;label:string;value:string;note:string}) { return <div className="stat-card"><div className="stat-top"><span>{label}</span><i>{icon}</i></div><strong>{value}</strong><small>{note}</small></div>; }
function PageHeading({eyebrow,title,copy}:{eyebrow:string;title:string;copy:string}) { return <div className="page-heading"><div className="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{copy}</p></div>; }
function EmptyState({text}:{text:string}) { return <div className="empty-state">{text}</div>; }
