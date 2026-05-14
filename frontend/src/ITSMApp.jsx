/**
 * ITSMApp.jsx — Updated frontend with real API calls to the FastAPI backend.
 *
 * Changes from the original:
 *  - runPredictions() now POSTs the uploaded file to /predict-batch
 *    instead of returning hardcoded mock data.
 *  - BACKEND_URL can be set via VITE_BACKEND_URL environment variable;
 *    defaults to http://localhost:8000 for local development.
 *  - An error banner is shown when the API is unreachable.
 *  - All mock data and the 4.2-second simulated loop have been removed.
 */

import { useState, useCallback, useRef } from "react";

// ─── Backend URL ──────────────────────────────────────────────────────────────
// During local dev:      http://localhost:8000  (FastAPI default)
// After deployment:      set VITE_BACKEND_URL in your .env or hosting dashboard
const BACKEND_URL =
  (typeof import.meta !== "undefined" && import.meta.env?.VITE_BACKEND_URL) ||
  "http://localhost:8000";

// ─── Constants ────────────────────────────────────────────────────────────────
const IMPACT_COLOR  = { "1 - High": "#c0392b", "2 - Medium": "#e67e22", "3 - Low": "#27ae60" };
const URGENCY_COLOR = { "1 - High": "#c0392b", "2 - Medium": "#e67e22", "3 - Low": "#27ae60" };
const TIME_COLOR    = { Quick: "#27ae60", Normal: "#2980b9", Slow: "#e67e22", Lengthy: "#8e44ad" };
const IMPACT_ICON   = { "1 - High": "🔴", "2 - Medium": "🟡", "3 - Low": "🟢" };
const URGENCY_ICON  = { "1 - High": "🔴", "2 - Medium": "🟡", "3 - Low": "🟢" };
const TIME_ICON     = { Quick: "🟢", Normal: "🔵", Slow: "🟡", Lengthy: "🔴" };

const GROUP_COLORS = [
  "#1E5FAD","#1B7A3E","#A05A00","#6B3FA0","#B52B27",
  "#0A7B7B","#7A5C1E","#2E4057","#5C4033","#3B5E2B",
];

const STAGE_LABELS = {
  5:   "Uploading file…",
  20:  "Generating embeddings…",
  45:  "ML: predicting categories…",
  65:  "ML: predicting duration & groups…",
  85:  "GenAI: RAG retrieval + reasoning…",
  98:  "Almost done…",
  100: "Complete!",
};

const STAGE_LABELS_ML = {
  5:   "Uploading file…",
  30:  "ML: predicting categories…",
  65:  "ML: predicting impact, urgency, time…",
  90:  "Finalising…",
  100: "Complete!",
};

// ─── Colour Palette ───────────────────────────────────────────────────────────
const C = {
  bg:        "#FAFAF8",
  surface:   "#FFFFFF",
  border:    "#E8E4DC",
  text:      "#1A1917",
  muted:     "#6B6860",
  accent:    "#1E5FAD",
  accentLt:  "#E8F1FB",
  success:   "#1B7A3E",
  successLt: "#E8F5EE",
  warn:      "#A05A00",
  warnLt:    "#FFF3E0",
  danger:    "#B52B27",
  dangerLt:  "#FDECEA",
  purple:    "#6B3FA0",
  purpleLt:  "#F3EDFA",
  teal:      "#0A7B7B",
  tealLt:    "#E0F4F4",
};

// ─── Micro components ─────────────────────────────────────────────────────────
const Badge = ({ label, bg, fg }) => (
  <span style={{
    background: bg, color: fg, fontSize: 11, fontWeight: 600,
    padding: "2px 8px", borderRadius: 4, letterSpacing: "0.03em",
    display: "inline-block",
  }}>{label}</span>
);

const MetricCard = ({ value, label, color, icon }) => (
  <div style={{
    background: C.surface, border: `1px solid ${C.border}`, borderRadius: 12,
    padding: "18px 16px", textAlign: "center", flex: 1, minWidth: 110,
  }}>
    <div style={{ fontSize: 28, fontWeight: 700, color, lineHeight: 1, fontFamily: "Georgia, serif" }}>
      {value}
    </div>
    <div style={{ fontSize: 11, color: C.muted, marginTop: 6, fontWeight: 500, letterSpacing: "0.04em" }}>
      {icon && <span style={{ marginRight: 4 }}>{icon}</span>}{label.toUpperCase()}
    </div>
  </div>
);

const ProgressBar = ({ pct, label }) => (
  <div style={{ margin: "20px 0" }}>
    <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
      <span style={{ fontSize: 13, color: C.muted }}>{label}</span>
      <span style={{ fontSize: 13, fontWeight: 600, color: C.text }}>{pct}%</span>
    </div>
    <div style={{ background: C.border, borderRadius: 99, height: 6, overflow: "hidden" }}>
      <div style={{
        width: `${pct}%`, height: "100%",
        background: `linear-gradient(90deg, ${C.accent} 0%, #4A90D9 100%)`,
        borderRadius: 99, transition: "width 0.4s ease",
      }} />
    </div>
  </div>
);

const Tag = ({ children, color, bg }) => (
  <span style={{
    background: bg || C.accentLt, color: color || C.accent,
    padding: "2px 10px", borderRadius: 99, fontSize: 12, fontWeight: 500,
  }}>{children}</span>
);

function MiniBarChart({ data, colors }) {
  const max = Math.max(...Object.values(data));
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      {Object.entries(data).map(([label, val]) => (
        <div key={label} style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span style={{ fontSize: 12, color: C.muted, width: 100, textAlign: "right", flexShrink: 0 }}>{label}</span>
          <div style={{ flex: 1, background: C.border, borderRadius: 4, height: 18, overflow: "hidden" }}>
            <div style={{
              width: `${max ? (val / max) * 100 : 0}%`, height: "100%",
              background: colors?.[label] || C.accent, borderRadius: 4,
              display: "flex", alignItems: "center", paddingLeft: 6,
              transition: "width 0.6s ease",
            }}>
              {val > 0 && (
                <span style={{ fontSize: 11, color: "#fff", fontWeight: 600 }}>{val}</span>
              )}
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

function TicketCard({ row, index }) {
  const [open, setOpen] = useState(false);
  const impConf = row.impact_confidence ?? 1;
  const urgConf = row.urgency_confidence ?? 1;
  const isOverride = !!row.genai_override;

  return (
    <div style={{
      border: `1px solid ${C.border}`, borderRadius: 10, overflow: "hidden",
      background: C.surface, marginBottom: 8,
    }}>
      <button
        onClick={() => setOpen(o => !o)}
        style={{
          width: "100%", background: "none", border: "none", cursor: "pointer",
          padding: "12px 16px", textAlign: "left",
          display: "flex", alignItems: "center", gap: 12,
        }}
      >
        <span style={{ fontSize: 11, color: C.muted, fontWeight: 600, flexShrink: 0 }}>#{index + 1}</span>
        <span style={{ flex: 1, fontSize: 13, color: C.text, fontWeight: 500, textAlign: "left" }}>
          {row.description?.slice(0, 72)}{row.description?.length > 72 ? "…" : ""}
        </span>
        <div style={{ display: "flex", gap: 6, flexShrink: 0, alignItems: "center" }}>
          <Tag bg={C.dangerLt} color={C.danger}>
            {IMPACT_ICON[row.impact]} {row.impact}
          </Tag>
          <Tag bg={C.purpleLt} color={C.purple}>
            {TIME_ICON[row.predicted_resolution_time]} {row.predicted_resolution_time}
          </Tag>
          {row.predicted_assignment_group && (
            <Tag bg={C.tealLt} color={C.teal}>
              👥 {row.predicted_assignment_group}
            </Tag>
          )}
          {isOverride && <Badge label="⚠ Override" bg={C.warnLt} fg={C.warn} />}
          <span style={{ color: C.muted, fontSize: 14, marginLeft: 4 }}>{open ? "▲" : "▼"}</span>
        </div>
      </button>

      {open && (
        <div style={{ padding: "0 16px 16px", borderTop: `1px solid ${C.border}` }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginTop: 14 }}>
            <div>
              <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.06em", color: C.muted, marginBottom: 8 }}>ML PREDICTIONS</div>
              <table style={{ fontSize: 13, width: "100%", borderCollapse: "collapse" }}>
                <tbody>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Impact</td>
                    <td style={{ fontWeight: 600, color: IMPACT_COLOR[row.ml_impact] }}>
                      {IMPACT_ICON[row.ml_impact]} {row.ml_impact || "—"}
                      <span style={{ color: impConf < 0.5 ? C.warn : C.success, marginLeft: 6, fontSize: 12 }}>
                        ({(impConf * 100).toFixed(0)}%)
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Urgency</td>
                    <td style={{ fontWeight: 600, color: URGENCY_COLOR[row.ml_urgency] }}>
                      {URGENCY_ICON[row.ml_urgency]} {row.ml_urgency || "—"}
                      <span style={{ color: urgConf < 0.5 ? C.warn : C.success, marginLeft: 6, fontSize: 12 }}>
                        ({(urgConf * 100).toFixed(0)}%)
                      </span>
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Category</td>
                    <td><code style={{ fontSize: 12, background: C.bg, padding: "1px 6px", borderRadius: 4 }}>{row.predicted_category || "—"}</code></td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Subcategory</td>
                    <td><code style={{ fontSize: 12, background: C.bg, padding: "1px 6px", borderRadius: 4 }}>{row.predicted_subcategory || "—"}</code></td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Assign Group</td>
                    <td>
                      <code style={{ fontSize: 12, background: C.tealLt, color: C.teal, padding: "1px 6px", borderRadius: 4 }}>
                        {row.predicted_assignment_group || "—"}
                      </code>
                      {row.assignment_group_confidence != null && (
                        <span style={{ color: row.assignment_group_confidence < 0.5 ? C.warn : C.success, marginLeft: 6, fontSize: 12 }}>
                          ({(row.assignment_group_confidence * 100).toFixed(0)}%)
                        </span>
                      )}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
            <div>
              <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.06em", color: C.muted, marginBottom: 8 }}>FINAL (GENAI VALIDATED)</div>
              <table style={{ fontSize: 13, width: "100%", borderCollapse: "collapse" }}>
                <tbody>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Impact</td>
                    <td style={{ fontWeight: 700, color: IMPACT_COLOR[row.impact] }}>
                      {IMPACT_ICON[row.impact]} {row.impact}
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Urgency</td>
                    <td style={{ fontWeight: 700, color: URGENCY_COLOR[row.urgency] }}>
                      {URGENCY_ICON[row.urgency]} {row.urgency}
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Resolution</td>
                    <td style={{ fontWeight: 700, color: TIME_COLOR[row.predicted_resolution_time] }}>
                      {TIME_ICON[row.predicted_resolution_time]} {row.predicted_resolution_time}
                    </td>
                  </tr>
                  <tr>
                    <td style={{ color: C.muted, padding: "3px 0", paddingRight: 12 }}>Assign Group</td>
                    <td style={{ fontWeight: 700, color: C.teal }}>
                      👥 {row.predicted_assignment_group || "—"}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10, marginTop: 14 }}>
            {[
              ["Why this impact?", row.impact_reason],
              ["Why this urgency?", row.urgency_reason],
              ["Why this time bucket?", row.time_reason],
            ].map(([title, text]) => (
              <div key={title} style={{ background: C.bg, border: `1px solid ${C.border}`, borderRadius: 8, padding: "10px 12px" }}>
                <div style={{ fontSize: 11, fontWeight: 700, color: C.muted, marginBottom: 4 }}>{title.toUpperCase()}</div>
                <div style={{ fontSize: 12, color: C.text, fontStyle: "italic", lineHeight: 1.5 }}>{text || "—"}</div>
              </div>
            ))}
          </div>

          {row.instant_fix && (
            <div style={{
              marginTop: 10, background: C.successLt,
              borderLeft: `4px solid ${C.success}`, borderRadius: 6,
              padding: "10px 14px",
            }}>
              <div style={{ fontSize: 11, fontWeight: 700, color: C.success, marginBottom: 4 }}>⚡ INSTANT FIX</div>
              <div style={{ fontSize: 13, color: "#1b5e20", lineHeight: 1.5 }}>{row.instant_fix}</div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ResultsTable({ data }) {
  const [filterImpact,  setFilterImpact]  = useState([]);
  const [filterUrgency, setFilterUrgency] = useState([]);
  const [filterTime,    setFilterTime]    = useState([]);
  const [filterGroup,   setFilterGroup]   = useState([]);

  const impactOptions  = ["1 - High", "2 - Medium", "3 - Low"];
  const urgencyOptions = ["1 - High", "2 - Medium", "3 - Low"];
  const timeOptions    = ["Quick", "Normal", "Slow", "Lengthy"];
  const groupOptions   = [...new Set(data.map(r => r.predicted_assignment_group).filter(Boolean))].sort();

  const toggle = (set, setter, val) => {
    setter(prev => prev.includes(val) ? prev.filter(v => v !== val) : [...prev, val]);
  };

  const filtered = data.filter(r => {
    if (filterImpact.length  && !filterImpact.includes(r.impact))                    return false;
    if (filterUrgency.length && !filterUrgency.includes(r.urgency))                  return false;
    if (filterTime.length    && !filterTime.includes(r.predicted_resolution_time))   return false;
    if (filterGroup.length   && !filterGroup.includes(r.predicted_assignment_group)) return false;
    return true;
  });

  const FilterGroup = ({ label, options, active, onToggle, colorMap }) => (
    <div>
      <div style={{ fontSize: 11, fontWeight: 700, color: C.muted, letterSpacing: "0.04em", marginBottom: 6 }}>{label.toUpperCase()}</div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {options.map(opt => {
          const sel = active.includes(opt);
          return (
            <button key={opt} onClick={() => onToggle(opt)} style={{
              fontSize: 12, padding: "4px 10px", borderRadius: 99, cursor: "pointer",
              border: `1.5px solid ${sel ? (colorMap?.[opt] || C.accent) : C.border}`,
              background: sel ? (colorMap?.[opt] || C.accent) : C.surface,
              color: sel ? "#fff" : C.text, fontWeight: sel ? 600 : 400,
              transition: "all 0.15s",
            }}>{opt}</button>
          );
        })}
      </div>
    </div>
  );

  const cols = [
    { key: "description",                label: "Description",     width: "22%" },
    { key: "predicted_category",         label: "Category",        width: "10%" },
    { key: "predicted_subcategory",      label: "Subcategory",     width: "10%" },
    { key: "predicted_assignment_group", label: "Assign Group",    width: "11%" },
    { key: "impact",                     label: "Impact",          width: "9%"  },
    { key: "urgency",                    label: "Urgency",         width: "9%"  },
    { key: "predicted_resolution_time",  label: "Resolution",      width: "8%"  },
    { key: "genai_override",             label: "Override?",       width: "7%"  },
    { key: "instant_fix",                label: "Instant Fix",     width: "14%" },
  ];

  return (
    <div>
      <div style={{ display: "flex", gap: 20, marginBottom: 16, flexWrap: "wrap" }}>
        <FilterGroup label="Impact"     options={impactOptions}  active={filterImpact}  onToggle={v => toggle(filterImpact,  setFilterImpact,  v)} colorMap={IMPACT_COLOR}  />
        <FilterGroup label="Urgency"    options={urgencyOptions} active={filterUrgency} onToggle={v => toggle(filterUrgency, setFilterUrgency, v)} colorMap={URGENCY_COLOR} />
        <FilterGroup label="Resolution" options={timeOptions}    active={filterTime}    onToggle={v => toggle(filterTime,    setFilterTime,    v)} colorMap={TIME_COLOR}    />
        {groupOptions.length > 0 && (
          <FilterGroup label="Assignment Group" options={groupOptions} active={filterGroup} onToggle={v => toggle(filterGroup, setFilterGroup, v)} />
        )}
      </div>
      <div style={{ fontSize: 12, color: C.muted, marginBottom: 10 }}>
        Showing <strong style={{ color: C.text }}>{filtered.length}</strong> of <strong style={{ color: C.text }}>{data.length}</strong> tickets
      </div>
      <div style={{ overflowX: "auto", border: `1px solid ${C.border}`, borderRadius: 10 }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12, tableLayout: "fixed" }}>
          <thead>
            <tr style={{ background: C.bg }}>
              {cols.map(c => (
                <th key={c.key} style={{
                  padding: "10px 12px", textAlign: "left", fontWeight: 700,
                  color: C.muted, fontSize: 11, letterSpacing: "0.04em",
                  borderBottom: `1px solid ${C.border}`, width: c.width,
                }}>{c.label.toUpperCase()}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {filtered.map((row, i) => (
              <tr key={i} style={{ background: i % 2 === 0 ? C.surface : C.bg }}>
                <td style={{ padding: "9px 12px", color: C.text, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={row.description}>
                  {row.description?.slice(0, 50)}{row.description?.length > 50 ? "…" : ""}
                </td>
                <td style={{ padding: "9px 12px" }}>{row.predicted_category || "—"}</td>
                <td style={{ padding: "9px 12px", color: C.muted }}>{row.predicted_subcategory || "—"}</td>
                <td style={{ padding: "9px 12px" }}>
                  {row.predicted_assignment_group
                    ? <span style={{ background: C.tealLt, color: C.teal, fontSize: 11, fontWeight: 600, padding: "2px 7px", borderRadius: 4 }}>
                        {row.predicted_assignment_group}
                      </span>
                    : <span style={{ color: C.muted }}>—</span>}
                </td>
                <td style={{ padding: "9px 12px", fontWeight: 600, color: IMPACT_COLOR[row.impact] }}>
                  {IMPACT_ICON[row.impact]} {row.impact}
                </td>
                <td style={{ padding: "9px 12px", fontWeight: 600, color: URGENCY_COLOR[row.urgency] }}>
                  {URGENCY_ICON[row.urgency]} {row.urgency}
                </td>
                <td style={{ padding: "9px 12px", color: TIME_COLOR[row.predicted_resolution_time], fontWeight: 600 }}>
                  {TIME_ICON[row.predicted_resolution_time]} {row.predicted_resolution_time}
                </td>
                <td style={{ padding: "9px 12px" }}>
                  {row.genai_override
                    ? <Badge label="⚠ Overridden" bg={C.warnLt} fg={C.warn} />
                    : <Badge label="✓ ML kept"    bg={C.successLt} fg={C.success} />}
                </td>
                <td style={{ padding: "9px 12px", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={row.instant_fix}>
                  {row.instant_fix?.slice(0, 40)}{row.instant_fix?.length > 40 ? "…" : ""}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {filtered.length === 0 && (
          <div style={{ padding: 32, textAlign: "center", color: C.muted, fontSize: 14 }}>
            No tickets match the current filters.
          </div>
        )}
      </div>
    </div>
  );
}

// ─── Main App ─────────────────────────────────────────────────────────────────
export default function ITSMApp() {
  const [file,        setFile]        = useState(null);
  const [useGenAI,    setUseGenAI]    = useState(true);
  const [running,     setRunning]     = useState(false);
  const [progress,    setProgress]    = useState(0);
  const [progLabel,   setProgLabel]   = useState("");
  const [results,     setResults]     = useState(null);
  const [activeTab,   setActiveTab]   = useState("summary");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [apiError,    setApiError]    = useState(null);
  const fileRef = useRef();

  // ── Progress ticker (cosmetic — real progress is server-side) ──────────────
  const tickProgress = async (stages) => {
    for (const [pct, label] of Object.entries(stages)) {
      await new Promise(r => setTimeout(r, 350));
      setProgress(Number(pct));
      setProgLabel(label);
      if (Number(pct) >= 85) break;  // hold at 85 until API responds
    }
  };

  // ── Real API call ──────────────────────────────────────────────────────────
  const runPredictions = useCallback(async () => {
    if (!file) return;
    setRunning(true);
    setProgress(0);
    setResults(null);
    setApiError(null);

    const stages = useGenAI ? STAGE_LABELS : STAGE_LABELS_ML;

    // Start cosmetic ticker in parallel
    tickProgress(stages);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("use_genai", useGenAI ? "true" : "false");

      const response = await fetch(`${BACKEND_URL}/predict-batch`, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({ detail: response.statusText }));
        throw new Error(err.detail || `Server error ${response.status}`);
      }

      const data = await response.json();
      setProgress(100);
      setProgLabel("Complete!");
      setResults(data);
      setActiveTab("summary");
    } catch (err) {
      setApiError(
        err.message.includes("fetch")
          ? `Cannot reach backend at ${BACKEND_URL}. Is the FastAPI server running?`
          : err.message
      );
      setProgress(0);
    } finally {
      setRunning(false);
    }
  }, [file, useGenAI]);

  // ── Summary stats ──────────────────────────────────────────────────────────
  const stats = results ? {
    highImpact:   results.filter(r => r.impact === "1 - High").length,
    highUrgency:  results.filter(r => r.urgency === "1 - High").length,
    lengthy:      results.filter(r => r.predicted_resolution_time === "Lengthy").length,
    overrides:    results.filter(r => r.genai_override).length,
    uniqueGroups: new Set(results.map(r => r.predicted_assignment_group).filter(Boolean)).size,
    total:        results.length,
  } : null;

  const impactDist  = results ? Object.fromEntries(["1 - High","2 - Medium","3 - Low"].map(v => [v, results.filter(r => r.impact === v).length])) : {};
  const urgencyDist = results ? Object.fromEntries(["1 - High","2 - Medium","3 - Low"].map(v => [v, results.filter(r => r.urgency === v).length])) : {};
  const timeDist    = results ? Object.fromEntries(["Quick","Normal","Slow","Lengthy"].map(v => [v, results.filter(r => r.predicted_resolution_time === v).length])) : {};
  const groupDist   = results ? (() => {
    const counts = {};
    results.forEach(r => { if (r.predicted_assignment_group) counts[r.predicted_assignment_group] = (counts[r.predicted_assignment_group] || 0) + 1; });
    return Object.fromEntries(Object.entries(counts).sort((a, b) => b[1] - a[1]));
  })() : {};

  const downloadCSV = () => {
    if (!results) return;
    const cols = Object.keys(results[0]);
    const rows = results.map(r => cols.map(c => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(","));
    const csv  = [cols.join(","), ...rows].join("\n");
    const url  = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
    const a    = document.createElement("a"); a.href = url; a.download = "itsm_predictions.csv"; a.click();
    URL.revokeObjectURL(url);
  };

  const downloadSample = () => {
    const sample = `description,contact_type,location,caller_id
Email service unavailable for all users,Phone,Location 204,Caller 1904
VPN access request for new employee,Self service,Location 161,Caller 290
Ransomware detected on finance workstation,Phone,Location 143,Caller 4514
Database migration project,Email,Location 108,Caller 90
Printer installation in DC-West,Phone,Location 204,Caller 1441
Memory leak causing Teams to crash repeatedly,Phone,Location 161,Caller 1904
Phishing email campaign targeting finance team,Email,Location 143,Caller 290
SSL certificate expired on production DB,Direct opening,Location 204,Caller 4514
Deploy security patches to 28 servers,Email,Location 108,Caller 90
High failure rate in payment sync service,Phone,Location 161,Caller 1441`;
    const url = URL.createObjectURL(new Blob([sample], { type: "text/csv" }));
    const a   = document.createElement("a"); a.href = url; a.download = "sample_tickets.csv"; a.click();
    URL.revokeObjectURL(url);
  };

  const TABS = [
    { id: "summary", label: "Summary" },
    { id: "details", label: "Ticket Details" },
    { id: "table",   label: "Results Table" },
  ];

  return (
    <div style={{ minHeight: "100vh", background: C.bg, fontFamily: "'Georgia', serif", display: "flex", flexDirection: "column" }}>

      <header style={{
        background: C.surface, borderBottom: `1px solid ${C.border}`,
        padding: "0 28px", display: "flex", alignItems: "center", gap: 16, height: 58,
        position: "sticky", top: 0, zIndex: 100,
      }}>
        <span style={{ fontSize: 22, marginRight: 2 }}>🎫</span>
        <div>
          <span style={{ fontSize: 17, fontWeight: 700, color: C.text, letterSpacing: "-0.02em" }}>ITSM Ticket Classifier</span>
          <span style={{ fontSize: 12, color: C.muted, marginLeft: 10 }}>ML + GenAI (Groq)</span>
        </div>
        <div style={{ flex: 1 }} />
        <button
          onClick={() => setSidebarOpen(o => !o)}
          style={{ background: "none", border: `1px solid ${C.border}`, borderRadius: 8, padding: "5px 12px", cursor: "pointer", fontSize: 13, color: C.muted }}
        >
          {sidebarOpen ? "◀ Hide panel" : "▶ Show panel"}
        </button>
      </header>

      <div style={{ display: "flex", flex: 1 }}>

        {sidebarOpen && (
          <aside style={{
            width: 260, background: C.surface, borderRight: `1px solid ${C.border}`,
            padding: "24px 18px", flexShrink: 0, display: "flex", flexDirection: "column", gap: 20,
          }}>
            <div>
              <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.05em", color: C.muted, marginBottom: 10 }}>HOW IT WORKS</div>
              <div style={{ fontSize: 12, color: C.text, lineHeight: 1.7 }}>
                <strong>Required column</strong><br />
                <code style={{ background: C.bg, padding: "1px 5px", borderRadius: 3 }}>description</code>
                <br /><br />
                <strong>Optional columns</strong> (improve accuracy)<br />
                <code style={{ background: C.bg, padding: "1px 5px", borderRadius: 3 }}>contact_type</code>{" "}
                <code style={{ background: C.bg, padding: "1px 5px", borderRadius: 3 }}>location</code>{" "}
                <code style={{ background: C.bg, padding: "1px 5px", borderRadius: 3 }}>caller_id</code>
              </div>
            </div>

            <div>
              <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.05em", color: C.muted, marginBottom: 10 }}>PIPELINE STAGES</div>
              {[
                ["🔢", "Embed description"],
                ["🤖", "ML → category & subcategory"],
                ["🧠", "GenAI → fill missing fields"],
                ["📊", "ML → impact + urgency + time"],
                ["👥", "ML → assignment group"],
                ["✨", "GenAI (RAG) → validate & reason"],
              ].map(([icon, label]) => (
                <div key={label} style={{ display: "flex", gap: 8, alignItems: "flex-start", marginBottom: 7 }}>
                  <span>{icon}</span>
                  <span style={{ fontSize: 12, color: C.text, lineHeight: 1.5 }}>{label}</span>
                </div>
              ))}
            </div>

            <div style={{ borderTop: `1px solid ${C.border}`, paddingTop: 16 }}>
              <div style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.05em", color: C.muted, marginBottom: 10 }}>GENAI ENRICHMENT</div>
              <label style={{ display: "flex", alignItems: "center", gap: 10, cursor: "pointer" }}>
                <div
                  onClick={() => setUseGenAI(v => !v)}
                  style={{
                    width: 42, height: 22, borderRadius: 99, position: "relative", cursor: "pointer",
                    background: useGenAI ? C.accent : C.border, transition: "background 0.2s",
                  }}
                >
                  <div style={{
                    position: "absolute", top: 3, left: useGenAI ? 22 : 3,
                    width: 16, height: 16, borderRadius: "50%", background: "#fff",
                    transition: "left 0.2s", boxShadow: "0 1px 3px rgba(0,0,0,.2)",
                  }} />
                </div>
                <span style={{ fontSize: 13, color: C.text, fontFamily: "sans-serif" }}>
                  {useGenAI ? "Enabled" : "Disabled"}
                </span>
              </label>
              <p style={{ fontSize: 11, color: C.muted, marginTop: 6, lineHeight: 1.5, fontFamily: "sans-serif" }}>
                {useGenAI
                  ? "Groq will enrich each ticket with reasoning and instant fix suggestions."
                  : "ML predictions only — no reasons or instant fix."}
              </p>
              <div style={{ fontSize: 11, color: C.muted, marginTop: 8, fontFamily: "sans-serif" }}>
                Backend: <code style={{ fontSize: 10 }}>{BACKEND_URL}</code>
              </div>
            </div>

            <div style={{ marginTop: "auto" }}>
              <button
                onClick={downloadSample}
                style={{
                  width: "100%", background: C.bg, border: `1px solid ${C.border}`,
                  borderRadius: 8, padding: "9px 0", cursor: "pointer",
                  fontSize: 13, color: C.text, fontFamily: "sans-serif",
                }}
              >
                📥 Download sample input (10 tickets)
              </button>
            </div>
          </aside>
        )}

        <main style={{ flex: 1, padding: "28px 32px", overflowX: "hidden" }}>

          {/* Error banner */}
          {apiError && (
            <div style={{
              background: C.dangerLt, border: `1px solid #f5c6cb`,
              borderRadius: 8, padding: "12px 16px", marginBottom: 16,
              fontSize: 13, color: C.danger, fontFamily: "sans-serif",
            }}>
              ⚠️ {apiError}
            </div>
          )}

          {/* Upload zone */}
          <div
            onDragOver={e => e.preventDefault()}
            onDrop={e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f) setFile(f); }}
            style={{
              border: `2px dashed ${file ? C.accent : C.border}`,
              borderRadius: 12, padding: "28px 24px", textAlign: "center",
              background: file ? C.accentLt : C.surface, marginBottom: 20,
              transition: "all 0.2s", cursor: "pointer",
            }}
            onClick={() => fileRef.current.click()}
          >
            <input ref={fileRef} type="file" accept=".xlsx,.xls,.csv" style={{ display: "none" }}
              onChange={e => { if (e.target.files[0]) setFile(e.target.files[0]); }} />
            <div style={{ fontSize: 28, marginBottom: 8 }}>📁</div>
            {file ? (
              <>
                <div style={{ fontSize: 15, fontWeight: 600, color: C.accent }}>{file.name}</div>
                <div style={{ fontSize: 12, color: C.muted, marginTop: 4 }}>Click to change file</div>
              </>
            ) : (
              <>
                <div style={{ fontSize: 15, fontWeight: 500, color: C.text }}>
                  Drop your tickets file here, or click to browse
                </div>
                <div style={{ fontSize: 12, color: C.muted, marginTop: 4 }}>
                  Accepts .xlsx, .xls, .csv — must include a <code>description</code> column
                </div>
              </>
            )}
          </div>

          {file && !running && !results && (
            <div style={{
              background: useGenAI ? C.accentLt : C.warnLt,
              border: `1px solid ${useGenAI ? "#93BEE8" : "#FFD699"}`,
              borderRadius: 8, padding: "10px 14px", marginBottom: 16, fontSize: 13,
              color: useGenAI ? C.accent : C.warn, fontFamily: "sans-serif",
            }}>
              {useGenAI
                ? "🧠 GenAI enabled — Groq will enrich each ticket with reasoning and instant fix suggestions."
                : "⚡ GenAI disabled — ML predictions only, no reasons or instant fix."}
            </div>
          )}

          {!running && (
            <button
              onClick={runPredictions}
              disabled={!file}
              style={{
                width: "100%", padding: "13px 0", borderRadius: 10, cursor: file ? "pointer" : "not-allowed",
                background: file ? C.accent : C.border, color: file ? "#fff" : C.muted,
                fontSize: 15, fontWeight: 700, border: "none", marginBottom: 20,
                letterSpacing: "0.02em", fontFamily: "sans-serif",
                transition: "background 0.2s, transform 0.1s",
              }}
            >
              🚀 Run Predictions
            </button>
          )}

          {running && (
            <div style={{
              background: C.surface, border: `1px solid ${C.border}`, borderRadius: 12,
              padding: "20px 24px", marginBottom: 20,
            }}>
              <div style={{ fontSize: 14, fontWeight: 600, color: C.text, marginBottom: 4 }}>Processing tickets…</div>
              <ProgressBar pct={progress} label={progLabel} />
            </div>
          )}

          {results && (
            <>
              <div style={{ display: "flex", gap: 2, marginBottom: 20, borderBottom: `1px solid ${C.border}` }}>
                {TABS.map(t => (
                  <button key={t.id} onClick={() => setActiveTab(t.id)} style={{
                    background: "none", border: "none", cursor: "pointer",
                    padding: "10px 18px", fontSize: 13, fontFamily: "sans-serif",
                    color: activeTab === t.id ? C.accent : C.muted,
                    fontWeight: activeTab === t.id ? 700 : 400,
                    borderBottom: activeTab === t.id ? `2px solid ${C.accent}` : "2px solid transparent",
                    marginBottom: -1, transition: "all 0.15s",
                  }}>{t.label}</button>
                ))}
                <div style={{ flex: 1 }} />
                <button onClick={downloadCSV} style={{
                  background: C.accentLt, border: `1px solid #93BEE8`, borderRadius: 8,
                  color: C.accent, fontSize: 12, fontWeight: 600, cursor: "pointer",
                  padding: "6px 14px", marginBottom: 6, fontFamily: "sans-serif",
                }}>
                  📥 Download results
                </button>
              </div>

              {activeTab === "summary" && (
                <>
                  <div style={{ display: "flex", gap: 10, marginBottom: 24, flexWrap: "wrap" }}>
                    <MetricCard value={stats.highImpact}   label="High Impact"        color={C.danger}  icon="🔴" />
                    <MetricCard value={stats.highUrgency}  label="High Urgency"        color="#e67e22"   icon="🟡" />
                    <MetricCard value={stats.lengthy}      label="Lengthy Resolution"  color={C.purple}  icon="🟣" />
                    <MetricCard value={stats.overrides}    label="GenAI Overrides"     color={C.accent}  icon="🧠" />
                    <MetricCard value={stats.uniqueGroups} label="Assignment Groups"   color={C.teal}    icon="👥" />
                    <MetricCard value={stats.total}        label="Total Tickets"       color={C.text}    icon="🎫" />
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 16 }}>
                    {[
                      ["Final Impact",  impactDist,  IMPACT_COLOR],
                      ["Final Urgency", urgencyDist, URGENCY_COLOR],
                    ].map(([title, dist, colors]) => (
                      <div key={title} style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 12, padding: "16px 18px" }}>
                        <div style={{ fontSize: 12, fontWeight: 700, letterSpacing: "0.04em", color: C.muted, marginBottom: 14 }}>{title.toUpperCase()}</div>
                        <MiniBarChart data={dist} colors={colors} />
                      </div>
                    ))}
                  </div>

                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
                    <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 12, padding: "16px 18px" }}>
                      <div style={{ fontSize: 12, fontWeight: 700, letterSpacing: "0.04em", color: C.muted, marginBottom: 14 }}>RESOLUTION TIME</div>
                      <MiniBarChart data={timeDist} colors={TIME_COLOR} />
                    </div>
                    <div style={{ background: C.surface, border: `1px solid ${C.border}`, borderRadius: 12, padding: "16px 18px" }}>
                      <div style={{ fontSize: 12, fontWeight: 700, letterSpacing: "0.04em", color: C.muted, marginBottom: 14 }}>ASSIGNMENT GROUP</div>
                      <MiniBarChart
                        data={groupDist}
                        colors={Object.fromEntries(Object.keys(groupDist).map((g, i) => [g, GROUP_COLORS[i % GROUP_COLORS.length]]))}
                      />
                    </div>
                  </div>
                </>
              )}

              {activeTab === "details" && (
                <div>
                  <div style={{ fontSize: 13, color: C.muted, marginBottom: 14, fontFamily: "sans-serif" }}>
                    Expand any ticket to see the full GenAI reasoning and instant fix.
                  </div>
                  {results.map((row, i) => <TicketCard key={i} row={row} index={i} />)}
                </div>
              )}

              {activeTab === "table" && <ResultsTable data={results} />}
            </>
          )}

          {!file && !results && (
            <div style={{ textAlign: "center", color: C.muted, padding: "40px 0", fontSize: 14, fontFamily: "sans-serif" }}>
              Upload a file to get started, or download the sample from the panel on the left.
            </div>
          )}
        </main>
      </div>
    </div>
  );
}
