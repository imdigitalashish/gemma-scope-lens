import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Box,
  Cpu,
  Eye,
  GitBranch,
  Grid,
  Layers,
  PanelRightClose,
  PanelRightOpen,
  Play,
  RefreshCw,
  Search,
  Sliders,
  X,
  Zap,
} from "lucide-react";
import Terrain3D from "./components/Terrain3D.jsx";
import CircuitGraph from "./components/CircuitGraph.jsx";

const LENS_META = {
  resid_post: { label: "Residual SAE", color: "sae" },
  transcoder: { label: "Transcoder", color: "sae" },
  logit: { label: "Logit Lens", color: "logit" },
};

function isSpecialToken(raw) {
  return (
    raw === "<bos>" ||
    raw === "<eos>" ||
    raw === "<start_of_turn>" ||
    raw === "<end_of_turn>" ||
    raw === "<pad>"
  );
}

export default function App() {
  const [health, setHealth] = useState(null);
  const [demos, setDemos] = useState([]);
  const [activeDemoId, setActiveDemoId] = useState("physics");

  const [prompt, setPrompt] = useState(
    "Explain why a ball thrown upward slows down and falls back to Earth in two short sentences."
  );
  const [prefill, setPrefill] = useState("");
  const [maxNewTokens, setMaxNewTokens] = useState(48);

  const [enabledLenses, setEnabledLenses] = useState(["resid_post", "logit"]);
  const [layerStart, setLayerStart] = useState(6);
  const [layerEnd, setLayerEnd] = useState(17);

  // Stage-first controls
  const [stageView, setStageView] = useState("terrain"); // terrain | circuit | matrix
  const [railOpen, setRailOpen] = useState(true);

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [analysis, setAnalysis] = useState(null);

  // Circuit Graph state
  const [circuitData, setCircuitData] = useState(null);
  const [circuitLoading, setCircuitLoading] = useState(false);

  const [selectedPositions, setSelectedPositions] = useState(new Set());
  const dragStartRef = useRef(null);
  const [activeTokenIdx, setActiveTokenIdx] = useState(null);
  const [pinnedReadout, setPinnedReadout] = useState(null);

  const [inspectTarget, setInspectTarget] = useState(null);
  const [inspectData, setInspectData] = useState(null);
  const [inspectLoading, setInspectLoading] = useState(false);

  const [interveneModal, setInterveneModal] = useState(null);
  const [interveneStrength, setInterveneStrength] = useState(0.5);
  const [swapQuery, setSwapQuery] = useState("");
  const [swapCandidates, setSwapCandidates] = useState([]);
  const [swapFeatureIdx, setSwapFeatureIdx] = useState(null);
  const [interveneLoading, setInterveneLoading] = useState(false);
  const [interveneResult, setInterveneResult] = useState(null);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => {});
    fetch("/api/demos")
      .then((r) => r.json())
      .then((d) => setDemos(d.demos || []))
      .catch(() => {});
  }, []);

  const activeDemo = useMemo(
    () => demos.find((d) => d.id === activeDemoId) || null,
    [demos, activeDemoId]
  );

  const primarySaeLens = useMemo(() => {
    if (!analysis) return "resid_post";
    if (analysis.lenses.transcoder) return "transcoder";
    if (analysis.lenses.resid_post) return "resid_post";
    return "resid_post";
  }, [analysis]);

  async function fetchCircuit(targetIdx, overrideLens = null) {
    if (!prompt.trim()) return;
    setCircuitLoading(true);
    try {
      const res = await fetch("/api/circuit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "user", content: prompt }],
          lens: overrideLens || primarySaeLens,
          layer_start: layerStart,
          layer_end: layerEnd,
          token_idx: targetIdx ?? -1,
          max_new_tokens: maxNewTokens,
          nodes_per_layer: 4,
          prefill,
        }),
      });
      if (!res.ok) throw new Error("Circuit attribution failed");
      const data = await res.json();
      setCircuitData(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setCircuitLoading(false);
    }
  }

  async function runChat(override = null) {
    const p = override?.prompt ?? prompt;
    const pf = override?.prefill ?? prefill;
    const lensesToUse = override?.lenses ?? enabledLenses;
    const ls = override?.layer_start ?? layerStart;
    const le = override?.layer_end ?? layerEnd;
    if (!p.trim()) return;

    setLoading(true);
    setError("");
    setPinnedReadout(null);
    setInterveneResult(null);
    setCircuitData(null);
    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "user", content: p }],
          lenses: lensesToUse,
          layer_start: ls,
          layer_end: le,
          max_new_tokens: maxNewTokens,
          top_k: 8,
          prefill: pf,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Request failed (${res.status})`);
      }
      const data = await res.json();
      setAnalysis(data);
      const genIndices = new Set(
        data.tokens
          .filter((t) => t.role === "generated" && !isSpecialToken(t.raw))
          .map((t) => t.index)
      );
      if (genIndices.size === 0) {
        data.tokens.forEach((t) => {
          if (!isSpecialToken(t.raw)) genIndices.add(t.index);
        });
      }
      setSelectedPositions(genIndices);
      const lastGen = [...genIndices].pop() ?? null;
      setActiveTokenIdx(lastGen);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  // Automatically fetch circuit when entering Circuit Graph view or changing active token in that view
  useEffect(() => {
    if (stageView === "circuit" && analysis && activeTokenIdx !== null) {
      fetchCircuit(activeTokenIdx);
    }
  }, [stageView, activeTokenIdx, analysis]);

  function selectDemo(demo) {
    setActiveDemoId(demo.id);
    setPrompt(demo.prompt);
    setPrefill(demo.prefill || "");
    setEnabledLenses(demo.lenses);
    setLayerStart(demo.layer_start);
    setLayerEnd(demo.layer_end);
    runChat(demo);
  }

  function toggleLens(lens) {
    setEnabledLenses((prev) => {
      if (prev.includes(lens)) {
        return prev.length > 1 ? prev.filter((l) => l !== lens) : prev;
      }
      return [...prev, lens];
    });
  }

  function handleTokenMouseDown(idx) {
    dragStartRef.current = idx;
    setSelectedPositions(new Set([idx]));
    setActiveTokenIdx(idx);
  }

  function handleTokenMouseEnter(idx) {
    if (dragStartRef.current === null) return;
    const a = Math.min(dragStartRef.current, idx);
    const b = Math.max(dragStartRef.current, idx);
    const next = new Set();
    for (let i = a; i <= b; i++) next.add(i);
    setSelectedPositions(next);
  }

  useEffect(() => {
    const up = () => {
      dragStartRef.current = null;
    };
    window.addEventListener("mouseup", up);
    return () => window.removeEventListener("mouseup", up);
  }, []);

  const aggregatedByLens = useMemo(() => {
    if (!analysis) return {};
    const numLayers = analysis.num_layers || 18;
    const out = {};

    for (const lens of Object.keys(analysis.lenses)) {
      const lensData = analysis.lenses[lens];
      const map = new Map();

      for (let l = layerStart; l <= layerEnd; l++) {
        const layerArr = lensData.per_layer[String(l)];
        if (!layerArr) continue;

        for (const pos of selectedPositions) {
          const items = layerArr[pos];
          if (!items) continue;
          for (const item of items) {
            const key =
              lensData.kind === "logit" ? `tok:${item.id}` : `L${l}:${item.id}`;
            let entry = map.get(key);
            if (!entry) {
              entry = {
                key,
                lens,
                kind: lensData.kind,
                id: item.id,
                layer: l,
                label: item.label,
                top_tokens: item.top_tokens || [],
                count: 0,
                maxScore: 0,
                layerCounts: new Array(numLayers).fill(0),
              };
              map.set(key, entry);
            }
            entry.count += 1;
            if (item.score > entry.maxScore) entry.maxScore = item.score;
            entry.layerCounts[l] += 1;
          }
        }
      }

      const sorted = [...map.values()].sort(
        (a, b) => b.count - a.count || b.maxScore - a.maxScore
      );
      out[lens] = sorted.slice(0, 40);
    }
    return out;
  }, [analysis, selectedPositions, layerStart, layerEnd]);

  const tokenHighlightMap = useMemo(() => {
    if (!analysis || !pinnedReadout) return {};
    const lensData = analysis.lenses[pinnedReadout.lens];
    if (!lensData) return {};
    const scores = {};
    let maxVal = 0;

    const layersToCheck =
      pinnedReadout.kind === "logit"
        ? Array.from(
            { length: layerEnd - layerStart + 1 },
            (_, i) => layerStart + i
          )
        : [pinnedReadout.layer];

    for (const l of layersToCheck) {
      const layerArr = lensData.per_layer[String(l)];
      if (!layerArr) continue;
      layerArr.forEach((items, pos) => {
        for (const it of items) {
          if (it.id === pinnedReadout.id) {
            scores[pos] = Math.max(scores[pos] || 0, it.score);
            if (it.score > maxVal) maxVal = it.score;
          }
        }
      });
    }

    if (maxVal <= 0) return {};
    const norm = {};
    for (const [pos, v] of Object.entries(scores)) {
      norm[pos] = Math.min(1, v / maxVal);
    }
    return norm;
  }, [analysis, pinnedReadout, layerStart, layerEnd]);

  const matrixModel = useMemo(() => {
    if (!analysis) return null;
    const activeLensKey =
      pinnedReadout?.lens ||
      (analysis.lenses.resid_post
        ? "resid_post"
        : analysis.lenses.transcoder
          ? "transcoder"
          : Object.keys(analysis.lenses)[0]);
    const lensData = analysis.lenses[activeLensKey];
    if (!lensData) return null;

    const contentTokens = analysis.tokens.filter((t) => !isSpecialToken(t.raw));
    const layers = Array.from(
      { length: layerEnd - layerStart + 1 },
      (_, i) => layerEnd - i
    );

    let maxVal = 0;
    const rawGrid = layers.map((l) => {
      const layerArr = lensData.per_layer[String(l)] || [];
      return contentTokens.map((t) => {
        const items = layerArr[t.index] || [];
        let val = 0;
        let topItem = items[0] || null;
        if (pinnedReadout) {
          const match = items.find((it) => it.id === pinnedReadout.id);
          val = match ? match.score : 0;
          topItem = match || null;
        } else if (topItem) {
          val = topItem.score;
        }
        if (val > maxVal) maxVal = val;
        return { layer: l, token: t, val, topItem };
      });
    });

    return {
      lensKey: activeLensKey,
      isLogit: lensData.kind === "logit",
      tokens: contentTokens,
      layers,
      rows: rawGrid,
      maxVal: maxVal || 1,
    };
  }, [analysis, pinnedReadout, layerStart, layerEnd]);

  async function openInspect(lens, layer, featureIdx) {
    setInspectTarget({ lens, layer, featureIdx });
    setInspectData(null);
    setInspectLoading(true);
    try {
      const res = await fetch(
        `/api/feature?lens=${lens}&layer=${layer}&feature_idx=${featureIdx}&max_examples=8`
      );
      if (!res.ok) throw new Error("Failed to load feature examples");
      const data = await res.json();
      setInspectData(data);
    } catch (e) {
      setInspectData({ error: e.message });
    } finally {
      setInspectLoading(false);
    }
  }

  function openIntervene(mode, lens, layer, featureIdx, topTokens) {
    setInterveneModal({ mode, lens, layer, featureIdx, topTokens });
    setInterveneStrength(mode === "steer" ? 0.5 : 0.6);
    setSwapQuery("");
    setSwapCandidates([]);
    setSwapFeatureIdx(null);
  }

  async function searchSwapFeatures() {
    if (!interveneModal || !swapQuery.trim()) return;
    const res = await fetch(
      `/api/search_features?lens=${interveneModal.lens}&layer=${interveneModal.layer}&q=${encodeURIComponent(
        swapQuery
      )}&top_k=10`
    );
    if (res.ok) {
      const data = await res.json();
      setSwapCandidates(data.results || []);
      if (data.results?.length) setSwapFeatureIdx(data.results[0].id);
    }
  }

  async function submitIntervention() {
    if (!interveneModal) return;
    setInterveneLoading(true);
    setError("");
    try {
      const res = await fetch("/api/intervene", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          messages: [{ role: "user", content: prompt }],
          mode: interveneModal.mode,
          lens: interveneModal.lens,
          layer: interveneModal.layer,
          feature_idx: interveneModal.featureIdx,
          strength: Number(interveneStrength),
          swap_feature_idx:
            interveneModal.mode === "swap" ? swapFeatureIdx : null,
          max_new_tokens: Math.max(32, maxNewTokens),
          prefill,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Intervention failed");
      }
      const data = await res.json();
      setInterveneResult(data);
      setInterveneModal(null);
    } catch (e) {
      setError(e.message);
    } finally {
      setInterveneLoading(false);
    }
  }

  function selectTokenGroup(group) {
    if (!analysis) return;
    const next = new Set();
    for (const t of analysis.tokens) {
      if (isSpecialToken(t.raw)) continue;
      if (group === "all" || t.role === group) next.add(t.index);
    }
    setSelectedPositions(next);
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-mark">
            <Cpu size={14} />
          </div>
          <span className="brand-title">Gemma Scope 2 Lens</span>
          <span className="telemetry-pill">
            <span
              className={`status-dot ${health?.status === "ok" ? "live" : ""}`}
            />
            {health
              ? `${health.model_id.replace("google/", "")} · ${health.width} · ${health.device.toUpperCase()}`
              : "INITIALIZING"}
          </span>
        </div>

        <div className="demo-tabs">
          {demos.map((d) => (
            <button
              key={d.id}
              className={`demo-tab ${activeDemoId === d.id ? "active" : ""}`}
              onClick={() => selectDemo(d)}
            >
              {d.title}
            </button>
          ))}
          <button
            className={`demo-tab ${activeDemoId === "free" ? "active" : ""}`}
            onClick={() => setActiveDemoId("free")}
          >
            Free Chat
          </button>
          <button
            className="btn-cmd"
            onClick={() => setRailOpen((v) => !v)}
            title={railOpen ? "Hide Inspector Rail" : "Show Inspector Rail"}
          >
            {railOpen ? (
              <PanelRightClose size={13} />
            ) : (
              <PanelRightOpen size={13} />
            )}
            Rail
          </button>
        </div>
      </header>

      <div className={`workspace ${railOpen ? "" : "rail-closed"}`}>
        {/* MAIN CENTER STAGE */}
        <section className="pane-left">
          {activeDemo && (
            <div className="demo-strip">
              <span>
                <strong>{activeDemo.title}</strong> — {activeDemo.description}
              </span>
              <button
                className="btn-cmd amber"
                onClick={() => runChat(activeDemo)}
                disabled={loading}
              >
                Run Demo
              </button>
            </div>
          )}

          {pinnedReadout && (
            <div className="pinned-strip">
              <span>
                Locked beam:{" "}
                <strong style={{ fontFamily: "var(--mono)" }}>
                  {pinnedReadout.label}
                </strong>{" "}
                ({LENS_META[pinnedReadout.lens]?.label})
                {pinnedReadout.top_tokens?.length > 0 &&
                  ` → ${pinnedReadout.top_tokens.join(", ")}`}
              </span>
              <button
                className="btn-cmd"
                onClick={() => setPinnedReadout(null)}
              >
                Release
              </button>
            </div>
          )}

          {error && <div className="error-bar">{error}</div>}

          {/* STAGE VIEW SWITCHER */}
          <div className="stage-toolbar">
            <div className="view-tabs">
              <button
                className={`view-tab ${stageView === "terrain" ? "active" : ""}`}
                onClick={() => setStageView("terrain")}
              >
                <Box size={13} />
                3D Terrain
              </button>
              <button
                className={`view-tab ${stageView === "circuit" ? "active" : ""}`}
                onClick={() => setStageView("circuit")}
              >
                <GitBranch size={13} />
                Circuit Graph
              </button>
              <button
                className={`view-tab ${stageView === "matrix" ? "active" : ""}`}
                onClick={() => setStageView("matrix")}
              >
                <Grid size={13} />
                2D Matrix
              </button>
            </div>

            {analysis && (
              <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span className="bay-meta">{selectedPositions.size} sel</span>
                <button
                  className="btn-cmd"
                  onClick={() => selectTokenGroup("generated")}
                >
                  Assistant
                </button>
                <button
                  className="btn-cmd"
                  onClick={() => selectTokenGroup("prompt")}
                >
                  Prompt
                </button>
                <button
                  className="btn-cmd"
                  onClick={() => selectTokenGroup("all")}
                >
                  All
                </button>
              </div>
            )}
          </div>

          {/* COMPACT INTERACTIVE TOKEN STRIP */}
          {analysis && (
            <div className="token-strip-bay">
              <div className="token-flow">
                {analysis.tokens.map((t) => {
                  const special = isSpecialToken(t.raw);
                  const isSel = selectedPositions.has(t.index);
                  const isCur = activeTokenIdx === t.index;
                  const hi = tokenHighlightMap[t.index] || 0;
                  const bg =
                    hi > 0
                      ? pinnedReadout?.kind === "logit"
                        ? `rgba(56, 189, 248, ${0.18 + hi * 0.58})`
                        : `rgba(16, 185, 129, ${0.2 + hi * 0.62})`
                      : undefined;
                  return (
                    <span
                      key={t.index}
                      className={`tok ${special ? "special" : ""} ${
                        isSel ? "selected" : ""
                      } ${isCur ? "active-cursor" : ""}`}
                      style={bg ? { backgroundColor: bg } : undefined}
                      onMouseDown={() => handleTokenMouseDown(t.index)}
                      onMouseEnter={() => handleTokenMouseEnter(t.index)}
                      title={`pos ${t.index} (${t.role}) | id ${t.id}`}
                    >
                      {t.text === "\n" ? "⏎" : t.text}
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          {/* INTERVENTION DIFF STRIP */}
          {interveneResult && (
            <div className="section-bay diff-bay">
              <div className="bay-header">
                <span className="bay-title" style={{ color: "var(--amber)" }}>
                  <Zap size={13} />
                  {interveneResult.mode.toUpperCase()} ·{" "}
                  {LENS_META[interveneResult.lens]?.label} L
                  {interveneResult.layer} #{interveneResult.feature_idx}
                  {interveneResult.mode === "swap" &&
                    ` → #${interveneResult.swap_feature_idx}`}
                  {interveneResult.mode !== "ablate" &&
                    ` (${interveneResult.strength}×)`}
                </span>
                <button
                  className="btn-cmd"
                  onClick={() => setInterveneResult(null)}
                >
                  Close
                </button>
              </div>
              <div className="diff-grid">
                <div className="diff-pane">
                  <div className="diff-pane-label">Baseline</div>
                  {interveneResult.default_text || "(empty)"}
                </div>
                <div className="diff-pane modified">
                  <div
                    className="diff-pane-label"
                    style={{ color: "var(--amber)" }}
                  >
                    Intervened
                  </div>
                  {interveneResult.modified_text || "(empty)"}
                </div>
              </div>
            </div>
          )}

          {/* MAIN STAGE VIEWPORT */}
          <div className="stage-viewport">
            {!analysis && !loading && (
              <div className="empty-state">
                Run a demo or probe a prompt below to launch the 3D Activation
                Terrain &amp; Causal Circuit Graph.
              </div>
            )}

            {loading && (
              <div className="empty-state">
                Capturing Gemma 3 270M IT activations &amp; encoding JumpReLU
                latents on MPS...
              </div>
            )}

            {analysis && !loading && stageView === "terrain" && (
              <Terrain3D
                matrixModel={matrixModel}
                activeTokenIdx={activeTokenIdx}
                pinnedReadout={pinnedReadout}
                onSelectToken={(idx) => {
                  setActiveTokenIdx(idx);
                  setSelectedPositions(new Set([idx]));
                }}
                onPinItem={setPinnedReadout}
                onInspect={openInspect}
                onIntervene={openIntervene}
              />
            )}

            {analysis && !loading && stageView === "circuit" && (
              <CircuitGraph
                circuit={circuitData}
                loading={circuitLoading}
                onPinItem={setPinnedReadout}
                onInspect={openInspect}
                onIntervene={openIntervene}
              />
            )}

            {analysis && !loading && stageView === "matrix" && matrixModel && (
              <div
                className="section-bay matrix-bay"
                style={{ flex: 1, overflow: "auto", borderBottom: "none" }}
              >
                <div className="bay-header">
                  <span className="bay-title">
                    <Grid size={13} />
                    Layer × Token Matrix ({LENS_META[matrixModel.lensKey]?.label}
                    {pinnedReadout ? ` · ${pinnedReadout.label}` : " · Peak"})
                  </span>
                  <span className="bay-meta">Click cell to focus token</span>
                </div>
                <div className="matrix-scroll">
                  <div className="matrix-grid">
                    {matrixModel.rows.map((row, rIdx) => (
                      <div
                        key={matrixModel.layers[rIdx]}
                        className="matrix-row"
                      >
                        <span className="matrix-layer-label">
                          L{matrixModel.layers[rIdx]}
                        </span>
                        {row.map((cell) => {
                          const intensity = Math.min(
                            1,
                            cell.val / matrixModel.maxVal
                          );
                          const bg =
                            intensity > 0.01
                              ? matrixModel.isLogit
                                ? `rgba(56, 189, 248, ${
                                    0.12 + intensity * 0.85
                                  })`
                                : `rgba(16, 185, 129, ${
                                    0.12 + intensity * 0.85
                                  })`
                              : undefined;
                          return (
                            <div
                              key={`${cell.layer}-${cell.token.index}`}
                              className={`matrix-cell ${
                                activeTokenIdx === cell.token.index
                                  ? "col-active"
                                  : ""
                              }`}
                              style={{
                                height: 18,
                                ...(bg ? { backgroundColor: bg } : {}),
                              }}
                              onClick={() => {
                                setActiveTokenIdx(cell.token.index);
                                setSelectedPositions(
                                  new Set([cell.token.index])
                                );
                              }}
                              title={`L${cell.layer} | "${cell.token.text}" | ${
                                cell.topItem
                                  ? `${cell.topItem.label} (${cell.val.toFixed(
                                      2
                                    )}) ${(
                                      cell.topItem.top_tokens || []
                                    ).join(", ")}`
                                  : "inactive"
                              }`}
                            />
                          );
                        })}
                      </div>
                    ))}
                    <div className="matrix-axis">
                      {matrixModel.tokens.map((t) => (
                        <span
                          key={t.index}
                          className="matrix-tok-tick"
                          title={t.text}
                        >
                          {t.text.trim().slice(0, 4) || "␣"}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* BOTTOM PROMPT COMPOSER */}
          <div className="composer">
            <div className="composer-row">
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Enter prompt to probe Gemma 3 270M IT..."
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    runChat();
                  }
                }}
              />
              <button
                className="btn-primary"
                onClick={() => runChat()}
                disabled={loading}
              >
                {loading ? <RefreshCw size={14} /> : <Play size={14} />}
                {loading ? "Probing" : "Probe"}
              </button>
            </div>
            <div className="composer-options">
              <label>
                Prefill:{" "}
                <input
                  className="input-dark"
                  style={{ width: 150 }}
                  value={prefill}
                  onChange={(e) => setPrefill(e.target.value)}
                  placeholder="Optional prefix..."
                />
              </label>
              <label>
                Tokens:{" "}
                <input
                  type="number"
                  className="input-dark"
                  style={{ width: 58 }}
                  min={0}
                  max={160}
                  value={maxNewTokens}
                  onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                />
              </label>
            </div>
          </div>
        </section>

        {/* COLLAPSIBLE RIGHT INSPECTOR RAIL */}
        {railOpen && (
          <section className="pane-right">
            <div className="right-controls">
              <div className="control-row">
                <div className="lens-toggles">
                  {Object.entries(LENS_META).map(([key, meta]) => (
                    <button
                      key={key}
                      className={`lens-btn ${
                        enabledLenses.includes(key) ? "active" : ""
                      } ${meta.color}`}
                      onClick={() => toggleLens(key)}
                    >
                      {meta.label}
                    </button>
                  ))}
                </div>
                <button
                  className="btn-cmd"
                  onClick={() => runChat()}
                  disabled={loading || !prompt.trim()}
                >
                  Apply
                </button>
              </div>

              <div className="control-row">
                <div className="layer-range">
                  <Layers size={13} />
                  <span>
                    L{layerStart}–L{layerEnd}
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={17}
                    value={layerStart}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLayerStart(v);
                      if (v > layerEnd) setLayerEnd(v);
                    }}
                  />
                  <input
                    type="range"
                    min={0}
                    max={17}
                    value={layerEnd}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setLayerEnd(v);
                      if (v < layerStart) setLayerStart(v);
                    }}
                  />
                </div>
              </div>
            </div>

            <div className="readout-columns">
              {analysis ? (
                Object.keys(analysis.lenses).map((lens) => {
                  const items = aggregatedByLens[lens] || [];
                  const metricsObj = analysis.lenses[lens]?.metrics || {};
                  const metricVals = Object.values(metricsObj);
                  const avgL0 = metricVals.length
                    ? (
                        metricVals.reduce((s, m) => s + m.l0, 0) /
                        metricVals.length
                      ).toFixed(1)
                    : null;
                  const avgFvu = metricVals.length
                    ? (
                        metricVals.reduce((s, m) => s + m.fvu, 0) /
                        metricVals.length
                      ).toFixed(3)
                    : null;

                  return (
                    <div key={lens} className="readout-col">
                      <div className="readout-col-header">
                        <span
                          style={{
                            color:
                              lens === "logit" ? "var(--logit)" : "var(--sae)",
                          }}
                        >
                          {LENS_META[lens]?.label || lens}
                        </span>
                        {avgL0 && (
                          <span className="bay-meta">
                            L0 {avgL0} · FVU {avgFvu}
                          </span>
                        )}
                      </div>

                      <div className="readout-list">
                        {items.length === 0 && (
                          <div className="empty-state">
                            Select tokens to inspect latents.
                          </div>
                        )}
                        {items.map((item) => {
                          const isPinned =
                            pinnedReadout?.lens === lens &&
                            pinnedReadout?.id === item.id &&
                            (item.kind === "logit" ||
                              pinnedReadout?.layer === item.layer);
                          const maxLayerCnt = Math.max(1, ...item.layerCounts);

                          return (
                            <div
                              key={item.key}
                              className={`readout-row ${
                                isPinned ? "pinned" : ""
                              } ${item.kind === "logit" ? "logit" : ""}`}
                              onClick={() =>
                                setPinnedReadout(
                                  isPinned
                                    ? null
                                    : {
                                        lens,
                                        kind: item.kind,
                                        id: item.id,
                                        layer: item.layer,
                                        label: item.label,
                                        top_tokens: item.top_tokens,
                                      }
                                )
                              }
                            >
                              <div className="readout-top">
                                <span className="readout-id">{item.label}</span>
                                <div className="readout-stats">
                                  <span>×{item.count}</span>
                                  <span>
                                    {item.kind === "logit"
                                      ? `${(item.maxScore * 100).toFixed(1)}%`
                                      : item.maxScore.toFixed(1)}
                                  </span>
                                </div>
                              </div>

                              {item.kind === "sae" &&
                                item.top_tokens.length > 0 && (
                                  <div className="promoted-tokens">
                                    {item.top_tokens.map((tok, i) => (
                                      <span key={i} className="tok-tag">
                                        {tok.trim() || "␣"}
                                      </span>
                                    ))}
                                  </div>
                                )}

                              <div
                                className="layer-strip"
                                title="Active layers L0–L17"
                              >
                                {item.layerCounts.map((cnt, lIdx) => (
                                  <div
                                    key={lIdx}
                                    className={`layer-bar ${
                                      cnt > 0 ? "on" : ""
                                    } ${item.kind === "logit" ? "logit" : ""}`}
                                    style={{
                                      height:
                                        cnt > 0
                                          ? `${Math.max(
                                              25,
                                              (cnt / maxLayerCnt) * 100
                                            )}%`
                                          : "2px",
                                    }}
                                  />
                                ))}
                              </div>

                              {item.kind === "sae" && (
                                <div
                                  className="readout-actions"
                                  onClick={(e) => e.stopPropagation()}
                                >
                                  <button
                                    className="btn-cmd"
                                    onClick={() =>
                                      openInspect(lens, item.layer, item.id)
                                    }
                                  >
                                    <Eye size={11} />
                                    Inspect
                                  </button>
                                  <button
                                    className="btn-cmd amber"
                                    onClick={() =>
                                      openIntervene(
                                        "steer",
                                        lens,
                                        item.layer,
                                        item.id,
                                        item.top_tokens
                                      )
                                    }
                                  >
                                    Steer
                                  </button>
                                  <button
                                    className="btn-cmd"
                                    onClick={() =>
                                      openIntervene(
                                        "ablate",
                                        lens,
                                        item.layer,
                                        item.id,
                                        item.top_tokens
                                      )
                                    }
                                  >
                                    Ablate
                                  </button>
                                  <button
                                    className="btn-cmd"
                                    onClick={() =>
                                      openIntervene(
                                        "swap",
                                        lens,
                                        item.layer,
                                        item.id,
                                        item.top_tokens
                                      )
                                    }
                                  >
                                    Swap
                                  </button>
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                })
              ) : (
                <div className="empty-state" style={{ width: "100%" }}>
                  Probe a prompt to populate Gemma Scope 2 readouts.
                </div>
              )}
            </div>
          </section>
        )}
      </div>

      {/* FEATURE INSPECTOR MODAL */}
      {inspectTarget && (
        <div
          className="modal-backdrop"
          onClick={() => setInspectTarget(null)}
        >
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <span style={{ fontFamily: "var(--mono)" }}>
                {LENS_META[inspectTarget.lens]?.label} · L{inspectTarget.layer}{" "}
                #{inspectTarget.featureIdx}
              </span>
              <button
                className="btn-cmd"
                onClick={() => setInspectTarget(null)}
              >
                <X size={13} />
              </button>
            </div>
            <div className="modal-body">
              {inspectLoading && (
                <div className="empty-state">
                  Loading examples.safetensors for L{inspectTarget.layer}...
                </div>
              )}
              {inspectData?.error && (
                <div className="error-bar">{inspectData.error}</div>
              )}
              {inspectData && !inspectData.error && (
                <>
                  <div className="bay-meta" style={{ fontSize: 12 }}>
                    Firing frequency:{" "}
                    <strong style={{ color: "var(--sae)" }}>
                      {(inspectData.frequency * 100).toFixed(3)}%
                    </strong>{" "}
                    · Direct unembed:{" "}
                    <span style={{ color: "var(--text)" }}>
                      {(inspectData.direct_unembed_tokens || [])
                        .slice(0, 6)
                        .join(" · ")}
                    </span>
                  </div>

                  <div className="logit-lists">
                    <div className="logit-box">
                      <div className="bay-title" style={{ marginBottom: 6 }}>
                        Promoted Logits
                      </div>
                      {inspectData.top_tokens?.map((t, i) => (
                        <div key={i} className="logit-row">
                          <span>{JSON.stringify(t.token)}</span>
                          <span style={{ color: "var(--sae)" }}>
                            +{t.logit.toFixed(2)}
                          </span>
                        </div>
                      ))}
                    </div>
                    <div className="logit-box">
                      <div className="bay-title" style={{ marginBottom: 6 }}>
                        Suppressed Logits
                      </div>
                      {inspectData.bottom_tokens?.map((t, i) => (
                        <div key={i} className="logit-row">
                          <span>{JSON.stringify(t.token)}</span>
                          <span style={{ color: "var(--danger)" }}>
                            {t.logit.toFixed(2)}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="bay-title" style={{ marginBottom: 8 }}>
                      Max-Activating Examples
                    </div>
                    <div
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        gap: 8,
                      }}
                    >
                      {inspectData.examples?.map((ex) => (
                        <div key={ex.seq_id} className="example-card">
                          {ex.spans.map((sp, i) => {
                            const bg =
                              sp.act > 0
                                ? `rgba(16, 185, 129, ${Math.min(
                                    0.78,
                                    0.15 + sp.act * 0.63
                                  )})`
                                : "transparent";
                            const borderBottom =
                              Math.abs(sp.logit) > 0.05
                                ? `2px solid ${
                                    sp.logit > 0 ? "#38bdf8" : "#f87171"
                                  }`
                                : "none";
                            return (
                              <span
                                key={i}
                                style={{
                                  backgroundColor: bg,
                                  borderBottom,
                                  padding: "0 1px",
                                  borderRadius: 2,
                                }}
                                title={`act=${sp.raw_act}, logit=${sp.logit}`}
                              >
                                {sp.text}
                              </span>
                            );
                          })}
                        </div>
                      ))}
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}

      {/* INTERVENTION MODAL */}
      {interveneModal && (
        <div
          className="modal-backdrop"
          onClick={() => setInterveneModal(null)}
        >
          <div
            className="modal"
            style={{ width: 520 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="modal-header">
              <span style={{ fontFamily: "var(--mono)" }}>
                <Sliders
                  size={13}
                  style={{ verticalAlign: "middle", marginRight: 6 }}
                />
                {interveneModal.mode.toUpperCase()} · L{interveneModal.layer} #
                {interveneModal.featureIdx}
              </span>
              <button
                className="btn-cmd"
                onClick={() => setInterveneModal(null)}
              >
                <X size={13} />
              </button>
            </div>
            <div className="modal-body">
              <div style={{ fontSize: 12.5, color: "var(--text-muted)" }}>
                Source latent promotes:{" "}
                <strong
                  style={{ color: "var(--sae)", fontFamily: "var(--mono)" }}
                >
                  {(interveneModal.topTokens || []).join(", ") || "—"}
                </strong>
              </div>

              {interveneModal.mode !== "ablate" && (
                <div>
                  <label
                    style={{
                      fontSize: 12,
                      fontWeight: 600,
                      fontFamily: "var(--mono)",
                    }}
                  >
                    Strength: {interveneStrength}×
                  </label>
                  <input
                    type="range"
                    min={-1.5}
                    max={1.5}
                    step={0.05}
                    value={interveneStrength}
                    onChange={(e) =>
                      setInterveneStrength(Number(e.target.value))
                    }
                    style={{
                      width: "100%",
                      marginTop: 6,
                      accentColor: "var(--amber)",
                    }}
                  />
                </div>
              )}

              {interveneModal.mode === "swap" && (
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  <label style={{ fontSize: 12, fontWeight: 600 }}>
                    Find replacement latent at L{interveneModal.layer} by token:
                  </label>
                  <div style={{ display: "flex", gap: 6 }}>
                    <input
                      className="input-dark"
                      style={{ flex: 1 }}
                      placeholder='e.g. " ants" or " China" or " ocean"'
                      value={swapQuery}
                      onChange={(e) => setSwapQuery(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") searchSwapFeatures();
                      }}
                    />
                    <button className="btn-cmd" onClick={searchSwapFeatures}>
                      <Search size={12} />
                      Search
                    </button>
                  </div>

                  {swapCandidates.length > 0 && (
                    <div
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        gap: 4,
                        maxHeight: 160,
                        overflowY: "auto",
                      }}
                    >
                      {swapCandidates.map((c) => (
                        <button
                          key={c.id}
                          className={`btn-cmd ${
                            swapFeatureIdx === c.id ? "active" : ""
                          }`}
                          style={{
                            justifyContent: "space-between",
                            padding: "6px 8px",
                            fontFamily: "var(--mono)",
                          }}
                          onClick={() => setSwapFeatureIdx(c.id)}
                        >
                          <span>
                            #{c.id} → {c.top_tokens.join(", ")}
                          </span>
                          <span>{c.score}</span>
                        </button>
                      ))}
                    </div>
                  )}

                  <label style={{ fontSize: 12, color: "var(--text-muted)" }}>
                    Or latent ID:{" "}
                    <input
                      type="number"
                      className="input-dark"
                      style={{ width: 90 }}
                      value={swapFeatureIdx ?? ""}
                      onChange={(e) =>
                        setSwapFeatureIdx(
                          e.target.value ? Number(e.target.value) : null
                        )
                      }
                    />
                  </label>
                </div>
              )}

              <div
                style={{
                  display: "flex",
                  justifyContent: "flex-end",
                  gap: 8,
                  marginTop: 6,
                }}
              >
                <button
                  className="btn-cmd"
                  onClick={() => setInterveneModal(null)}
                >
                  Cancel
                </button>
                <button
                  className="btn-primary"
                  onClick={submitIntervention}
                  disabled={
                    interveneLoading ||
                    (interveneModal.mode === "swap" && swapFeatureIdx === null)
                  }
                >
                  {interveneLoading ? "Running..." : "Execute Intervention"}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
