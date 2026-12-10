import React, { useMemo, useState } from "react";
import { Eye, Zap } from "lucide-react";

export default function CircuitGraph({
  circuit,
  loading,
  onInspect,
  onIntervene,
  onPinItem,
}) {
  const [selectedNodeId, setSelectedNodeId] = useState(null);

  const layout = useMemo(() => {
    if (!circuit || !circuit.nodes?.length) return null;

    const layers = [
      ...new Set(circuit.nodes.map((n) => n.layer)),
    ].sort((a, b) => b - a); // top = outputs / highest layer, bottom = earliest layer

    const rowHeight = 76;
    const colWidth = 172;
    const padX = 76;
    const padY = 44;

    const maxNodesInRow = Math.max(
      ...layers.map(
        (l) => circuit.nodes.filter((n) => n.layer === l).length
      ),
      4
    );

    const width = Math.max(720, maxNodesInRow * colWidth + padX * 2);
    const height = layers.length * rowHeight + padY * 2;

    const posMap = new Map();
    const rowMeta = [];

    layers.forEach((l, rIdx) => {
      const rowNodes = circuit.nodes
        .filter((n) => n.layer === l)
        .sort((a, b) => a.rank - b.rank);
      const y = padY + rIdx * rowHeight;
      const isOutput = rowNodes[0]?.kind === "output";
      rowMeta.push({ layer: l, y, label: isOutput ? "LOGITS" : `L${l}` });

      const usableW = width - padX * 2;
      const step = usableW / Math.max(1, rowNodes.length);
      rowNodes.forEach((n, i) => {
        const x = padX + step * i + step / 2;
        posMap.set(n.id, { x, y, node: n });
      });
    });

    const maxEdgeW = Math.max(
      1,
      ...circuit.edges.map((e) => Math.abs(e.weight))
    );

    return { width, height, posMap, rowMeta, maxEdgeW };
  }, [circuit]);

  const connectedSet = useMemo(() => {
    if (!selectedNodeId || !circuit) return null;
    const s = new Set([selectedNodeId]);
    for (const e of circuit.edges) {
      if (e.source === selectedNodeId) s.add(e.target);
      if (e.target === selectedNodeId) s.add(e.source);
    }
    return s;
  }, [selectedNodeId, circuit]);

  const selectedNode = useMemo(() => {
    if (!selectedNodeId || !circuit) return null;
    return circuit.nodes.find((n) => n.id === selectedNodeId) || null;
  }, [selectedNodeId, circuit]);

  if (loading) {
    return (
      <div className="empty-state">
        Computing cross-layer virtual attribution weights (w_dec · w_enc)...
      </div>
    );
  }

  if (!circuit || !layout) {
    return (
      <div className="empty-state">
        Run a prompt and select a token to render its causal latent circuit.
      </div>
    );
  }

  return (
    <div className="circuit-wrap">
      <div className="stage-hud-top">
        <div className="hud-badge">
          <span className="hud-dot" />
          <span>
            Target token #{circuit.token_idx}:{" "}
            <strong>{JSON.stringify(circuit.token_text)}</strong> ·{" "}
            {circuit.nodes.length} nodes · {circuit.edges.length} virtual edges
          </span>
        </div>
        <div className="hud-badge" style={{ gap: 10 }}>
          <span style={{ color: "var(--sae)" }}>━ Excitatory (+)</span>
          <span style={{ color: "var(--danger)" }}>━ Inhibitory (−)</span>
        </div>
      </div>

      <div className="circuit-scroll">
        <svg
          width={layout.width}
          height={layout.height}
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          style={{ display: "block", margin: "0 auto" }}
          onClick={() => setSelectedNodeId(null)}
        >
          {/* Horizontal layer guide lines */}
          {layout.rowMeta.map((rm) => (
            <g key={rm.layer}>
              <line
                x1={48}
                y1={rm.y}
                x2={layout.width - 16}
                y2={rm.y}
                stroke="rgba(148,163,184,0.08)"
                strokeDasharray="3 4"
              />
              <text
                x={12}
                y={rm.y + 4}
                fill={rm.label === "LOGITS" ? "#38bdf8" : "#64748b"}
                fontSize="10.5"
                fontFamily="IBM Plex Mono, monospace"
                fontWeight="600"
              >
                {rm.label}
              </text>
            </g>
          ))}

          {/* Attribution edges */}
          {circuit.edges.map((e, idx) => {
            const p1 = layout.posMap.get(e.source);
            const p2 = layout.posMap.get(e.target);
            if (!p1 || !p2) return null;

            const isDirect =
              !selectedNodeId ||
              e.source === selectedNodeId ||
              e.target === selectedNodeId;
            const norm = Math.min(1, Math.abs(e.weight) / layout.maxEdgeW);
            const strokeW = 0.8 + norm * 3.2;
            const color = e.weight >= 0 ? "#34d399" : "#f87171";
            const opacity = isDirect ? 0.25 + norm * 0.7 : 0.05;

            const midY = (p1.y + p2.y) / 2;
            const d = `M ${p1.x} ${p1.y - 16} C ${p1.x} ${midY}, ${p2.x} ${midY}, ${p2.x} ${p2.y + 16}`;
            return (
              <path
                key={idx}
                d={d}
                fill="none"
                stroke={color}
                strokeWidth={strokeW}
                strokeOpacity={opacity}
              />
            );
          })}

          {/* Latent & output nodes */}
          {circuit.nodes.map((n) => {
            const pos = layout.posMap.get(n.id);
            if (!pos) return null;
            const isOut = n.kind === "output";
            const isSel = selectedNodeId === n.id;
            const dimmed = connectedSet && !connectedSet.has(n.id);
            const boxW = 144;
            const boxH = 38;
            const subtitle = isOut
              ? `${(n.prob * 100).toFixed(1)}% prob`
              : (n.top_tokens || [])
                  .slice(0, 2)
                  .map((t) => t.trim() || "␣")
                  .join(" · ");

            return (
              <g
                key={n.id}
                transform={`translate(${pos.x - boxW / 2}, ${pos.y - boxH / 2})`}
                style={{ cursor: "pointer", opacity: dimmed ? 0.22 : 1 }}
                onClick={(ev) => {
                  ev.stopPropagation();
                  setSelectedNodeId(isSel ? null : n.id);
                }}
              >
                <rect
                  width={boxW}
                  height={boxH}
                  rx={4}
                  fill={isOut ? "#0c1929" : "#0b111d"}
                  stroke={
                    isSel
                      ? "#fbbf24"
                      : isOut
                        ? "rgba(56,189,248,0.6)"
                        : "rgba(52,211,153,0.42)"
                  }
                  strokeWidth={isSel ? 1.8 : 1}
                />
                <text
                  x={8}
                  y={15}
                  fill={isOut ? "#7dd3fc" : "#f1f5f9"}
                  fontSize="11"
                  fontFamily="IBM Plex Mono, monospace"
                  fontWeight="700"
                >
                  {isOut ? JSON.stringify(n.label) : n.label}
                </text>
                {!isOut && (
                  <text
                    x={boxW - 8}
                    y={15}
                    textAnchor="end"
                    fill="#94a3b8"
                    fontSize="10"
                    fontFamily="IBM Plex Mono, monospace"
                  >
                    {n.act.toFixed(0)}
                  </text>
                )}
                <text
                  x={8}
                  y={30}
                  fill={isOut ? "#94a3b8" : "#34d399"}
                  fontSize="10"
                  fontFamily="IBM Plex Mono, monospace"
                >
                  {subtitle.slice(0, 20)}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      {selectedNode && selectedNode.kind === "latent" && (
        <div className="terrain-hud-card">
          <div className="terrain-hud-row">
            <span className="hud-layer">L{selectedNode.layer}</span>
            <span className="hud-token">#{selectedNode.feature_idx}</span>
            <span className="hud-score">act {selectedNode.act}</span>
          </div>
          <div className="terrain-hud-sub">
            Promotes: {(selectedNode.top_tokens || []).join(", ")}
          </div>
          <div className="terrain-hud-actions">
            <button
              className="btn-cmd"
              onClick={() =>
                onPinItem?.({
                  lens: circuit.lens,
                  kind: "sae",
                  id: selectedNode.feature_idx,
                  layer: selectedNode.layer,
                  label: selectedNode.label,
                  top_tokens: selectedNode.top_tokens,
                })
              }
            >
              Lock Beam
            </button>
            <button
              className="btn-cmd"
              onClick={() =>
                onInspect?.(
                  circuit.lens,
                  selectedNode.layer,
                  selectedNode.feature_idx
                )
              }
            >
              <Eye size={11} />
              Inspect
            </button>
            <button
              className="btn-cmd amber"
              onClick={() =>
                onIntervene?.(
                  "steer",
                  circuit.lens,
                  selectedNode.layer,
                  selectedNode.feature_idx,
                  selectedNode.top_tokens
                )
              }
            >
              <Zap size={11} />
              Steer
            </button>
            <button
              className="btn-cmd"
              onClick={() =>
                onIntervene?.(
                  "ablate",
                  circuit.lens,
                  selectedNode.layer,
                  selectedNode.feature_idx,
                  selectedNode.top_tokens
                )
              }
            >
              Ablate
            </button>
            <button
              className="btn-cmd"
              onClick={() =>
                onIntervene?.(
                  "swap",
                  circuit.lens,
                  selectedNode.layer,
                  selectedNode.feature_idx,
                  selectedNode.top_tokens
                )
              }
            >
              Swap
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
