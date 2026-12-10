import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";

export default function Terrain3D({
  matrixModel,
  activeTokenIdx,
  pinnedReadout,
  onSelectToken,
  onPinItem,
  onInspect,
  onIntervene,
}) {
  const mountRef = useRef(null);
  const [hovered, setHovered] = useState(null);
  const [camPreset, setCamPreset] = useState("iso");
  const cameraStateRef = useRef({
    theta: -0.68,
    phi: 0.92,
    radius: 26,
    target: new THREE.Vector3(0, 1.4, 0),
  });

  function applyPreset(preset) {
    setCamPreset(preset);
    const st = cameraStateRef.current;
    if (preset === "iso") {
      st.theta = -0.68;
      st.phi = 0.92;
      st.radius = 26;
    } else if (preset === "top") {
      st.theta = 0;
      st.phi = 0.08;
      st.radius = 28;
    } else if (preset === "side") {
      st.theta = 0;
      st.phi = 1.38;
      st.radius = 25;
    }
  }

  useEffect(() => {
    const container = mountRef.current;
    if (!container || !matrixModel) return;

    const width = container.clientWidth || 640;
    const height = container.clientHeight || 420;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x05070b);
    scene.fog = new THREE.FogExp2(0x05070b, 0.016);

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 200);
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    // Lighting
    const ambient = new THREE.AmbientLight(0x94a3b8, 0.85);
    scene.add(ambient);
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.35);
    dirLight.position.set(14, 26, 18);
    scene.add(dirLight);
    const rimLight = new THREE.DirectionalLight(
      matrixModel.isLogit ? 0x38bdf8 : 0x34d399,
      0.75
    );
    rimLight.position.set(-16, 12, -14);
    scene.add(rimLight);

    const numTokens = matrixModel.tokens.length;
    const numLayers = matrixModel.layers.length;
    const spacingX = Math.min(0.85, 22 / Math.max(1, numTokens));
    const spacingZ = Math.min(1.05, 14 / Math.max(1, numLayers));
    const totalW = numTokens * spacingX;
    const totalD = numLayers * spacingZ;

    // Subtle optical base plate & grid
    const gridHelper = new THREE.GridHelper(
      Math.max(totalW, totalD) + 4,
      24,
      0x1e293b,
      0x0f172a
    );
    gridHelper.position.y = -0.02;
    scene.add(gridHelper);

    const baseGeo = new THREE.PlaneGeometry(totalW + 1.2, totalD + 1.2);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x0a0e16,
      roughness: 0.9,
      metalness: 0.1,
    });
    const baseMesh = new THREE.Mesh(baseGeo, baseMat);
    baseMesh.rotation.x = -Math.PI / 2;
    baseMesh.position.y = -0.03;
    scene.add(baseMesh);

    // Build 3D activation columns
    const barGeo = new THREE.BoxGeometry(
      spacingX * 0.72,
      1,
      spacingZ * 0.72
    );
    const meshes = [];
    const metaByUuid = new Map();

    const lowColor = new THREE.Color(0x0f172a);
    const midColor = new THREE.Color(
      matrixModel.isLogit ? 0x0284c7 : 0x059669
    );
    const highColor = new THREE.Color(
      matrixModel.isLogit ? 0x7dd3fc : 0x6ee7b7
    );

    matrixModel.rows.forEach((row, rIdx) => {
      // matrixModel.rows[0] is highest layer; place higher layers toward -Z (back) and early layers toward +Z (front)
      const z = (rIdx - (numLayers - 1) / 2) * spacingZ;
      row.forEach((cell, cIdx) => {
        const x = (cIdx - (numTokens - 1) / 2) * spacingX;
        const norm = Math.min(1, cell.val / (matrixModel.maxVal || 1));
        const barH = Math.max(0.06, Math.pow(norm, 0.78) * 6.8);

        const color = new THREE.Color();
        if (norm < 0.45) {
          color.lerpColors(lowColor, midColor, norm / 0.45);
        } else {
          color.lerpColors(midColor, highColor, (norm - 0.45) / 0.55);
        }

        const isFocusedCol = activeTokenIdx === cell.token.index;
        const mat = new THREE.MeshStandardMaterial({
          color,
          emissive: color,
          emissiveIntensity:
            norm > 0.05 ? 0.22 + norm * 0.65 + (isFocusedCol ? 0.25 : 0) : 0.02,
          roughness: 0.28,
          metalness: 0.25,
        });

        const mesh = new THREE.Mesh(barGeo, mat);
        mesh.scale.y = barH;
        mesh.position.set(x, barH / 2, z);
        scene.add(mesh);
        meshes.push(mesh);
        metaByUuid.set(mesh.uuid, { cell, norm, baseEmissive: mat.emissiveIntensity });
      });
    });

    // Orbit + Raycast interaction
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2(-99, -99);
    let dragging = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;
    let highlightedMesh = null;

    const onPointerDown = (e) => {
      dragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
    };

    const onPointerMove = (e) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;

      if (dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
        lastX = e.clientX;
        lastY = e.clientY;
        const st = cameraStateRef.current;
        st.theta -= dx * 0.007;
        st.phi = Math.max(0.08, Math.min(1.48, st.phi - dy * 0.007));
        return;
      }

      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(meshes, false);
      if (highlightedMesh) {
        const prevMeta = metaByUuid.get(highlightedMesh.uuid);
        if (prevMeta) {
          highlightedMesh.material.emissiveIntensity = prevMeta.baseEmissive;
        }
        highlightedMesh = null;
      }

      if (hits.length > 0) {
        const hitMesh = hits[0].object;
        highlightedMesh = hitMesh;
        hitMesh.material.emissiveIntensity = 1.35;
        const meta = metaByUuid.get(hitMesh.uuid);
        if (meta) setHovered(meta.cell);
        renderer.domElement.style.cursor = "pointer";
      } else {
        setHovered(null);
        renderer.domElement.style.cursor = "grab";
      }
    };

    const onPointerUp = () => {
      if (dragging && !moved && highlightedMesh) {
        const meta = metaByUuid.get(highlightedMesh.uuid);
        if (meta?.cell) {
          onSelectToken?.(meta.cell.token.index);
        }
      }
      dragging = false;
    };

    const onWheel = (e) => {
      e.preventDefault();
      const st = cameraStateRef.current;
      st.radius = Math.max(10, Math.min(48, st.radius + e.deltaY * 0.02));
    };

    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    dom.addEventListener("wheel", onWheel, { passive: false });

    const resizeObs = new ResizeObserver(() => {
      const w = container.clientWidth || 640;
      const h = container.clientHeight || 420;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObs.observe(container);

    let rafId = 0;
    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const st = cameraStateRef.current;
      camera.position.x =
        st.target.x + st.radius * Math.sin(st.phi) * Math.sin(st.theta);
      camera.position.y = st.target.y + st.radius * Math.cos(st.phi);
      camera.position.z =
        st.target.z + st.radius * Math.sin(st.phi) * Math.cos(st.theta);
      camera.lookAt(st.target);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObs.disconnect();
      dom.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      dom.removeEventListener("wheel", onWheel);
      barGeo.dispose();
      baseGeo.dispose();
      baseMat.dispose();
      meshes.forEach((m) => m.material.dispose());
      renderer.dispose();
    };
  }, [matrixModel, activeTokenIdx]);

  return (
    <div className="stage-canvas-wrap">
      <div className="stage-hud-top">
        <div className="hud-badge">
          <span className="hud-dot" />
          <span>
            X: Tokens ({matrixModel?.tokens.length || 0}) · Z: Layers (L
            {matrixModel?.layers[matrixModel.layers.length - 1]}→L
            {matrixModel?.layers[0]}) · Y: Activation
          </span>
        </div>
        <div className="hud-controls">
          {[
            ["iso", "Isometric"],
            ["top", "Top"],
            ["side", "Side"],
          ].map(([key, label]) => (
            <button
              key={key}
              className={`btn-cmd ${camPreset === key ? "active" : ""}`}
              onClick={() => applyPreset(key)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      <div ref={mountRef} className="three-mount" />

      {hovered && (
        <div className="terrain-hud-card">
          <div className="terrain-hud-row">
            <span className="hud-layer">L{hovered.layer}</span>
            <span className="hud-token">
              {JSON.stringify(hovered.token.text)}
            </span>
            <span className="hud-score">{hovered.val.toFixed(2)}</span>
          </div>
          {hovered.topItem && (
            <>
              <div className="terrain-hud-sub">
                <strong>{hovered.topItem.label}</strong>
                {hovered.topItem.top_tokens?.length > 0 && (
                  <span> → {hovered.topItem.top_tokens.join(", ")}</span>
                )}
              </div>
              {!matrixModel.isLogit && (
                <div className="terrain-hud-actions">
                  <button
                    className="btn-cmd"
                    onClick={() =>
                      onPinItem?.({
                        lens: matrixModel.lensKey,
                        kind: "sae",
                        id: hovered.topItem.id,
                        layer: hovered.layer,
                        label: hovered.topItem.label,
                        top_tokens: hovered.topItem.top_tokens,
                      })
                    }
                  >
                    Lock Beam
                  </button>
                  <button
                    className="btn-cmd"
                    onClick={() =>
                      onInspect?.(
                        matrixModel.lensKey,
                        hovered.layer,
                        hovered.topItem.id
                      )
                    }
                  >
                    Inspect
                  </button>
                  <button
                    className="btn-cmd amber"
                    onClick={() =>
                      onIntervene?.(
                        "steer",
                        matrixModel.lensKey,
                        hovered.layer,
                        hovered.topItem.id,
                        hovered.topItem.top_tokens
                      )
                    }
                  >
                    Steer
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      )}

      <div className="stage-hud-bottom">
        Drag to orbit · Scroll to zoom · Click any peak to focus token
        {pinnedReadout ? ` · Isolated: ${pinnedReadout.label}` : ""}
      </div>
    </div>
  );
}
