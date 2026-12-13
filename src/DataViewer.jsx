import { useEffect, useRef, useState } from "react";

const API = "http://localhost:5000";

// Models the app can train. Every model except the MLP segments whole planes.
const MODEL_LABELS = {
  mlp: "MLP",
  unet: "U-Net",
  swahe: "U-Net + SWAHE pooling",
  convnext: "ConvNeXt-UNet",
  convnext_swahe: "ConvNeXt-UNet + SWAHE pooling",
  swin: "Swin-UNet",
  vit: "Vision transformer",
};
// Starting steps and learning rate for each model (transformers need a lower rate).
const MODEL_DEFAULTS = {
  mlp: { steps: 500, lr: 0.05, loss: "bce" },
  unet: { steps: 300, lr: 0.001, loss: "bce_dice" },
  swahe: { steps: 300, lr: 0.001, loss: "bce_dice" },
  convnext_swahe: { steps: 300, lr: 0.001, loss: "bce_dice" },
  convnext: { steps: 300, lr: 0.001, loss: "bce_dice" },
  swin: { steps: 300, lr: 0.0003, loss: "bce_dice" },
  vit: { steps: 300, lr: 0.0003, loss: "bce_dice" },
};
const HAS_BASE = ["unet", "swahe", "convnext", "convnext_swahe"]; // models with a "Base channels" setting
// "Failed to fetch" means the backend didn't answer; anything else is a real error to show.
const networkOr = (e) =>
  /fetch|network/i.test(e.message)
    ? "Could not reach the backend"
    : `Something went wrong: ${e.message}`;
const usesSwahe = (m) => m === "swahe" || m === "convnext_swahe"; // has the "SWAHE output" setting
const modelLabel = (m) => MODEL_LABELS[m] || MODEL_LABELS.unet; // old saves say "unet"

const styles = {
  overlay: {
    position: "fixed",
    inset: 0,
    background: "rgba(15, 23, 42, 0.55)",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    zIndex: 1000,
  },
  modal: {
    background: "#ffffff",
    borderRadius: 14,
    width: "min(1100px, 94vw)",
    maxHeight: "90vh",
    display: "flex",
    flexDirection: "column",
    boxShadow: "0 20px 60px rgba(15, 23, 42, 0.35)",
  },
  header: {
    display: "flex",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    padding: "14px 20px",
    borderBottom: "1px solid #e2e8f0",
  },
  title: { margin: 0, fontSize: "1.1rem", color: "#1e3a8a" },
  headerButtons: { display: "flex", gap: 8, alignItems: "center" },
  body: { overflowY: "auto", padding: "16px 20px 24px" },
  note: { color: "#475569", fontSize: "0.9rem", margin: "0 0 12px" },
  row: {
    display: "flex",
    gap: 24,
    alignItems: "flex-start",
    flexWrap: "wrap",
    padding: "16px 0",
    borderTop: "1px solid #e2e8f0",
  },
  rowTitle: { fontWeight: 600, color: "#1e3a8a", margin: "0 0 8px" },
  imageWrap: { position: "relative", width: 340, background: "#000" },
  stripColumn: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    gap: 6,
  },
  stripLabel: { fontSize: "0.8rem", color: "#475569", textAlign: "center" },
  button: {
    padding: "6px 12px",
    borderRadius: 8,
    border: "1px solid #2563eb",
    background: "#ffffff",
    color: "#2563eb",
    cursor: "pointer",
    fontSize: "0.9rem",
  },
  panel: {
    border: "1px solid #e2e8f0",
    borderRadius: 10,
    padding: "12px 14px",
    marginBottom: 12,
    background: "#f8fafc",
  },
  field: {
    display: "flex",
    flexDirection: "column",
    gap: 2,
    fontSize: "0.8rem",
    color: "#334155",
  },
  input: {
    width: 80,
    padding: "4px 6px",
    borderRadius: 6,
    border: "1px solid #cbd5e1",
  },
  primary: {
    padding: "7px 16px",
    borderRadius: 8,
    border: "1px solid #2563eb",
    background: "#2563eb",
    color: "#ffffff",
    cursor: "pointer",
    fontSize: "0.9rem",
  },
  toggle: {
    fontSize: "0.85rem",
    color: "#334155",
    display: "flex",
    gap: 4,
    alignItems: "center",
  },
};

function PlaneRow({
  plane,
  patchSize,
  showMask,
  showBoxes,
  guessAsMask,
  showPatches = true,
}) {
  const stripScale = 8; // each patch pixel is drawn 8 x 8 screen pixels

  return (
    <div style={styles.row}>
      <div>
        <p style={styles.rowTitle}>
          {plane.filename} · plane {plane.plane + 1}
        </p>
        <div style={styles.imageWrap}>
          <img
            src={plane.image}
            alt="downsampled plane"
            style={{
              width: "100%",
              display: "block",
              imageRendering: "pixelated",
            }}
          />
          {showMask && plane.mask && (
            <img
              src={plane.mask}
              alt="painted mask"
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                opacity: 0.45,
                imageRendering: "pixelated",
              }}
            />
          )}
          {showBoxes && showPatches && (
            <svg
              viewBox={`0 0 ${plane.width} ${plane.height}`}
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
              }}
            >
              {plane.unpainted.map((p, i) => (
                <rect
                  key={`u${i}`}
                  x={p.x}
                  y={p.y}
                  width={patchSize}
                  height={patchSize}
                  fill="none"
                  stroke="#22d3ee"
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              {plane.painted.map((p, i) => (
                <rect
                  key={`p${i}`}
                  x={p.x}
                  y={p.y}
                  width={patchSize}
                  height={patchSize}
                  fill="none"
                  stroke="#84cc16"
                  strokeWidth="2"
                  vectorEffect="non-scaling-stroke"
                />
              ))}
            </svg>
          )}
        </div>
        <div style={{ ...styles.stripLabel, marginTop: 6 }}>
          {plane.width} × {plane.height} px (downsampled)
        </div>
      </div>

      {showPatches && plane.paintedStrip && (
        <div style={styles.stripColumn}>
          <img
            src={plane.paintedStrip}
            alt="painted patches"
            style={{
              width: patchSize * stripScale,
              imageRendering: "pixelated",
              border: "2px solid #84cc16",
            }}
          />
          <div style={styles.stripLabel}>
            painted
            <br />
            {plane.painted.length} patches
          </div>
        </div>
      )}

      {showPatches && plane.unpaintedStrip && (
        <div style={styles.stripColumn}>
          <img
            src={plane.unpaintedStrip}
            alt="not painted patches"
            style={{
              width: patchSize * stripScale,
              imageRendering: "pixelated",
              border: "2px solid #22d3ee",
            }}
          />
          <div style={styles.stripLabel}>
            not painted
            <br />
            {plane.unpainted.length} patches
          </div>
        </div>
      )}

      {plane.guess && (
        <div style={styles.stripColumn}>
          <div
            style={{
              ...styles.imageWrap,
              border: "2px solid #f97316",
              boxSizing: "content-box",
            }}
          >
            <img
              src={guessAsMask ? plane.image : plane.guess}
              alt="network guess"
              style={{
                width: "100%",
                display: "block",
                imageRendering: "pixelated",
              }}
            />
            {guessAsMask && (
              <img
                src={plane.guessMask}
                alt="guess as mask"
                style={{
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  opacity: 0.45,
                  imageRendering: "pixelated",
                }}
              />
            )}
          </div>
          <div style={styles.stripLabel}>
            Predictions on held out plane
            {plane.dice != null && (
              <>
                <br />
                overlap with your painting (Dice): {plane.dice.toFixed(2)}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

const CHART_FONT =
  "'DejaVu Sans', system-ui, -apple-system, 'Segoe UI', sans-serif";
// One colour per model, as in Homework 3's loss_curves.png.
const MODEL_COLORS = {
  unet: "#534AB7",
  swahe: "#D85A30",
  convnext_swahe: "#BA7517",
  convnext: "#D4537E",
  swin: "#378ADD",
  vit: "#1D9E75",
  mlp: "#64748B",
};
const EXTRA_COLORS = [
  "#854F0B",
  "#0F6E56",
  "#993556",
  "#185FA5",
  "#3B6D11",
  "#A32D2D",
];
const LOSS_NAMES = {
  bce: "BCE",
  dice: "Dice",
  bce_dice: "BCE + Dice",
};
const lossName = (loss, beta) =>
  loss === "tversky"
    ? `Tversky, β = ${beta ?? 0.7}`
    : LOSS_NAMES[loss] || "loss";

// Round tick values between lo and hi, like matplotlib's default ticks (steps of 1, 2 or 5).
function niceTicks(lo, hi, count = 6) {
  const span = hi - lo || 1;
  const mag = 10 ** Math.floor(Math.log10(span / count));
  const step = [1, 2, 5, 10]
    .map((m) => m * mag)
    .find((st) => span / st <= count);
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  const ticks = [];
  for (
    let t = Math.ceil(lo / step - 1e-9) * step;
    t <= hi + step * 1e-6;
    t += step
  ) {
    ticks.push({ value: t, text: t.toFixed(decimals) }); // same decimals on every tick
  }
  return ticks;
}

// One matplotlib-style axes: left and bottom spines, light grid, ticks, labels, legend.
function Axes({
  x0,
  y0,
  w,
  h,
  xr,
  yr,
  title,
  xLabel,
  yLabel,
  lines,
  dots = [],
  legend,
  legendAt,
}) {
  const sx = (v) => x0 + ((v - xr[0]) / (xr[1] - xr[0])) * w;
  const sy = (v) => y0 + h - ((v - yr[0]) / (yr[1] - yr[0])) * h;
  const xt = niceTicks(Math.max(0, xr[0]), xr[1]);
  const yt = niceTicks(yr[0], yr[1]);
  const lx = legendAt === "top" ? x0 + 36 : x0 + 14;
  const ly =
    legendAt === "top" ? y0 + 16 : y0 + h - 14 - (legend.length - 1) * 21;
  return (
    <g fontFamily={CHART_FONT} fill="#111">
      <text x={x0 + w / 2} y={y0 - 16} textAnchor="middle" fontSize="16">
        {title}
      </text>
      {yt.map(({ value: t, text }) => (
        <g key={`y${text}`}>
          <line
            x1={x0}
            x2={x0 + w}
            y1={sy(t)}
            y2={sy(t)}
            stroke="#000"
            strokeOpacity="0.08"
          />
          <line x1={x0 - 5} x2={x0} y1={sy(t)} y2={sy(t)} stroke="#000" />
          <text x={x0 - 9} y={sy(t) + 4.5} textAnchor="end" fontSize="13">
            {text}
          </text>
        </g>
      ))}
      {xt.map(({ value: t, text }) => (
        <g key={`x${text}`}>
          <line
            x1={sx(t)}
            x2={sx(t)}
            y1={y0}
            y2={y0 + h}
            stroke="#000"
            strokeOpacity="0.08"
          />
          <line
            x1={sx(t)}
            x2={sx(t)}
            y1={y0 + h}
            y2={y0 + h + 5}
            stroke="#000"
          />
          <text x={sx(t)} y={y0 + h + 21} textAnchor="middle" fontSize="13">
            {text}
          </text>
        </g>
      ))}
      {lines.map((l) =>
        l.points.length > 1 ? (
          <polyline
            key={l.key}
            points={l.points
              .map(([a, b]) => `${sx(a).toFixed(1)},${sy(b).toFixed(1)}`)
              .join(" ")}
            fill="none"
            stroke={l.color}
            strokeWidth="2.2"
            strokeLinejoin="round"
            strokeDasharray={l.dashed ? "7 4" : undefined}
          />
        ) : null,
      )}
      {dots.map((d) => (
        <circle key={d.key} cx={sx(d.x)} cy={sy(d.y)} r="5" fill={d.color} />
      ))}
      <line
        x1={x0}
        x2={x0}
        y1={y0}
        y2={y0 + h}
        stroke="#000"
        strokeWidth="1.2"
      />
      <line
        x1={x0}
        x2={x0 + w}
        y1={y0 + h}
        y2={y0 + h}
        stroke="#000"
        strokeWidth="1.2"
      />
      <text x={x0 + w / 2} y={y0 + h + 46} textAnchor="middle" fontSize="14">
        {xLabel}
      </text>
      <text
        x={x0 - 52}
        y={y0 + h / 2}
        textAnchor="middle"
        fontSize="14"
        transform={`rotate(-90 ${x0 - 52} ${y0 + h / 2})`}
      >
        {yLabel}
      </text>
      {legend.map((e, i) => (
        <g key={e.key} transform={`translate(${lx}, ${ly + i * 21})`}>
          <line
            x1="0"
            x2="28"
            y1="-4"
            y2="-4"
            stroke={e.color}
            strokeWidth="2.5"
            strokeDasharray={e.dashed ? "7 4" : undefined}
          />
          <text x="38" y="0" fontSize="12.5">
            {e.label}
          </text>
        </g>
      ))}
    </g>
  );
}

// Training and validation loss (left) and validation Dice (right) for one or more runs,
// styled like loss_curves.png from Homework 3. `runs`: [{ key, label, kind, history }].
function LossChart({ runs, isPlaneModel, loss, beta, metricName }) {
  const svgRef = useRef(null);
  const shown = runs.filter((r) => (r.history || []).length > 1);
  if (shown.length === 0) return null;

  const used = new Set();
  const series = shown.map((r, i) => {
    let color = MODEL_COLORS[r.kind] || EXTRA_COLORS[i % EXTRA_COLORS.length];
    if (used.has(color)) color = EXTRA_COLORS[i % EXTRA_COLORS.length];
    used.add(color);
    const h = r.history;
    const val = h
      .filter((p) => p.valLoss != null)
      .map((p) => [p.step, p.valLoss]);
    const best = val.length
      ? val.reduce((a, b) => (b[1] < a[1] ? b : a))
      : null;
    return {
      ...r,
      color,
      train: h.map((p) => [p.step, p.loss]),
      val,
      best,
      metric: h.filter((p) => p.acc != null).map((p) => [p.step, p.acc]),
    };
  });

  const xMax = Math.max(
    ...series.map((s) => s.train[s.train.length - 1][0]),
    1,
  );
  const xr = [-0.03 * xMax, 1.03 * xMax];
  const ys = series.flatMap((s) => [...s.train, ...s.val].map((p) => p[1]));
  const lo = Math.min(...ys),
    hi = Math.max(...ys),
    pad = (hi - lo || 0.1) * 0.06;
  const yr = [Math.max(0, lo - pad), hi + pad];

  const lossLines = series.flatMap((s) => [
    { key: `${s.key}-t`, points: s.train, color: s.color },
    { key: `${s.key}-v`, points: s.val, color: s.color, dashed: true },
  ]);
  const lossLegend = series.flatMap((s) => [
    { key: `${s.key}-t`, label: `${s.label}: training`, color: s.color },
    ...(s.best
      ? [
          {
            key: `${s.key}-v`,
            label: `${s.label}: validation (best ${s.best[1].toFixed(3)} @ step ${s.best[0]})`,
            color: s.color,
            dashed: true,
          },
        ]
      : []),
  ]);
  const dots = series
    .filter((s) => s.best)
    .map((s) => ({ key: s.key, x: s.best[0], y: s.best[1], color: s.color }));
  const metricTitle = isPlaneModel ? "Validation Dice" : "Validation accuracy";
  const W = 1000,
    H = 400;

  function downloadPng() {
    const xml = new XMLSerializer().serializeToString(svgRef.current);
    const img = new Image();
    img.onload = () => {
      const canvas = document.createElement("canvas");
      canvas.width = W * 2;
      canvas.height = H * 2;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      const a = document.createElement("a");
      a.download = "loss_curves.png";
      a.href = canvas.toDataURL("image/png");
      a.click();
    };
    img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(xml);
  }

  function downloadCsv() {
    const lines = [
      "model,step,train_loss,val_loss," +
        (isPlaneModel ? "val_dice" : "val_accuracy"),
    ];
    series.forEach((s) =>
      s.history.forEach((p) =>
        lines.push(
          [`"${s.label}"`, p.step, p.loss, p.valLoss ?? "", p.acc ?? ""].join(
            ",",
          ),
        ),
      ),
    );
    const a = document.createElement("a");
    a.download = "loss_history.csv";
    a.href = URL.createObjectURL(
      new Blob([lines.join("\n")], { type: "text/csv" }),
    );
    a.click();
  }

  return (
    <div>
      <svg
        ref={svgRef}
        xmlns="http://www.w3.org/2000/svg"
        viewBox={`0 0 ${W} ${H}`}
        style={{
          width: "100%",
          maxWidth: W,
          display: "block",
          background: "#fff",
        }}
      >
        <rect x="0" y="0" width={W} height={H} fill="#ffffff" />
        <Axes
          x0={80}
          y0={50}
          w={520}
          h={270}
          xr={xr}
          yr={yr}
          title={`Training and validation loss (${lossName(loss, beta)})`}
          xLabel="Training step"
          yLabel="Loss"
          lines={lossLines}
          dots={dots}
          legend={lossLegend}
          legendAt="top"
        />
        <Axes
          x0={700}
          y0={50}
          w={280}
          h={270}
          xr={xr}
          yr={[0, 1]}
          title={metricTitle}
          xLabel="Training step"
          yLabel={isPlaneModel ? "Dice" : "Accuracy"}
          lines={series.map((s) => ({
            key: `${s.key}-m`,
            points: s.metric,
            color: s.color,
          }))}
          legend={series.map((s) => ({
            key: `${s.key}-m`,
            label: s.label,
            color: s.color,
          }))}
          legendAt="bottom"
        />
      </svg>
      <div
        style={{ display: "flex", gap: 8, margin: "6px 0 0", flexWrap: "wrap" }}
      >
        <button style={styles.button} onClick={downloadPng}>
          Download graph (PNG)
        </button>
        <button style={styles.button} onClick={downloadCsv}>
          Download numbers (CSV)
        </button>
        <span
          style={{
            ...styles.note,
            margin: 0,
            alignSelf: "center",
            fontSize: "0.8rem",
          }}
        >
          Solid: training loss, averaged since the previous check. Dashed:
          validation loss on the held-out planes, with a dot at its lowest
          point. {metricName} is measured every 10 steps.
        </span>
      </div>
    </div>
  );
}

const MASK_GREEN = "rgb(26, 191, 102)"; // (0.1, 0.75, 0.4) in Homework 3's predict_h3.py
const TILE = 230; // size of one square in the figure, in pixels

// One square of the figure: the plane in gray, a mask drawn over it at 50% in one colour.
// The mask PNG is only used for its shape (CSS mask-image), so any colour can be used.
function Tile({ image, overlay, color }) {
  const shape = overlay && {
    WebkitMaskImage: `url(${overlay})`,
    maskImage: `url(${overlay})`,
  };
  return (
    <div
      style={{
        position: "relative",
        width: TILE,
        height: TILE,
        background: "#000",
      }}
    >
      <img
        src={image}
        alt=""
        style={{
          width: "100%",
          height: "100%",
          display: "block",
          imageRendering: "pixelated",
        }}
      />
      {overlay && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            background: color,
            opacity: 0.5,
            ...shape,
            WebkitMaskSize: "100% 100%",
            maskSize: "100% 100%",
          }}
        />
      )}
    </div>
  );
}

// The titles and squares of the figure, row by row, like predictions.png in Homework 3:
// plane | painted mask (green) | prediction (in the model's colour).
function figureCells(rows, model) {
  return rows.map((r) => {
    const role = r.mask ? "validation" : "never painted";
    const maskTitle = r.mask
      ? [`Painted mask (${Math.round(r.paintedPct ?? 0)}% painted)`]
      : ["no painting"];
    const predTitle = [`${model.name} (${model.weights})`];
    if (r.dice != null) predTitle.push(`Dice ${r.dice.toFixed(3)}`);
    return [
      { key: "img", title: [`plane ${r.plane + 1} (${role})`], image: r.image },
      {
        key: "mask",
        title: maskTitle,
        image: r.image,
        overlay: r.mask,
        color: MASK_GREEN,
      },
      {
        key: "pred",
        title: predTitle,
        image: r.image,
        overlay: r.guessMask,
        color: model.color,
      },
    ];
  });
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve(im);
    im.onerror = reject;
    im.src = src;
  });
}

// Draws the same figure on a canvas and downloads it as a PNG.
async function downloadFigure(cells, filename) {
  const pad = 14,
    titleH = 40,
    scale = 2;
  const cols = 3,
    w = pad + cols * (TILE + pad),
    h = pad + cells.length * (titleH + TILE + pad);
  const canvas = document.createElement("canvas");
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.imageSmoothingEnabled = false;
  const tint = document.createElement("canvas");
  for (let r = 0; r < cells.length; r++) {
    for (let c = 0; c < cols; c++) {
      const cell = cells[r][c];
      const x = pad + c * (TILE + pad),
        y = pad + r * (titleH + TILE + pad);
      ctx.fillStyle = "#111";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      cell.title.forEach((line, i) =>
        ctx.fillText(
          line,
          x + TILE / 2,
          y + titleH - 6 - (cell.title.length - 1 - i) * 16,
        ),
      );
      const im = await loadImage(cell.image);
      ctx.drawImage(im, x, y + titleH, TILE, TILE);
      if (cell.overlay) {
        // colour the mask: keep its shape (source-in), fill with the colour, draw at 50%
        const m = await loadImage(cell.overlay);
        tint.width = m.width;
        tint.height = m.height;
        const t = tint.getContext("2d");
        t.globalCompositeOperation = "source-over";
        t.clearRect(0, 0, m.width, m.height);
        t.drawImage(m, 0, 0);
        t.globalCompositeOperation = "source-in";
        t.fillStyle = cell.color;
        t.fillRect(0, 0, m.width, m.height);
        ctx.globalAlpha = 0.5;
        ctx.drawImage(tint, x, y + titleH, TILE, TILE);
        ctx.globalAlpha = 1;
      }
    }
  }
  const a = document.createElement("a");
  a.href = canvas.toDataURL("image/png");
  a.download = filename;
  a.click();
}

// Validation planes and never-painted planes together in one figure, like Homework 3.
function PredictionFigure({ rows, model }) {
  const cells = figureCells(rows, model);
  return (
    <div>
      <div style={{ overflowX: "auto", background: "#fff", padding: "6px 0" }}>
        <div
          style={{
            display: "grid",
            gridTemplateColumns: `repeat(3, ${TILE}px)`,
            columnGap: 14,
            rowGap: 16,
            width: "max-content",
            margin: "0 auto",
          }}
        >
          {cells.map((row, i) =>
            row.map((cell) => (
              <div key={`${i}-${cell.key}`}>
                <div
                  style={{
                    height: 38,
                    display: "flex",
                    flexDirection: "column",
                    justifyContent: "flex-end",
                    textAlign: "center",
                    fontSize: 13,
                    lineHeight: "16px",
                    color: "#111",
                    marginBottom: 2,
                  }}
                >
                  {cell.title.map((t) => (
                    <div key={t}>{t}</div>
                  ))}
                </div>
                <Tile
                  image={cell.image}
                  overlay={cell.overlay}
                  color={cell.color}
                />
              </div>
            )),
          )}
        </div>
      </div>
      <div
        style={{ display: "flex", justifyContent: "flex-end", marginTop: 8 }}
      >
        <button
          type="button"
          style={styles.button}
          onClick={() => downloadFigure(cells, "predictions.png")}
        >
          Download figure (PNG)
        </button>
      </div>
    </div>
  );
}

function figureModelName(config, model) {
  const kind = (config && config.model) || model;
  return (
    modelLabel(kind) +
    (usesSwahe(kind) ? ` (${(config && config.swahe_mode) || "rank"})` : "")
  );
}

// "best @ step 90" / "final, step 120", for titles and the weights choice.
function weightsText(which, v) {
  if (!v) return which;
  if (v.step == null) return `${which} weights`;
  return which === "best" ? `best @ step ${v.step}` : `final, step ${v.step}`;
}

export default function DataViewer({ onClose, filename }) {
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [showMask, setShowMask] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [guessAsMask, setGuessAsMask] = useState(true);

  const [model, setModel] = useState("mlp");
  const [base, setBase] = useState(16);
  const [loss, setLoss] = useState("bce");
  const [beta, setBeta] = useState(0.7);
  const [swaheMode, setSwaheMode] = useState("rank");
  const [compare, setCompare] = useState([]); // saved models drawn next to the current run
  const [patch, setPatch] = useState(31);
  const [hidden, setHidden] = useState(32);
  const [steps, setSteps] = useState(500);
  const [lr, setLr] = useState(0.05);
  const [job, setJob] = useState({ state: "idle", history: [] });
  const [saveName, setSaveName] = useState("");
  const [savedModels, setSavedModels] = useState([]);
  const [pick, setPick] = useState("");
  const [modelMsg, setModelMsg] = useState("");

  function load(p = patch) {
    setLoading(true);
    setError("");
    fetch(
      `${API}/api/ml/preview?planes=3&patch=${p}&filename=${encodeURIComponent(filename || "")}`,
    )
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        if (!ok) {
          setError(data.error || "Could not load the training data");
          return;
        }
        setPreview(data);
      })
      .catch(() => setError("Could not reach the backend"))
      .finally(() => setLoading(false));
  }

  // Choose which weights make the predictions: "best" (lowest validation loss) or "final".
  function chooseWeights(which) {
    fetch(`${API}/api/ml/weights`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ which }),
    })
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        if (!ok) {
          setModelMsg(data.error || "Could not switch weights");
          return;
        }
        setJob(data);
        load(patch); // redraw the predictions with the chosen weights
      })
      .catch((e) => setModelMsg(networkOr(e)));
  }

  function refreshStatus() {
    return fetch(`${API}/api/ml/train/status`)
      .then((res) => res.json())
      .then(setJob)
      .catch(() => {});
  }

  function startTraining() {
    setError("");
    fetch(`${API}/api/ml/train`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model,
        base,
        patch,
        hidden,
        steps,
        lr,
        loss,
        beta,
        swahe_mode: swaheMode,
        filename,
      }),
    })
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        if (!ok) setError(data.error || "Could not start training");
        else setJob(data);
      })
      .catch(() => setError("Could not reach the backend"));
  }

  function stopTraining() {
    fetch(`${API}/api/ml/train/stop`, { method: "POST" }).catch(() => {});
  }

  function refreshModels() {
    fetch(`${API}/api/ml/models`)
      .then((res) => res.json())
      .then((list) => {
        setSavedModels(list);
        setPick((p) => p || (list[0] ? list[0].name : ""));
      })
      .catch(() => {});
  }

  function saveModel() {
    setModelMsg("");
    fetch(`${API}/api/ml/model/save`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name:
          saveName ||
          `${model}_${new Date().toISOString().slice(0, 16).replace(/[-:T]/g, "")}`,
      }),
    })
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        if (!ok) {
          setModelMsg(data.error || "Could not save the model");
          return;
        }
        setModelMsg(`Saved ${data.saved}.pt to: ${data.paths.join("  and  ")}`);
        setSaveName("");
        setPick(data.saved);
        refreshModels();
        refreshStatus();
      })
      .catch((e) => setModelMsg(networkOr(e)));
  }

  function loadModel() {
    if (!pick) return;
    setModelMsg("");
    fetch(`${API}/api/ml/model/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: pick }),
    })
      .then((res) => res.json().then((data) => ({ ok: res.ok, data })))
      .then(({ ok, data }) => {
        if (!ok) {
          setModelMsg(data.error || "Could not load the model");
          return;
        }
        setJob(data);
        const c = data.config || {}; // make the controls match the loaded model
        if (c.model) setModel(c.model);
        if (c.base) setBase(c.base);
        if (c.patch) setPatch(c.patch);
        if (c.hidden) setHidden(c.hidden);
        if (c.steps) setSteps(c.steps);
        if (c.lr) setLr(c.lr);
        if (c.loss) setLoss(c.loss);
        if (c.beta) setBeta(c.beta);
        if (c.swahe_mode) setSwaheMode(c.swahe_mode);
        setModelMsg(`Loaded ${data.loadedName}`);
        load(c.patch || patch);
      })
      .catch((e) => setModelMsg(networkOr(e)));
  }

  const running = job.state === "loading" || job.state === "training";

  useEffect(() => {
    load();
    refreshStatus();
    refreshModels();
  }, []);

  // while training, ask for progress once a second
  useEffect(() => {
    if (!running) return;
    const id = setInterval(refreshStatus, 1000);
    return () => clearInterval(id);
  }, [running]);

  // when a run finishes, reload the planes so they include the network's guess
  const wasRunning = useRef(false);
  useEffect(() => {
    if (wasRunning.current && !running && job.state !== "error") {
      load(patch);
    }
    wasRunning.current = running;
  }, [running]);

  useEffect(() => {
    function onKey(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const isPlaneModel =
    job.config && job.config.model && job.config.model !== "mlp";
  const metricName = isPlaneModel ? "test Dice" : "test accuracy";
  const fmtMetric = (m) =>
    isPlaneModel ? m.toFixed(2) : `${(m * 100).toFixed(1)}%`;
  const pct = job.steps ? Math.round((job.step / job.steps) * 100) : 0;
  const stateText = {
    idle: "Not trained yet.",
    loading: "Collecting painted planes...",
    training: `Training: step ${job.step} of ${job.steps} (${pct}%)`,
    done: `Done: ${job.step} steps.`,
    loaded: `Loaded saved model "${job.loadedName}".`,
    stopped: `Stopped at step ${job.step}.`,
    error: `Error: ${job.error}`,
  }[job.state];

  return (
    <div style={styles.overlay} onClick={onClose}>
      <div style={styles.modal} onClick={(e) => e.stopPropagation()}>
        <div style={styles.header}>
          <h2 style={styles.title}>Training data</h2>
          <div style={styles.headerButtons}>
            <label style={styles.toggle}>
              <input
                type="checkbox"
                checked={showMask}
                onChange={() => setShowMask((v) => !v)}
              />
              Mask
            </label>
            {model === "mlp" && (
              <label style={styles.toggle}>
                <input
                  type="checkbox"
                  checked={showBoxes}
                  onChange={() => setShowBoxes((v) => !v)}
                />
                Patch boxes
              </label>
            )}
            <label style={styles.toggle}>
              <input
                type="checkbox"
                checked={guessAsMask}
                onChange={() => setGuessAsMask((v) => !v)}
              />
              Guess as mask
            </label>
            <button
              style={styles.button}
              onClick={() => load()}
              disabled={loading}
            >
              Show other planes
            </button>
            <button style={styles.button} onClick={onClose}>
              Close
            </button>
          </div>
        </div>

        <div style={styles.body}>
          <div style={styles.panel}>
            <div
              style={{
                display: "flex",
                gap: 14,
                alignItems: "flex-end",
                flexWrap: "wrap",
              }}
            >
              <label style={styles.field}>
                Model
                <select
                  style={{ ...styles.input, width: 190 }}
                  value={model}
                  disabled={running}
                  onChange={(e) => {
                    const m = e.target.value;
                    const d = MODEL_DEFAULTS[m];
                    setModel(m);
                    setSteps(d.steps); // sensible starting values for each model
                    setLr(d.lr);
                    setLoss(d.loss);
                  }}
                >
                  <option value="mlp">MLP (patches)</option>
                  <option value="unet">U-Net (whole planes)</option>
                  <option value="swahe">U-Net + SWAHE pooling</option>
                  <option value="convnext">ConvNeXt-UNet</option>
                  <option value="convnext_swahe">
                    ConvNeXt-UNet + SWAHE pooling
                  </option>
                  <option value="swin">Swin-UNet</option>
                  <option value="vit">Vision transformer</option>
                </select>
              </label>
              {model === "mlp" && (
                <>
                  <label style={styles.field}>
                    Patch size
                    <select
                      style={styles.input}
                      value={patch}
                      disabled={running}
                      onChange={(e) => {
                        const p = Number(e.target.value);
                        setPatch(p);
                        load(p);
                      }}
                    >
                      {[3, 5, 7, 9, 11, 15, 21, 31].map((p) => (
                        <option key={p} value={p}>
                          {p} × {p}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label style={styles.field}>
                    Hidden units
                    <input
                      style={styles.input}
                      type="number"
                      min="1"
                      max="512"
                      value={hidden}
                      disabled={running}
                      onChange={(e) => setHidden(Number(e.target.value))}
                    />
                  </label>
                </>
              )}
              {usesSwahe(model) && (
                <label style={styles.field}>
                  SWAHE output
                  <select
                    style={styles.input}
                    value={swaheMode}
                    disabled={running}
                    onChange={(e) => setSwaheMode(e.target.value)}
                  >
                    <option value="rank">rank</option>
                    <option value="gate">gate</option>
                  </select>
                </label>
              )}
              {HAS_BASE.includes(model) && (
                <label style={styles.field}>
                  Base channels
                  <select
                    style={styles.input}
                    value={base}
                    disabled={running}
                    onChange={(e) => setBase(Number(e.target.value))}
                  >
                    {[8, 16, 32].map((b) => (
                      <option key={b} value={b}>
                        {b}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <label style={styles.field}>
                Steps
                <input
                  style={styles.input}
                  type="number"
                  min="1"
                  max="20000"
                  value={steps}
                  disabled={running}
                  onChange={(e) => setSteps(Number(e.target.value))}
                />
              </label>
              <label style={styles.field}>
                Learning rate
                <input
                  style={styles.input}
                  type="number"
                  step="0.01"
                  min="0.0001"
                  value={lr}
                  disabled={running}
                  onChange={(e) => setLr(Number(e.target.value))}
                />
              </label>
              <label style={styles.field}>
                Loss function
                <select
                  style={{ ...styles.input, width: 150 }}
                  value={loss}
                  disabled={running}
                  onChange={(e) => setLoss(e.target.value)}
                >
                  <option value="bce">Cross-entropy</option>
                  <option value="dice">Dice</option>
                  <option value="tversky">Tversky</option>
                  <option value="bce_dice">Cross-entropy + Dice</option>
                </select>
              </label>
              {loss === "tversky" && (
                <label
                  style={styles.field}
                  title="Penalty for missing painted pixels. Extra pixels are penalized 1 - this value."
                >
                  Tversky β (misses)
                  <input
                    style={styles.input}
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="0.95"
                    value={beta}
                    disabled={running}
                    onChange={(e) => setBeta(Number(e.target.value))}
                  />
                </label>
              )}
              {running ? (
                <button style={styles.button} onClick={stopTraining}>
                  Stop
                </button>
              ) : (
                <button
                  style={styles.primary}
                  onClick={startTraining}
                  disabled={!filename}
                >
                  Train
                </button>
              )}
            </div>

            <div
              style={{
                display: "flex",
                gap: 10,
                alignItems: "flex-end",
                flexWrap: "wrap",
                marginTop: 10,
              }}
            >
              <label style={styles.field}>
                Save current model as
                <input
                  style={{ ...styles.input, width: 170 }}
                  type="text"
                  placeholder="name (optional)"
                  value={saveName}
                  disabled={running || !job.hasModel}
                  onChange={(e) => setSaveName(e.target.value)}
                />
              </label>
              <button
                style={styles.button}
                onClick={saveModel}
                disabled={running || !job.hasModel}
              >
                Save model
              </button>
              <label style={{ ...styles.field, marginLeft: 12 }}>
                Saved models
                <select
                  style={{ ...styles.input, width: 230 }}
                  value={pick}
                  disabled={running || savedModels.length === 0}
                  onChange={(e) => setPick(e.target.value)}
                >
                  {savedModels.length === 0 && (
                    <option value="">none saved yet</option>
                  )}
                  {savedModels.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name} · {modelLabel(m.kind)}
                      {m.metric != null
                        ? ` · ${m.kind !== "mlp" ? m.metric.toFixed(2) : `${(m.metric * 100).toFixed(0)}%`}`
                        : ""}
                    </option>
                  ))}
                </select>
              </label>
              <button
                style={styles.button}
                onClick={loadModel}
                disabled={running || !pick}
              >
                Load model
              </button>
              {pick && !running && (
                <a
                  style={{
                    ...styles.button,
                    textDecoration: "none",
                    display: "inline-block",
                  }}
                  href={`${API}/api/ml/model/download/${encodeURIComponent(pick)}`}
                >
                  Download weights (.pt)
                </a>
              )}
            </div>
            {modelMsg && (
              <p style={{ ...styles.note, margin: "6px 0 0" }}>{modelMsg}</p>
            )}

            <p style={{ ...styles.note, margin: "10px 0 6px" }}>
              <b>
                {filename
                  ? `Training on: ${filename}`
                  : "No image open. Open one in the viewer to train."}
              </b>
              {job.config && job.config.loss && (
                <span>
                  {" "}
                  · {modelLabel(job.config.model)}
                  {usesSwahe(job.config.model)
                    ? ` (${job.config.swahe_mode || "rank"})`
                    : ""}{" "}
                  ·{" "}
                  {
                    {
                      bce: "cross-entropy",
                      dice: "Dice",
                      tversky: `Tversky (β ${job.config.beta})`,
                      bce_dice: "cross-entropy + Dice",
                    }[job.config.loss]
                  }{" "}
                  loss
                </span>
              )}
              <br />
              {stateText}
              {job.state === "training" &&
                job.testAcc != null &&
                `  train loss ${job.loss.toFixed(4)}` +
                  (job.valLoss != null
                    ? `  ·  val loss ${job.valLoss.toFixed(4)}`
                    : "") +
                  `  ·  ${metricName} ${fmtMetric(job.testAcc)}`}
              {job.state !== "training" &&
                job.testAcc != null &&
                job.state !== "error" &&
                `  ${metricName} ${fmtMetric(job.testAcc)}` +
                  (job.weights
                    ? ` (${weightsText(job.weights.active, job.weights.versions[job.weights.active])} weights)`
                    : "")}
            </p>
            {job.info && job.info.planes && (
              <p style={{ ...styles.note, margin: "0 0 6px" }}>
                {job.info.trainPatches
                  ? `${job.info.planes} painted planes · ${job.info.trainPatches} training patches · ${job.info.testPatches} test patches`
                  : `${job.info.planes} painted planes · ${job.info.trainPlanes} training planes · ${job.info.testPlanes} test planes`}
              </p>
            )}
            {job.weights && Object.keys(job.weights.versions).length > 0 && (
              <div
                style={{
                  ...styles.note,
                  margin: "0 0 8px",
                  display: "flex",
                  gap: 16,
                  flexWrap: "wrap",
                  alignItems: "center",
                }}
              >
                <b style={{ color: "#1e3a8a" }}>
                  Weights used for predictions:
                </b>
                {["best", "final"].map((which) => {
                  const v = job.weights.versions[which];
                  const busy =
                    job.state === "training" || job.state === "loading";
                  return (
                    <label
                      key={which}
                      style={{
                        display: "flex",
                        gap: 5,
                        alignItems: "center",
                        opacity: v ? 1 : 0.45,
                      }}
                    >
                      <input
                        type="radio"
                        name="weights"
                        checked={job.weights.active === which}
                        disabled={!v || busy}
                        onChange={() => chooseWeights(which)}
                      />
                      <span>
                        {which === "best"
                          ? "Best (lowest val loss)"
                          : "Final (last step)"}
                        {v
                          ? ` · ${v.step != null ? `step ${v.step} · ` : ""}${v.valLoss != null ? `val loss ${v.valLoss.toFixed(4)} · ` : ""}${metricName} ${fmtMetric(v.dice)}`
                          : " · not in this save"}
                      </span>
                    </label>
                  );
                })}
              </div>
            )}
            <LossChart
              runs={[
                {
                  key: "current",
                  label: job.loadedName
                    ? job.loadedName
                    : `${modelLabel((job.config && job.config.model) || model)}${
                        job.config && usesSwahe(job.config.model)
                          ? ` (${job.config.swahe_mode || "rank"})`
                          : ""
                      }`,
                  kind: (job.config && job.config.model) || model,
                  history: job.history || [],
                },
                ...savedModels
                  .filter(
                    (m) =>
                      compare.includes(m.name) && m.name !== job.loadedName,
                  )
                  .map((m) => ({
                    key: `saved-${m.name}`,
                    label: m.name,
                    kind: m.kind,
                    history: m.history,
                  })),
              ]}
              isPlaneModel={
                job.config ? job.config.model !== "mlp" : model !== "mlp"
              }
              loss={(job.config && job.config.loss) || loss}
              beta={(job.config && job.config.beta) || beta}
              metricName={metricName}
            />
            {savedModels.some((m) => (m.history || []).length > 1) && (
              <div
                style={{
                  ...styles.note,
                  margin: "8px 0 0",
                  display: "flex",
                  gap: 12,
                  flexWrap: "wrap",
                  alignItems: "center",
                }}
              >
                <span>Compare with saved models:</span>
                {savedModels
                  .filter(
                    (m) =>
                      (m.history || []).length > 1 && m.name !== job.loadedName,
                  )
                  .map((m) => (
                    <label
                      key={m.name}
                      style={{ display: "flex", gap: 4, alignItems: "center" }}
                    >
                      <input
                        type="checkbox"
                        checked={compare.includes(m.name)}
                        onChange={(e) =>
                          setCompare((c) =>
                            e.target.checked
                              ? [...c, m.name]
                              : c.filter((n) => n !== m.name),
                          )
                        }
                      />
                      {m.name} ({modelLabel(m.kind)})
                    </label>
                  ))}
              </div>
            )}
          </div>

          {loading && (
            <p style={styles.note}>
              Loading... the first time can take up to 30 seconds.
            </p>
          )}
          {error && <p style={{ ...styles.note, color: "#b91c1c" }}>{error}</p>}

          {preview && !loading && (
            <>
              <p style={styles.note}>
                {preview.totalPlanes} painted planes found. Images are shrunk{" "}
                {preview.downscale}×. The
                {model === "mlp"
                  ? `network reads one ${preview.patchSize} × ${preview.patchSize} patch at a time and decides whether its center pixel is painted. Green boxes are painted samples, cyan are not painted (true size).`
                  : `${modelLabel(model)} looks at whole planes. During training it sees random 128 × 128 crops that are flipped and rotated.`}
              </p>
              {preview.planes.length === 0 && (
                <p style={styles.note}>
                  No painted planes yet. Paint on a few planes or load a mask,
                  then open this again.
                </p>
              )}
              {preview.planes.map((plane, i) => (
                <PlaneRow
                  key={`${plane.filename}-${plane.plane}-${i}`}
                  plane={plane}
                  patchSize={preview.patchSize}
                  showMask={showMask}
                  showBoxes={showBoxes}
                  guessAsMask={guessAsMask}
                  showPatches={model === "mlp"}
                />
              ))}

              {((preview.validation && preview.validation.count > 0) ||
                (preview.predictions && preview.predictions.length > 0)) && (
                <>
                  <h3
                    style={{
                      ...styles.title,
                      margin: "24px 0 4px",
                      borderTop: "2px solid #cbd5e1",
                      paddingTop: 16,
                    }}
                  >
                    Predictions
                  </h3>
                  <p style={styles.note}>
                    {preview.validation && preview.validation.count > 0 && (
                      <>
                        Validation planes were painted but never trained on.
                        Average Dice over all {preview.validation.count} of
                        them: <b>{preview.validation.meanDice.toFixed(3)}</b>
                        {preview.validation.rows.length <
                          preview.validation.count &&
                          ` (showing ${preview.validation.rows.length}, evenly spaced through the stack)`}
                        .{" "}
                      </>
                    )}
                    Never-painted planes have nothing to compare with, so they
                    have no Dice. Green: your painting. Coloured: the
                    network&apos;s prediction.
                  </p>
                  <PredictionFigure
                    rows={[
                      ...(preview.validation ? preview.validation.rows : []),
                      ...(preview.predictions || []),
                    ]}
                    model={{
                      name:
                        job.loadedName || figureModelName(job.config, model),
                      color:
                        MODEL_COLORS[
                          (job.config && job.config.model) || model
                        ] || "#534AB7",
                      weights: job.weights
                        ? weightsText(
                            job.weights.active,
                            job.weights.versions[job.weights.active],
                          )
                        : "final",
                    }}
                  />
                </>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
