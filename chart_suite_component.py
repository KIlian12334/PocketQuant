"""Self-contained browser workspace for interactive backtest inspection.

The component deliberately owns one bounded viewport.  Nothing is appended below
the price chart, so Streamlit never has to reconcile a tall iframe, a modal, and
several independently scrolling charts.
"""

from __future__ import annotations

import json
import re


def build_chart_suite_html(payload: dict, component_key: str) -> str:
    """Return the isolated Lightweight Charts workspace HTML."""

    safe_key = re.sub(r"[^A-Za-z0-9_-]", "_", str(component_key))
    payload_json = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return (
        _CHART_SUITE_TEMPLATE.replace("__COMPONENT_KEY__", safe_key)
        .replace("__PAYLOAD_JSON__", payload_json)
    )


_CHART_SUITE_TEMPLATE = r"""
<div id="suite-__COMPONENT_KEY__" class="pq-suite" tabindex="0">
  <header class="suite-command-bar">
    <div class="suite-identity">
      <div class="suite-title"></div>
      <div class="suite-subtitle">Backtest chart workspace</div>
    </div>

    <div class="command-strip" aria-label="Chart navigation">
      <div class="command-group">
        <button type="button" data-nav="recent" title="Return to the latest 180 candles">Home</button>
        <button type="button" data-nav="all" title="Fit the complete dataset">Fit all</button>
        <button type="button" data-nav="zoom-out" title="Zoom out">-</button>
        <button type="button" data-nav="zoom-in" title="Zoom in">+</button>
        <button type="button" data-nav="prev-trade" title="Previous closed trade">&lt; Trade</button>
        <button type="button" data-nav="next-trade" title="Next closed trade">Trade &gt;</button>
      </div>
      <div class="command-divider" aria-hidden="true"></div>
      <div class="command-group drawing-group" aria-label="Drawing tools">
        <button type="button" data-tool="pan" class="active" title="Drag the chart to pan">Pan</button>
        <button type="button" data-tool="select" title="Select or move a drawing">Select</button>
        <button type="button" data-tool="hline" title="Draw a horizontal price level">Level</button>
        <button type="button" data-tool="trend" title="Draw a trend line">Line</button>
        <button type="button" data-tool="rect" title="Draw a price/time box">Box</button>
        <button type="button" data-action="undo" title="Undo the latest drawing">Undo</button>
        <button type="button" data-action="delete" title="Delete the selected drawing">Delete</button>
        <button type="button" data-action="clear" title="Delete every drawing">Clear</button>
      </div>
    </div>

    <div class="layout-actions">
      <button type="button" data-action="toggle-indicators" class="active" aria-pressed="true">Indicators</button>
      <button type="button" data-action="toggle-inspector" aria-pressed="true">Details</button>
    </div>
  </header>

  <div class="suite-workspace">
    <main class="chart-column">
      <section class="price-stage" aria-label="Price chart">
        <div id="main-chart-__COMPONENT_KEY__" class="main-chart"></div>
        <canvas id="trade-layer-__COMPONENT_KEY__" class="trade-layer"></canvas>
        <canvas id="draw-layer-__COMPONENT_KEY__" class="draw-layer"></canvas>
        <div id="ohlc-legend-__COMPONENT_KEY__" class="ohlc-legend"></div>
        <div id="empty-state-__COMPONENT_KEY__" class="chart-empty" hidden>No candle data is available.</div>
      </section>

      <section id="indicator-dock-__COMPONENT_KEY__" class="indicator-dock" aria-label="Indicator dock">
        <div id="dock-resizer-__COMPONENT_KEY__" class="dock-resizer" title="Drag to resize indicators"></div>
        <div class="indicator-toolbar">
          <strong>Indicators</strong>
          <div id="indicator-tabs-__COMPONENT_KEY__" class="indicator-tabs"></div>
          <button type="button" data-action="close-indicators" class="icon-button" title="Hide indicators">x</button>
        </div>
        <div id="indicator-stage-__COMPONENT_KEY__" class="indicator-stage"></div>
      </section>
    </main>

    <aside id="inspector-__COMPONENT_KEY__" class="suite-inspector" aria-label="Chart details">
      <div class="inspector-header">
        <div class="inspector-tabs" role="tablist">
          <button type="button" data-inspector-tab="trades" class="active">Trades</button>
          <button type="button" data-inspector-tab="series">Series</button>
        </div>
        <button type="button" data-action="close-inspector" class="icon-button" title="Close details">x</button>
      </div>
      <div class="inspector-content">
        <section data-inspector-panel="trades" class="inspector-panel active">
          <div id="trade-summary-__COMPONENT_KEY__"></div>
          <label class="switch-row">
            <input id="lifeline-toggle-__COMPONENT_KEY__" type="checkbox" checked>
            <span>Show active trade lines</span>
          </label>
          <div id="active-trade-__COMPONENT_KEY__" class="active-trade"></div>
          <div id="trade-list-__COMPONENT_KEY__" class="trade-list"></div>
        </section>
        <section data-inspector-panel="series" class="inspector-panel">
          <div class="inspector-section-title">Price overlays</div>
          <div id="overlay-controls-__COMPONENT_KEY__" class="series-controls"></div>
          <div class="inspector-section-title">Indicator panels</div>
          <div id="indicator-controls-__COMPONENT_KEY__" class="panel-controls"></div>
        </section>
      </div>
    </aside>
  </div>

  <footer class="suite-status-bar">
    <span id="interaction-status-__COMPONENT_KEY__">Drag to pan. Wheel or pinch to zoom.</span>
    <span id="range-status-__COMPONENT_KEY__"></span>
  </footer>
</div>

<script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
<script>
(() => {
  "use strict";

  const payload = __PAYLOAD_JSON__;
  const root = document.getElementById("suite-__COMPONENT_KEY__");
  const mainEl = document.getElementById("main-chart-__COMPONENT_KEY__");
  const priceStage = root.querySelector(".price-stage");
  const tradeCanvas = document.getElementById("trade-layer-__COMPONENT_KEY__");
  const drawCanvas = document.getElementById("draw-layer-__COMPONENT_KEY__");
  const indicatorDock = document.getElementById("indicator-dock-__COMPONENT_KEY__");
  const indicatorStage = document.getElementById("indicator-stage-__COMPONENT_KEY__");
  const indicatorTabs = document.getElementById("indicator-tabs-__COMPONENT_KEY__");
  const indicatorControls = document.getElementById("indicator-controls-__COMPONENT_KEY__");
  const inspector = document.getElementById("inspector-__COMPONENT_KEY__");
  const activeTradeEl = document.getElementById("active-trade-__COMPONENT_KEY__");
  const tradeListEl = document.getElementById("trade-list-__COMPONENT_KEY__");
  const rangeStatus = document.getElementById("range-status-__COMPONENT_KEY__");
  const interactionStatus = document.getElementById("interaction-status-__COMPONENT_KEY__");
  const candlesData = payload.candles || [];
  const trades = payload.trades || [];

  root.querySelector(".suite-title").textContent = `${payload.strategyId} | ${payload.priceName}`;
  root.classList.toggle("inspector-open", window.innerWidth >= 980);
  root.querySelector('[data-action="toggle-inspector"]').setAttribute(
    "aria-pressed",
    String(root.classList.contains("inspector-open"))
  );

  const chart = LightweightCharts.createChart(mainEl, {
    width: Math.max(320, mainEl.clientWidth),
    height: Math.max(260, mainEl.clientHeight),
    layout: { background: { color: "#ffffff" }, textColor: "#334155", fontFamily: "Inter, system-ui, sans-serif" },
    grid: { vertLines: { color: "#eef2f6" }, horzLines: { color: "#eef2f6" } },
    rightPriceScale: { borderColor: "#dbe2ea", autoScale: true, minimumWidth: 68 },
    timeScale: {
      timeVisible: true,
      secondsVisible: false,
      borderColor: "#dbe2ea",
      rightOffset: 0,
      barSpacing: 8,
      minBarSpacing: 0.65,
      fixLeftEdge: true,
      fixRightEdge: true,
      lockVisibleTimeRangeOnResize: true,
      rightBarStaysOnScroll: true
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
      vertLine: { color: "#94a3b8", width: 1, style: LightweightCharts.LineStyle.Dashed, labelBackgroundColor: "#334155" },
      horzLine: { color: "#94a3b8", width: 1, style: LightweightCharts.LineStyle.Dashed, labelBackgroundColor: "#334155" }
    },
    handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false },
    handleScale: { axisPressedMouseMove: true, mouseWheel: true, pinch: true },
    kineticScroll: { mouse: true, touch: true }
  });

  const candles = chart.addCandlestickSeries({
    upColor: "#16a34a",
    downColor: "#dc2626",
    borderUpColor: "#16a34a",
    borderDownColor: "#dc2626",
    wickUpColor: "#16a34a",
    wickDownColor: "#dc2626",
    priceLineColor: "#64748b"
  });
  candles.setData(candlesData);
  candles.setMarkers(payload.markers || []);
  document.getElementById("empty-state-__COMPONENT_KEY__").hidden = candlesData.length > 0;

  const overlaySeries = [];
  const overlayControls = document.getElementById("overlay-controls-__COMPONENT_KEY__");
  (payload.priceOverlays || []).forEach((item, index) => {
    const visible = index < 4;
    const series = chart.addLineSeries({
      color: item.color,
      lineWidth: 2,
      visible,
      lastValueVisible: false,
      priceLineVisible: false
    });
    series.setData(item.data || []);
    overlaySeries.push(series);

    const label = document.createElement("label");
    label.className = "series-row";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = visible;
    const swatch = document.createElement("span");
    swatch.className = "series-swatch";
    swatch.style.backgroundColor = item.color;
    const name = document.createElement("span");
    name.textContent = item.name;
    label.append(input, swatch, name);
    input.addEventListener("change", () => series.applyOptions({ visible: input.checked }));
    overlayControls.appendChild(label);
  });
  if (!(payload.priceOverlays || []).length) {
    overlayControls.textContent = "No price overlays are used by this strategy.";
    overlayControls.classList.add("empty-copy");
  }

  const panelDefinitions = new Map();
  (payload.indicators || []).forEach((item) => {
    const key = item.panel || item.name || "Indicator";
    if (!panelDefinitions.has(key)) panelDefinitions.set(key, []);
    panelDefinitions.get(key).push(item);
  });
  const indicatorCharts = new Map();
  let activePanelKey = panelDefinitions.size ? panelDefinitions.keys().next().value : null;

  function prettyPanelName(value) {
    return String(value)
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());
  }

  function alignIndicatorData(data) {
    const valuesByTime = new Map((data || []).map((point) => [point.time, point.value]));
    return candlesData.map((bar) => valuesByTime.has(bar.time)
      ? { time: bar.time, value: valuesByTime.get(bar.time) }
      : { time: bar.time });
  }

  function createPanelControl(panelKey, index) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `indicator-tab${index === 0 ? " active" : ""}`;
    button.dataset.panel = panelKey;
    button.textContent = prettyPanelName(panelKey);
    button.title = `Show ${prettyPanelName(panelKey)}`;
    button.addEventListener("click", () => activateIndicatorPanel(panelKey));
    indicatorTabs.appendChild(button);

    const sideButton = document.createElement("button");
    sideButton.type = "button";
    sideButton.className = `panel-button${index === 0 ? " active" : ""}`;
    sideButton.dataset.panel = panelKey;
    sideButton.textContent = prettyPanelName(panelKey);
    sideButton.addEventListener("click", () => {
      setIndicatorsVisible(true);
      activateIndicatorPanel(panelKey);
    });
    indicatorControls.appendChild(sideButton);
  }

  Array.from(panelDefinitions.keys()).forEach(createPanelControl);
  if (!panelDefinitions.size) {
    root.classList.add("indicators-closed");
    root.querySelector('[data-action="toggle-indicators"]').classList.remove("active");
    root.querySelector('[data-action="toggle-indicators"]').setAttribute("aria-pressed", "false");
    indicatorControls.textContent = "No separate indicator panels are used by this strategy.";
    indicatorControls.classList.add("empty-copy");
  }

  function ensureIndicatorChart(panelKey) {
    if (!panelKey || !panelDefinitions.has(panelKey)) return null;
    if (indicatorCharts.has(panelKey)) return indicatorCharts.get(panelKey);

    const panelEl = document.createElement("div");
    panelEl.className = "indicator-chart";
    panelEl.dataset.panel = panelKey;
    indicatorStage.appendChild(panelEl);
    const panelChart = LightweightCharts.createChart(panelEl, {
      width: Math.max(260, indicatorStage.clientWidth),
      height: Math.max(90, indicatorStage.clientHeight),
      layout: { background: { color: "#ffffff" }, textColor: "#64748b", fontFamily: "Inter, system-ui, sans-serif" },
      grid: { vertLines: { color: "#f3f5f8" }, horzLines: { color: "#f3f5f8" } },
      rightPriceScale: { borderColor: "#e2e8f0", minimumWidth: 68 },
      timeScale: { visible: false, fixLeftEdge: true, fixRightEdge: true },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
      handleScroll: false,
      handleScale: false
    });
    panelDefinitions.get(panelKey).forEach((item) => {
      const line = panelChart.addLineSeries({
        color: item.color,
        lineWidth: 2,
        title: item.name,
        lastValueVisible: true,
        priceLineVisible: false
      });
      line.setData(alignIndicatorData(item.data));
    });
    const record = { element: panelEl, chart: panelChart };
    indicatorCharts.set(panelKey, record);
    return record;
  }

  function activateIndicatorPanel(panelKey) {
    if (!panelDefinitions.has(panelKey)) return;
    activePanelKey = panelKey;
    indicatorTabs.querySelectorAll("button").forEach((button) => button.classList.toggle("active", button.dataset.panel === panelKey));
    indicatorControls.querySelectorAll("button").forEach((button) => button.classList.toggle("active", button.dataset.panel === panelKey));
    indicatorCharts.forEach((record, key) => record.element.classList.toggle("active", key === panelKey));
    const record = ensureIndicatorChart(panelKey);
    record.element.classList.add("active");
    requestAnimationFrame(() => {
      resizeCharts();
      syncIndicatorRange(chart.timeScale().getVisibleLogicalRange());
    });
  }

  if (activePanelKey) activateIndicatorPanel(activePanelKey);

  let activeTradeIndex = -1;
  let tradeLinesVisible = true;
  const wins = trades.filter((trade) => trade.winner).length;
  const losses = trades.length - wins;
  const tradeSummary = document.getElementById("trade-summary-__COMPONENT_KEY__");
  const totals = document.createElement("div");
  totals.className = "trade-totals";
  totals.innerHTML = `<span class="win-dot"></span>${wins} wins <span class="loss-dot"></span>${losses} losses`;
  const help = document.createElement("p");
  help.className = "trade-help";
  help.textContent = "Black markers open positions. Green or red markers close them. Thin colored lines show when each trade was active.";
  tradeSummary.append(totals, help);

  function renderActiveTrade() {
    activeTradeEl.replaceChildren();
    if (!trades.length) {
      activeTradeEl.textContent = "No closed trades are visible in this dataset.";
      return;
    }
    if (activeTradeIndex < 0) {
      activeTradeEl.textContent = "Use the trade controls or select a trade below.";
      return;
    }
    const trade = trades[activeTradeIndex];
    const result = document.createElement("strong");
    result.style.color = trade.color;
    result.textContent = `${trade.direction === "short" ? "SHORT" : "LONG"} · ${trade.winner ? "WIN" : "LOSS"} #${trade.id}`;
    const metrics = document.createElement("span");
    metrics.textContent = `${trade.pnlPct >= 0 ? "+" : ""}${Number(trade.pnlPct).toFixed(2)}% | ${trade.bars} bars`;
    const reason = document.createElement("small");
    reason.textContent = trade.exitReason || "Closed";
    activeTradeEl.append(result, metrics, reason);
  }
  renderActiveTrade();

  function renderTradeList() {
    tradeListEl.replaceChildren();
    if (!trades.length) return;
    const title = document.createElement("div");
    title.className = "inspector-section-title";
    title.textContent = trades.length > 200 ? "Latest 200 trades" : "All trades";
    tradeListEl.appendChild(title);
    const first = Math.max(0, trades.length - 200);
    for (let index = trades.length - 1; index >= first; index -= 1) {
      const trade = trades[index];
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.tradeIndex = String(index);
      button.innerHTML = `<span class="trade-dot" style="background:${trade.color}"></span><span>${trade.direction === "short" ? "S" : "L"} #${trade.id}</span><strong>${trade.pnlPct >= 0 ? "+" : ""}${Number(trade.pnlPct).toFixed(2)}%</strong>`;
      button.addEventListener("click", () => showTrade(index));
      tradeListEl.appendChild(button);
    }
  }
  renderTradeList();

  const candleCount = candlesData.length;
  const minVisibleBars = Math.min(12, Math.max(1, candleCount));
  let applyingRange = false;

  function clampRange(range) {
    if (!range || candleCount <= 0) return range;
    let width = Math.max(minVisibleBars, Math.min(candleCount, range.to - range.from));
    let from = range.from;
    let to = from + width;
    const left = -0.5;
    const right = candleCount - 0.5;
    if (from < left) { from = left; to = from + width; }
    if (to > right) { to = right; from = to - width; }
    return { from, to };
  }

  function rangesDiffer(a, b) {
    return !a || !b || Math.abs(a.from - b.from) > 0.02 || Math.abs(a.to - b.to) > 0.02;
  }

  function setLogicalRange(range) {
    if (!range || !candleCount) return;
    chart.timeScale().setVisibleLogicalRange(clampRange(range));
  }

  function findCandleIndex(time) {
    let low = 0;
    let high = candleCount - 1;
    while (low <= high) {
      const middle = (low + high) >> 1;
      const value = candlesData[middle].time;
      if (value < time) low = middle + 1;
      else if (value > time) high = middle - 1;
      else return middle;
    }
    return Math.min(Math.max(low, 0), Math.max(0, candleCount - 1));
  }

  function showRecent() {
    const visible = Math.min(180, candleCount);
    setLogicalRange({ from: Math.max(-0.5, candleCount - visible - 0.5), to: candleCount - 0.5 });
    activeTradeIndex = -1;
    renderActiveTrade();
    updateTradeSelection();
    candles.priceScale().applyOptions({ autoScale: true });
  }

  function showTrade(index) {
    if (!trades.length || !candleCount) {
      renderActiveTrade();
      return;
    }
    activeTradeIndex = (index + trades.length) % trades.length;
    const trade = trades[activeTradeIndex];
    const entryIndex = findCandleIndex(trade.entryTime);
    const exitIndex = findCandleIndex(trade.exitTime);
    const span = Math.max(1, exitIndex - entryIndex);
    const padding = Math.max(12, Math.round(span * 0.35));
    setLogicalRange({ from: entryIndex - padding - 0.5, to: exitIndex + padding + 0.5 });
    candles.priceScale().applyOptions({ autoScale: true });
    renderActiveTrade();
    updateTradeSelection();
    scheduleLayers();
  }

  function updateTradeSelection() {
    tradeListEl.querySelectorAll("button[data-trade-index]").forEach((button) => {
      button.classList.toggle("active", Number(button.dataset.tradeIndex) === activeTradeIndex);
    });
  }

  function zoomBy(factor) {
    const range = chart.timeScale().getVisibleLogicalRange();
    if (!range) return;
    const center = (range.from + range.to) / 2;
    const half = Math.max(minVisibleBars / 2, (range.to - range.from) * factor / 2);
    setLogicalRange({ from: center - half, to: center + half });
  }

  root.querySelectorAll("[data-nav]").forEach((button) => {
    button.addEventListener("click", () => {
      const action = button.dataset.nav;
      if (action === "recent") showRecent();
      if (action === "all") {
        chart.timeScale().fitContent();
        candles.priceScale().applyOptions({ autoScale: true });
        activeTradeIndex = -1;
        renderActiveTrade();
        updateTradeSelection();
      }
      if (action === "zoom-in") zoomBy(0.7);
      if (action === "zoom-out") zoomBy(1.45);
      if (action === "prev-trade") showTrade(activeTradeIndex <= 0 ? trades.length - 1 : activeTradeIndex - 1);
      if (action === "next-trade") showTrade(activeTradeIndex + 1);
      root.focus({ preventScroll: true });
    });
  });

  document.getElementById("lifeline-toggle-__COMPONENT_KEY__").addEventListener("change", (event) => {
    tradeLinesVisible = event.target.checked;
    scheduleLayers();
  });

  function setIndicatorsVisible(visible) {
    const hasPanels = panelDefinitions.size > 0;
    root.classList.toggle("indicators-closed", !visible || !hasPanels);
    const button = root.querySelector('[data-action="toggle-indicators"]');
    button.classList.toggle("active", visible && hasPanels);
    button.setAttribute("aria-pressed", String(visible && hasPanels));
    requestAnimationFrame(resizeCharts);
  }

  function setInspectorVisible(visible) {
    root.classList.toggle("inspector-open", visible);
    const button = root.querySelector('[data-action="toggle-inspector"]');
    button.classList.toggle("active", visible);
    button.setAttribute("aria-pressed", String(visible));
    requestAnimationFrame(resizeCharts);
  }

  root.querySelector('[data-action="toggle-indicators"]').addEventListener("click", () => {
    setIndicatorsVisible(root.classList.contains("indicators-closed"));
  });
  root.querySelector('[data-action="close-indicators"]').addEventListener("click", () => setIndicatorsVisible(false));
  root.querySelector('[data-action="toggle-inspector"]').addEventListener("click", () => setInspectorVisible(!root.classList.contains("inspector-open")));
  root.querySelector('[data-action="close-inspector"]').addEventListener("click", () => setInspectorVisible(false));

  root.querySelectorAll("[data-inspector-tab]").forEach((button) => {
    button.addEventListener("click", () => {
      const target = button.dataset.inspectorTab;
      root.querySelectorAll("[data-inspector-tab]").forEach((item) => item.classList.toggle("active", item === button));
      root.querySelectorAll("[data-inspector-panel]").forEach((panel) => panel.classList.toggle("active", panel.dataset.inspectorPanel === target));
    });
  });

  let layerWidth = 0;
  let layerHeight = 0;
  let layersScheduled = false;

  function sizeCanvas(canvas) {
    const width = Math.max(1, Math.round(priceStage.clientWidth));
    const height = Math.max(1, Math.round(priceStage.clientHeight));
    const ratio = Math.max(1, Math.min(2, window.devicePixelRatio || 1));
    if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    }
    const context = canvas.getContext("2d");
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    return context;
  }

  function scheduleLayers() {
    if (layersScheduled) return;
    layersScheduled = true;
    requestAnimationFrame(() => {
      layersScheduled = false;
      drawTradeLayer();
      drawDrawingLayer();
    });
  }

  function drawTradeLayer() {
    const context = sizeCanvas(tradeCanvas);
    context.clearRect(0, 0, layerWidth, layerHeight);
    if (!tradeLinesVisible) return;
    trades.forEach((trade, index) => {
      const x1 = chart.timeScale().timeToCoordinate(trade.entryTime);
      const x2 = chart.timeScale().timeToCoordinate(trade.exitTime);
      if (x1 == null || x2 == null || Math.max(x1, x2) < 0 || Math.min(x1, x2) > layerWidth) return;
      const y1 = candles.priceToCoordinate(trade.entryPrice);
      const y2 = candles.priceToCoordinate(trade.exitPrice);
      if (y1 == null || y2 == null) return;
      context.save();
      context.strokeStyle = trade.color;
      context.globalAlpha = index === activeTradeIndex ? 0.95 : 0.58;
      context.lineWidth = index === activeTradeIndex ? 2.2 : 1.15;
      context.beginPath();
      context.moveTo(x1, y1);
      context.lineTo(x2, y2);
      context.stroke();
      context.restore();
    });
  }

  const drawings = [];
  let currentTool = "pan";
  let selectedDrawing = -1;
  let hoveredDrawing = -1;
  let draftDrawing = null;
  let dragState = null;

  function anchorFromPoint(point) {
    const logical = chart.timeScale().coordinateToLogical(point.x);
    const price = candles.coordinateToPrice(point.y);
    if (logical == null || price == null || !Number.isFinite(logical) || !Number.isFinite(price)) return null;
    return { logical, price };
  }

  function pointFromAnchor(anchor) {
    if (!anchor) return null;
    const x = chart.timeScale().logicalToCoordinate(anchor.logical);
    const y = candles.priceToCoordinate(anchor.price);
    if (x == null || y == null) return null;
    return { x, y };
  }

  function projectedShape(shape) {
    if (shape.tool === "hline") {
      const y = candles.priceToCoordinate(shape.price);
      return y == null ? null : { tool: "hline", y };
    }
    const a = pointFromAnchor(shape.a);
    const b = pointFromAnchor(shape.b);
    return a && b ? { tool: shape.tool, x1: a.x, y1: a.y, x2: b.x, y2: b.y } : null;
  }

  function drawHandle(context, x, y) {
    context.save();
    context.fillStyle = "#ffffff";
    context.strokeStyle = "#0f172a";
    context.lineWidth = 1.5;
    context.beginPath();
    context.arc(x, y, 4.5, 0, Math.PI * 2);
    context.fill();
    context.stroke();
    context.restore();
  }

  function paintShape(context, shape, selected, hovered) {
    const projected = projectedShape(shape);
    if (!projected) return;
    context.save();
    context.strokeStyle = selected ? "#0f172a" : hovered ? "#0891b2" : "#2563eb";
    context.fillStyle = selected ? "rgba(15, 23, 42, 0.10)" : "rgba(37, 99, 235, 0.09)";
    context.lineWidth = selected ? 2.5 : 1.7;
    if (hovered && !selected) context.setLineDash([6, 4]);
    if (projected.tool === "hline") {
      context.beginPath();
      context.moveTo(0, projected.y);
      context.lineTo(layerWidth, projected.y);
      context.stroke();
      if (selected) drawHandle(context, layerWidth - 76, projected.y);
    } else if (projected.tool === "trend") {
      context.beginPath();
      context.moveTo(projected.x1, projected.y1);
      context.lineTo(projected.x2, projected.y2);
      context.stroke();
      if (selected) {
        drawHandle(context, projected.x1, projected.y1);
        drawHandle(context, projected.x2, projected.y2);
      }
    } else if (projected.tool === "rect") {
      const x = Math.min(projected.x1, projected.x2);
      const y = Math.min(projected.y1, projected.y2);
      const width = Math.abs(projected.x2 - projected.x1);
      const height = Math.abs(projected.y2 - projected.y1);
      context.fillRect(x, y, width, height);
      context.strokeRect(x, y, width, height);
      if (selected) {
        drawHandle(context, x, y);
        drawHandle(context, x + width, y + height);
      }
    }
    context.restore();
  }

  function drawDrawingLayer() {
    const context = sizeCanvas(drawCanvas);
    context.clearRect(0, 0, layerWidth, layerHeight);
    drawings.forEach((shape, index) => paintShape(context, shape, index === selectedDrawing, index === hoveredDrawing));
    if (draftDrawing) paintShape(context, draftDrawing, false, true);
  }

  function getCanvasPoint(event) {
    const bounds = drawCanvas.getBoundingClientRect();
    return { x: event.clientX - bounds.left, y: event.clientY - bounds.top };
  }

  function distanceToSegment(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    if (!dx && !dy) return Math.hypot(px - x1, py - y1);
    const ratio = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)));
    return Math.hypot(px - (x1 + ratio * dx), py - (y1 + ratio * dy));
  }

  function hitTest(point) {
    for (let index = drawings.length - 1; index >= 0; index -= 1) {
      const shape = projectedShape(drawings[index]);
      if (!shape) continue;
      if (shape.tool === "hline" && Math.abs(point.y - shape.y) < 8) return index;
      if (shape.tool === "trend" && distanceToSegment(point.x, point.y, shape.x1, shape.y1, shape.x2, shape.y2) < 8) return index;
      if (shape.tool === "rect") {
        const left = Math.min(shape.x1, shape.x2);
        const right = Math.max(shape.x1, shape.x2);
        const top = Math.min(shape.y1, shape.y2);
        const bottom = Math.max(shape.y1, shape.y2);
        const inside = point.x >= left && point.x <= right && point.y >= top && point.y <= bottom;
        const edgeDistance = Math.min(Math.abs(point.x - left), Math.abs(point.x - right), Math.abs(point.y - top), Math.abs(point.y - bottom));
        if (inside && edgeDistance <= 10) return index;
      }
    }
    return -1;
  }

  function translateDrawing(original, dx, dy) {
    if (original.tool === "hline") {
      const y = candles.priceToCoordinate(original.price);
      const price = y == null ? null : candles.coordinateToPrice(y + dy);
      return price == null ? original : { tool: "hline", price };
    }
    const moveAnchor = (anchor) => {
      const point = pointFromAnchor(anchor);
      return point ? (anchorFromPoint({ x: point.x + dx, y: point.y + dy }) || anchor) : anchor;
    };
    return { tool: original.tool, a: moveAnchor(original.a), b: moveAnchor(original.b) };
  }

  function activateTool(tool) {
    currentTool = tool;
    draftDrawing = null;
    dragState = null;
    drawCanvas.style.pointerEvents = tool === "pan" ? "none" : "auto";
    drawCanvas.style.cursor = tool === "select" ? "default" : tool === "pan" ? "default" : "crosshair";
    root.querySelectorAll("[data-tool]").forEach((button) => button.classList.toggle("active", button.dataset.tool === tool));
    interactionStatus.textContent = tool === "pan"
      ? "Drag to pan. Wheel or pinch to zoom."
      : tool === "select"
        ? "Select a drawing to move or delete it."
        : `Draw ${tool === "hline" ? "a price level" : tool === "trend" ? "a trend line" : "a price/time box"}.`;
    scheduleLayers();
  }

  root.querySelectorAll("[data-tool]").forEach((button) => button.addEventListener("click", () => activateTool(button.dataset.tool)));
  root.querySelector('[data-action="undo"]').addEventListener("click", () => {
    drawings.pop();
    selectedDrawing = Math.min(selectedDrawing, drawings.length - 1);
    scheduleLayers();
  });
  root.querySelector('[data-action="delete"]').addEventListener("click", () => {
    if (selectedDrawing < 0) return;
    drawings.splice(selectedDrawing, 1);
    selectedDrawing = -1;
    hoveredDrawing = -1;
    scheduleLayers();
  });
  root.querySelector('[data-action="clear"]').addEventListener("click", () => {
    if (!drawings.length || !window.confirm("Delete all drawings on this chart?")) return;
    drawings.length = 0;
    selectedDrawing = -1;
    hoveredDrawing = -1;
    draftDrawing = null;
    scheduleLayers();
  });

  drawCanvas.addEventListener("pointerdown", (event) => {
    if (currentTool === "pan") return;
    const point = getCanvasPoint(event);
    drawCanvas.setPointerCapture(event.pointerId);
    if (currentTool === "select") {
      selectedDrawing = hitTest(point);
      if (selectedDrawing >= 0) {
        dragState = { type: "move", start: point, original: structuredClone(drawings[selectedDrawing]) };
        drawCanvas.style.cursor = "grabbing";
      }
      scheduleLayers();
      return;
    }
    const anchor = anchorFromPoint(point);
    if (!anchor) return;
    draftDrawing = currentTool === "hline"
      ? { tool: "hline", price: anchor.price }
      : { tool: currentTool, a: anchor, b: anchor };
    dragState = { type: "draw", start: point };
    scheduleLayers();
  });

  drawCanvas.addEventListener("pointermove", (event) => {
    if (currentTool === "pan") return;
    const point = getCanvasPoint(event);
    if (dragState && dragState.type === "draw" && draftDrawing) {
      const anchor = anchorFromPoint(point);
      if (anchor) {
        if (draftDrawing.tool === "hline") draftDrawing.price = anchor.price;
        else draftDrawing.b = anchor;
      }
      scheduleLayers();
      return;
    }
    if (dragState && dragState.type === "move" && selectedDrawing >= 0) {
      drawings[selectedDrawing] = translateDrawing(
        dragState.original,
        point.x - dragState.start.x,
        point.y - dragState.start.y
      );
      scheduleLayers();
      return;
    }
    hoveredDrawing = currentTool === "select" ? hitTest(point) : -1;
    drawCanvas.style.cursor = currentTool === "select" && hoveredDrawing >= 0 ? "grab" : currentTool === "select" ? "default" : "crosshair";
    scheduleLayers();
  });

  function finishDrawing(event) {
    if (dragState && dragState.type === "draw" && draftDrawing) {
      let valid = draftDrawing.tool === "hline";
      if (!valid) {
        const start = pointFromAnchor(draftDrawing.a);
        const end = pointFromAnchor(draftDrawing.b);
        valid = Boolean(start && end && Math.hypot(end.x - start.x, end.y - start.y) > 8);
      }
      if (valid) {
        drawings.push(draftDrawing);
        selectedDrawing = drawings.length - 1;
        draftDrawing = null;
        dragState = null;
        activateTool("select");
        return;
      }
    }
    draftDrawing = null;
    dragState = null;
    if (event && drawCanvas.hasPointerCapture(event.pointerId)) drawCanvas.releasePointerCapture(event.pointerId);
    scheduleLayers();
  }
  drawCanvas.addEventListener("pointerup", finishDrawing);
  drawCanvas.addEventListener("pointercancel", finishDrawing);

  root.addEventListener("keydown", (event) => {
    if (event.target instanceof HTMLInputElement) return;
    if (event.key === "ArrowLeft") { event.preventDefault(); showTrade(activeTradeIndex <= 0 ? trades.length - 1 : activeTradeIndex - 1); }
    if (event.key === "ArrowRight") { event.preventDefault(); showTrade(activeTradeIndex + 1); }
    if (event.key.toLowerCase() === "r") showRecent();
    if ((event.key === "Delete" || event.key === "Backspace") && selectedDrawing >= 0) {
      event.preventDefault();
      drawings.splice(selectedDrawing, 1);
      selectedDrawing = -1;
      scheduleLayers();
    }
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      drawings.pop();
      selectedDrawing = Math.min(selectedDrawing, drawings.length - 1);
      scheduleLayers();
    }
  });

  const legend = document.getElementById("ohlc-legend-__COMPONENT_KEY__");
  function updateLegend(bar) {
    if (!bar) { legend.textContent = ""; return; }
    const digits = Math.abs(bar.close) >= 1000 ? 2 : Math.abs(bar.close) >= 1 ? 4 : 6;
    legend.innerHTML = `<span>O ${Number(bar.open).toFixed(digits)}</span><span>H ${Number(bar.high).toFixed(digits)}</span><span>L ${Number(bar.low).toFixed(digits)}</span><span>C ${Number(bar.close).toFixed(digits)}</span>`;
  }
  updateLegend(candlesData[candlesData.length - 1]);
  chart.subscribeCrosshairMove((parameter) => {
    const bar = parameter && parameter.seriesData ? parameter.seriesData.get(candles) : null;
    updateLegend(bar || candlesData[candlesData.length - 1]);
  });

  let syncScheduled = false;
  function syncIndicatorRange(range) {
    if (!range || !activePanelKey) return;
    const record = indicatorCharts.get(activePanelKey);
    if (record) record.chart.timeScale().setVisibleLogicalRange(range);
  }

  chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {
    if (!range || applyingRange) return;
    const clamped = clampRange(range);
    if (rangesDiffer(range, clamped)) {
      applyingRange = true;
      chart.timeScale().setVisibleLogicalRange(clamped);
      applyingRange = false;
      return;
    }
    if (!syncScheduled) {
      syncScheduled = true;
      requestAnimationFrame(() => {
        syncScheduled = false;
        syncIndicatorRange(clamped);
        const visibleBars = Math.max(1, Math.round(clamped.to - clamped.from));
        rangeStatus.textContent = `${visibleBars.toLocaleString()} of ${candleCount.toLocaleString()} candles`;
        scheduleLayers();
      });
    }
  });

  function resizeCharts() {
    layerWidth = Math.max(1, Math.round(priceStage.clientWidth));
    layerHeight = Math.max(1, Math.round(priceStage.clientHeight));
    chart.applyOptions({ width: layerWidth, height: layerHeight });
    const record = activePanelKey ? indicatorCharts.get(activePanelKey) : null;
    if (record && !root.classList.contains("indicators-closed")) {
      record.chart.applyOptions({
        width: Math.max(1, Math.round(indicatorStage.clientWidth)),
        height: Math.max(1, Math.round(indicatorStage.clientHeight))
      });
      syncIndicatorRange(chart.timeScale().getVisibleLogicalRange());
    }
    scheduleLayers();
  }

  const resizeObserver = new ResizeObserver(resizeCharts);
  resizeObserver.observe(priceStage);
  resizeObserver.observe(indicatorStage);

  const dockResizer = document.getElementById("dock-resizer-__COMPONENT_KEY__");
  let dockDrag = null;
  dockResizer.addEventListener("pointerdown", (event) => {
    dockDrag = { startY: event.clientY, startHeight: indicatorDock.getBoundingClientRect().height };
    dockResizer.setPointerCapture(event.pointerId);
    root.classList.add("resizing-dock");
  });
  dockResizer.addEventListener("pointermove", (event) => {
    if (!dockDrag) return;
    const maximum = Math.max(150, root.clientHeight * 0.45);
    const next = Math.max(118, Math.min(maximum, dockDrag.startHeight + dockDrag.startY - event.clientY));
    root.style.setProperty("--indicator-height", `${next}px`);
  });
  const finishDockResize = (event) => {
    dockDrag = null;
    root.classList.remove("resizing-dock");
    if (dockResizer.hasPointerCapture(event.pointerId)) dockResizer.releasePointerCapture(event.pointerId);
  };
  dockResizer.addEventListener("pointerup", finishDockResize);
  dockResizer.addEventListener("pointercancel", finishDockResize);

  mainEl.addEventListener("dblclick", () => {
    candles.priceScale().applyOptions({ autoScale: true });
    scheduleLayers();
  });
  mainEl.addEventListener("mousemove", scheduleLayers, { passive: true });
  mainEl.addEventListener("wheel", scheduleLayers, { passive: true });

  showRecent();
  resizeCharts();
  activateTool("pan");
})();
</script>

<style>
:root {
  color-scheme: light;
}
* {
  box-sizing: border-box;
}
html, body {
  width: 100%;
  height: 100%;
  margin: 0;
  overflow: hidden;
  background: #f6f7f9;
}
button, input {
  font: inherit;
}
.pq-suite {
  --indicator-height: 178px;
  width: 100%;
  height: 700px;
  display: grid;
  grid-template-rows: auto minmax(0, 1fr) 27px;
  overflow: hidden;
  border: 1px solid #d8e0e8;
  border-radius: 12px;
  background: #ffffff;
  color: #24384c;
  font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
  outline: none;
}
.suite-command-bar {
  min-width: 0;
  display: grid;
  grid-template-columns: minmax(145px, auto) minmax(0, 1fr) auto;
  align-items: center;
  gap: 10px;
  padding: 8px 10px;
  border-bottom: 1px solid #e2e8f0;
  background: rgba(255, 255, 255, 0.98);
}
.suite-identity {
  min-width: 0;
}
.suite-title {
  max-width: 260px;
  overflow: hidden;
  color: #172b3e;
  font-size: 13px;
  font-weight: 800;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.suite-subtitle {
  margin-top: 1px;
  color: #748393;
  font-size: 10px;
}
.command-strip {
  min-width: 0;
  display: flex;
  align-items: center;
  gap: 7px;
  overflow-x: auto;
  overscroll-behavior-x: contain;
  scrollbar-width: none;
}
.command-strip::-webkit-scrollbar {
  display: none;
}
.command-group, .layout-actions {
  display: flex;
  flex: 0 0 auto;
  align-items: center;
  gap: 4px;
}
.command-divider {
  width: 1px;
  height: 22px;
  flex: 0 0 1px;
  background: #e2e8f0;
}
.suite-command-bar button, .indicator-toolbar button, .inspector-header button {
  min-height: 29px;
  border: 1px solid #d7dfe8;
  border-radius: 7px;
  background: #ffffff;
  color: #33475a;
  padding: 4px 8px;
  font-size: 11px;
  font-weight: 750;
  line-height: 1;
  white-space: nowrap;
  cursor: pointer;
  transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
}
.suite-command-bar button:hover, .indicator-toolbar button:hover, .inspector-header button:hover {
  border-color: #9aabba;
  background: #f5f7fa;
}
.suite-command-bar button.active, .indicator-toolbar button.active, .inspector-header button.active {
  border-color: #33475a;
  background: #33475a;
  color: #ffffff;
}
.suite-workspace {
  position: relative;
  min-width: 0;
  min-height: 0;
  display: grid;
  grid-template-columns: minmax(0, 1fr) 0;
  overflow: hidden;
  background: #ffffff;
}
.pq-suite.inspector-open .suite-workspace {
  grid-template-columns: minmax(0, 1fr) 272px;
}
.chart-column {
  min-width: 0;
  min-height: 0;
  display: grid;
  grid-template-rows: minmax(220px, 1fr) var(--indicator-height);
  overflow: hidden;
}
.pq-suite.indicators-closed .chart-column {
  grid-template-rows: minmax(220px, 1fr) 0;
}
.price-stage {
  position: relative;
  min-width: 0;
  min-height: 0;
  overflow: hidden;
  background: #ffffff;
}
.main-chart, .trade-layer, .draw-layer {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
.main-chart {
  z-index: 1;
}
.trade-layer {
  z-index: 2;
  pointer-events: none;
}
.draw-layer {
  z-index: 3;
  pointer-events: none;
}
.ohlc-legend {
  position: absolute;
  z-index: 4;
  top: 8px;
  left: 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  padding: 4px 7px;
  border: 1px solid rgba(216, 224, 232, 0.85);
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.88);
  color: #52667a;
  font-size: 10px;
  font-variant-numeric: tabular-nums;
  pointer-events: none;
  backdrop-filter: blur(4px);
}
.chart-empty {
  position: absolute;
  z-index: 5;
  inset: 0;
  display: grid;
  place-items: center;
  color: #64748b;
  font-size: 13px;
  pointer-events: none;
}
.chart-empty[hidden] {
  display: none;
}
.indicator-dock {
  position: relative;
  min-width: 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  border-top: 1px solid #dbe2ea;
  background: #ffffff;
}
.pq-suite.indicators-closed .indicator-dock {
  visibility: hidden;
}
.dock-resizer {
  position: absolute;
  z-index: 8;
  top: -4px;
  left: 0;
  right: 0;
  height: 9px;
  cursor: ns-resize;
}
.dock-resizer::after {
  content: "";
  position: absolute;
  top: 3px;
  left: 50%;
  width: 34px;
  height: 2px;
  border-radius: 2px;
  background: #aab6c3;
  transform: translateX(-50%);
}
.resizing-dock {
  cursor: ns-resize;
  user-select: none;
}
.indicator-toolbar {
  min-height: 36px;
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 5px 8px 4px 10px;
  border-bottom: 1px solid #eef2f6;
}
.indicator-toolbar strong {
  flex: 0 0 auto;
  font-size: 11px;
}
.indicator-tabs {
  min-width: 0;
  display: flex;
  flex: 1 1 auto;
  gap: 4px;
  overflow-x: auto;
  scrollbar-width: none;
}
.indicator-tabs::-webkit-scrollbar {
  display: none;
}
.indicator-tab {
  min-height: 25px !important;
  padding: 3px 7px !important;
  font-size: 10px !important;
}
.icon-button {
  width: 27px;
  min-width: 27px;
  padding: 0 !important;
  color: #64748b !important;
}
.indicator-stage {
  position: relative;
  min-width: 0;
  min-height: 0;
  flex: 1 1 auto;
  overflow: hidden;
}
.indicator-chart {
  position: absolute;
  inset: 0;
  display: none;
}
.indicator-chart.active {
  display: block;
}
.suite-inspector {
  min-width: 0;
  min-height: 0;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  border-left: 1px solid #dbe2ea;
  background: #f8fafc;
  opacity: 0;
  pointer-events: none;
}
.pq-suite.inspector-open .suite-inspector {
  opacity: 1;
  pointer-events: auto;
}
.inspector-header {
  min-height: 43px;
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 6px 7px;
  border-bottom: 1px solid #e2e8f0;
  background: #ffffff;
}
.inspector-tabs {
  display: grid;
  grid-template-columns: 1fr 1fr;
  flex: 1;
  gap: 4px;
}
.inspector-content {
  min-height: 0;
  flex: 1;
  overflow-y: auto;
  overscroll-behavior: contain;
  scrollbar-gutter: stable;
}
.inspector-panel {
  display: none;
  padding: 10px;
}
.inspector-panel.active {
  display: block;
}
.trade-totals {
  display: flex;
  align-items: center;
  gap: 6px;
  color: #263b4f;
  font-size: 12px;
  font-weight: 800;
}
.win-dot, .loss-dot, .trade-dot {
  width: 8px;
  height: 8px;
  display: inline-block;
  flex: 0 0 8px;
  border-radius: 50%;
}
.win-dot { background: #15803d; }
.loss-dot { margin-left: 6px; background: #dc2626; }
.trade-help {
  margin: 8px 0 10px;
  color: #65778a;
  font-size: 11px;
  line-height: 1.45;
}
.switch-row, .series-row {
  display: flex;
  align-items: center;
  gap: 7px;
  color: #3d5368;
  font-size: 11px;
  cursor: pointer;
}
.switch-row {
  padding: 8px 0;
  border-top: 1px solid #e5eaf0;
}
.active-trade {
  display: grid;
  gap: 3px;
  margin: 4px 0 10px;
  padding: 9px;
  border: 1px solid #dbe2ea;
  border-radius: 8px;
  background: #ffffff;
  color: #40566b;
  font-size: 11px;
}
.active-trade strong {
  font-size: 12px;
}
.active-trade small {
  overflow: hidden;
  color: #718195;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.inspector-section-title {
  margin: 12px 0 7px;
  color: #354b60;
  font-size: 10px;
  font-weight: 850;
  letter-spacing: 0.055em;
  text-transform: uppercase;
}
.trade-list {
  display: grid;
  gap: 3px;
}
.trade-list button {
  width: 100%;
  display: grid;
  grid-template-columns: 10px 1fr auto;
  align-items: center;
  gap: 6px;
  padding: 6px 7px;
  border: 1px solid transparent;
  border-radius: 6px;
  background: transparent;
  color: #40566b;
  font-size: 10px;
  text-align: left;
  cursor: pointer;
}
.trade-list button:hover, .trade-list button.active {
  border-color: #d6e0e9;
  background: #ffffff;
}
.trade-list button strong {
  font-variant-numeric: tabular-nums;
}
.series-controls, .panel-controls {
  display: grid;
  gap: 4px;
}
.series-row {
  padding: 5px 4px;
  border-radius: 6px;
}
.series-row:hover {
  background: #ffffff;
}
.series-swatch {
  width: 18px;
  height: 2px;
  flex: 0 0 18px;
  border-radius: 2px;
}
.panel-button {
  padding: 7px 8px;
  border: 1px solid transparent;
  border-radius: 6px;
  background: transparent;
  color: #40566b;
  font-size: 11px;
  text-align: left;
  cursor: pointer;
}
.panel-button:hover, .panel-button.active {
  border-color: #d6e0e9;
  background: #ffffff;
  font-weight: 750;
}
.empty-copy {
  color: #718195;
  font-size: 11px;
  line-height: 1.45;
}
.suite-status-bar {
  min-width: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 9px;
  border-top: 1px solid #e2e8f0;
  background: #f8fafc;
  color: #65778a;
  font-size: 9px;
  line-height: 27px;
  white-space: nowrap;
}
#range-status-__COMPONENT_KEY__ {
  font-variant-numeric: tabular-nums;
}

@media (max-width: 980px) {
  .suite-command-bar {
    grid-template-columns: minmax(0, 1fr) auto;
  }
  .suite-identity {
    display: none;
  }
  .pq-suite.inspector-open .suite-workspace {
    grid-template-columns: minmax(0, 1fr);
  }
  .suite-inspector {
    position: absolute;
    z-index: 20;
    top: 0;
    right: 0;
    bottom: 0;
    width: min(310px, 88vw);
    border-left: 1px solid #cfd8e2;
    box-shadow: -14px 0 34px rgba(15, 23, 42, 0.14);
    transform: translateX(102%);
    transition: transform 150ms ease;
  }
  .pq-suite.inspector-open .suite-inspector {
    transform: translateX(0);
  }
}

@media (max-width: 640px) {
  .pq-suite {
    --indicator-height: 155px;
    border-radius: 8px;
  }
  .suite-command-bar {
    gap: 6px;
    padding: 6px;
  }
  .drawing-group [data-tool="select"],
  .drawing-group [data-tool="hline"],
  .drawing-group [data-tool="rect"],
  .drawing-group [data-action="undo"],
  .drawing-group [data-action="delete"],
  .drawing-group [data-action="clear"] {
    display: none;
  }
  .layout-actions button {
    padding: 4px 6px;
  }
  .ohlc-legend {
    max-width: calc(100% - 76px);
    gap: 5px;
  }
  .suite-status-bar span:first-child {
    max-width: 65vw;
    overflow: hidden;
    text-overflow: ellipsis;
  }
}
</style>
"""
