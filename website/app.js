/* BitDB Interactive EDA Telemetry & Architecture Animations
 * All metrics sourced directly from BitDB/eda_output/run_20261216_010125_website_eda
 */
(function () {
  "use strict";

  const EDA = {
    // Live 250-prompt stress test on upgraded AWS c7i-flex.large (k-means + 3-lane SSE4.2 CRC32C)
    scaling: [
      { prompts: 25,  time: 0.323, lat: 12.92, qps: 77.4, io: 34.62,  extents: 277,  ioMs: 0.20 },
      { prompts: 50,  time: 0.645, lat: 12.90, qps: 77.5, io: 69.38,  extents: 555,  ioMs: 0.20 },
      { prompts: 75,  time: 0.970, lat: 12.94, qps: 77.3, io: 104.50, extents: 836,  ioMs: 0.20 },
      { prompts: 100, time: 1.299, lat: 12.99, qps: 77.0, io: 138.12, extents: 1105, ioMs: 0.20 },
      { prompts: 150, time: 1.952, lat: 13.02, qps: 76.8, io: 209.12, extents: 1673, ioMs: 0.20 },
      { prompts: 200, time: 2.630, lat: 13.15, qps: 76.1, io: 284.50, extents: 2276, ioMs: 0.22 },
      { prompts: 250, time: 3.288, lat: 13.15, qps: 76.0, io: 358.00, extents: 2864, ioMs: 0.23 }
    ],
    // 16 buckets of 16 segments each (Segments 0-15 .. 240-255), sum = 174,154 vectors
    segmentBuckets: [
      8693, 9320, 14526, 14420, 11177, 8145, 12524, 11099,
      9686, 10685, 14126, 11349, 8389, 8955, 11297, 9763
    ],
    // 32 hyperplane bit 1-counts from build_telemetry.json
    bitTally: [
      38044, 28828, 32990, 27848, 32105, 38149, 31089, 32783,
      30836, 34799, 32598, 32877, 33461, 35944, 32535, 34989,
      31653, 32447, 36824, 32533, 41977, 29436, 40421, 35235,
      35643, 36576, 31743, 32165, 36450, 34104, 34913, 31506
    ],
    storage: [
      { label: "chunk_store.bin (vectors + codes)", mb: 93.50, color: "#b0532a" },
      { label: "pdf_text.bin (670 PDF passages)",   mb: 43.46, color: "#1c1b19" },
      { label: "RAM indexes (dir + extents + MIH)", mb: 1.30,  color: "#3d6b4f" }
    ],
    compression: [
      { label: "Raw FP32 vectors (uncompressed)", mb: 255.1, color: "#7a776f" },
      { label: "BitDB chunk_store.bin (int8 + codes)", mb: 93.5, color: "#b0532a" },
      { label: "BitDB in-RAM routing index", mb: 1.3, color: "#3d6b4f" }
    ],
    pruning: [
      { label: "Total indexed vectors", count: 174154, pct: 100.0, color: "#7a776f" },
      { label: "Candidates in 4 probed segments", count: 2385, pct: 1.37, color: "#1c1b19" },
      { label: "Exact SIMD scored (after WAND)", count: 2294, pct: 1.32, color: "#b0532a" }
    ],
    radii: {
      counts: [1, 3, 0, 8, 14, 67, 345, 277, 27, 5],
      edges:  [78.7, 85.5, 92.3, 99.1, 105.9, 112.6, 119.4, 126.2, 133.0, 139.8, 146.5]
    },
    sampleQueries: [
      {
        query: "DiskANN fast accurate billion point nearest neighbor search on a single node",
        probes: [12, 34, 58, 91], scored: 37, total: 2410, scanMs: 0.18
      },
      {
        query: "SSD resident graph indexing and beam search latency tradeoffs",
        probes: [14, 36, 61, 102], scored: 60, total: 2890, scanMs: 0.22
      },
      {
        query: "Vamana graph construction algorithms and alpha pruning parameters",
        probes: [19, 44, 71, 111], scored: 36, total: 2640, scanMs: 0.20
      },
      {
        query: "reducing random SSD read requests to under ten round trips in vector search",
        probes: [22, 46, 75, 108], scored: 47, total: 2820, scanMs: 0.20
      },
      {
        query: "FreshDiskANN streaming similarity search with dynamic insertions and deletions",
        probes: [8, 29, 64, 97], scored: 26, total: 3120, scanMs: 0.24
      }
    ]
  };

  // ── Tooltip helper ──
  const tooltip = document.getElementById("chart-tooltip");
  function showTip(evt, html) {
    if (!tooltip) return;
    tooltip.innerHTML = html;
    tooltip.hidden = false;
    const pad = 12;
    let x = evt.clientX + pad;
    let y = evt.clientY - tooltip.offsetHeight - pad;
    if (x + tooltip.offsetWidth > window.innerWidth - 8) x = evt.clientX - tooltip.offsetWidth - pad;
    if (y < 8) y = evt.clientY + pad;
    tooltip.style.left = x + "px";
    tooltip.style.top = y + "px";
  }
  function hideTip() {
    if (tooltip) tooltip.hidden = true;
  }

  function bindTips(container) {
    container.querySelectorAll("[data-tip]").forEach(function (el) {
      el.addEventListener("mouseenter", function (e) { showTip(e, el.getAttribute("data-tip")); });
      el.addEventListener("mousemove", function (e) { showTip(e, el.getAttribute("data-tip")); });
      el.addEventListener("mouseleave", hideTip);
    });
  }

  // ── 1. Count-up hero metrics ──
  function animateCountUps() {
    const prefersReduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.querySelectorAll(".countup").forEach(function (el) {
      const target = parseFloat(el.dataset.target);
      const decimals = parseInt(el.dataset.decimals || "0", 10);
      if (prefersReduced || isNaN(target)) {
        el.textContent = target.toFixed(decimals);
        return;
      }
      const dur = 950;
      const start = performance.now();
      function tick(now) {
        const t = Math.min(1, (now - start) / dur);
        const eased = 1 - Math.pow(1 - t, 3);
        el.textContent = (target * eased).toFixed(decimals);
        if (t < 1) requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
  }

  // ── 2. Interactive Architecture Diagram ──
  const diagram = document.getElementById("arch-diagram");
  const steps = document.querySelectorAll("#arch-steps li");
  const tickerQuery = document.getElementById("ticker-query");
  const tickerMeta = document.getElementById("ticker-meta");
  const simBtn = document.getElementById("btn-sim-query");
  let sampleIdx = 0;
  let simTimer = null;

  function setStage(stage) {
    if (!diagram) return;
    diagram.setAttribute("data-stage", String(stage));
    steps.forEach(function (li) {
      li.classList.toggle("active-step", li.dataset.step === String(stage));
    });
  }

  steps.forEach(function (li) {
    li.addEventListener("mouseenter", function () { setStage(li.dataset.step); });
    li.addEventListener("click", function () { setStage(li.dataset.step); });
    li.addEventListener("focus", function () { setStage(li.dataset.step); });
  });

  function renderSampleQuery(idx) {
    const s = EDA.sampleQueries[idx % EDA.sampleQueries.length];
    if (tickerQuery) tickerQuery.textContent = '"' + s.query + '"';
    if (tickerMeta) {
      tickerMeta.textContent =
        "Probes: [" + s.probes.join(", ") + "] · Scored: " +
        s.scored.toLocaleString() + " / " + s.total.toLocaleString() +
        " · SSD Scan: " + s.scanMs.toFixed(2) + " ms";
    }
    // Rotate which directory cells & SSD extents light up to feel alive
    const dirCells = document.querySelectorAll("#svg-dir-cells rect");
    const ssdRects = document.querySelectorAll("#svg-ssd-extents rect");
    dirCells.forEach(function (r, i) {
      const hit = s.probes.some(function (p) { return (p % dirCells.length) === i; });
      r.classList.toggle("hit", hit);
    });
    ssdRects.forEach(function (r, i) {
      const hit = s.probes.some(function (p) { return (p % ssdRects.length) === i; });
      r.classList.toggle("hit", hit);
    });
  }

  if (simBtn) {
    simBtn.addEventListener("click", function () {
      sampleIdx = (sampleIdx + 1) % EDA.sampleQueries.length;
      renderSampleQuery(sampleIdx);
      if (simTimer) clearInterval(simTimer);
      let st = 1;
      setStage(st);
      simTimer = setInterval(function () {
        st++;
        if (st > 6) {
          clearInterval(simTimer);
          simTimer = null;
          return;
        }
        setStage(st);
      }, 680);
    });
  }

  // ── 2b. Interactive 128 KB Columnar Extent Layout (CEL) Inspector ──
  const CEL_INFO = {
    hdr:  { desc: "<strong>Section 1 · Extent Header (512 B):</strong> Extent ID, active record count (max 283), overflow chain pointer, and reserved alignment bytes.", badge: "Stage 1 Read (~14 KB)" },
    code: { desc: "<strong>Section 2 · 384-bit Binary Codes (13,584 B = 283 × 48 B):</strong> Linear cache-friendly block swept at 30+ GB/s by AVX2 Harley-Seal vpshufb popcount &amp; ADC pre-sort.", badge: "Stage 1 Read (~14 KB)" },
    vec:  { desc: "<strong>Section 3 · int8 Payload Embeddings (108,672 B = 283 × 384 B):</strong> Full-precision int8 vectors read via 1 sequential bulk read (&gt;40 recs) or targeted seeks (&le;40 recs).", badge: "Stage 2 Read (116 KB / Scatter)" },
    meta: { desc: "<strong>Section 4 · Metadata &amp; Text Offsets (7,924 B = 283 × 28 B):</strong> DocID, PageNum, ChunkIdx, TextOffset, and TextLength pointing into pdf_text.bin.", badge: "Stage 2 Read (Zero String I/O)" },
    pad:  { desc: "<strong>Section 5 · Page Alignment Padding (380 B):</strong> Pads every ExtentBlock to exactly 131,072 bytes (128 KB) to align cleanly with physical NVMe flash pages.", badge: "128 KB NVMe Alignment" }
  };
  const celBar = document.getElementById("cel-bar");
  const celDetail = document.getElementById("cel-detail");
  const celSegs = document.querySelectorAll(".cel-seg");
  function setCel(key) {
    const info = CEL_INFO[key];
    if (!info || !celDetail) return;
    celSegs.forEach(function (el) { el.classList.toggle("active", el.dataset.cel === key); });
    celDetail.innerHTML = "<span>" + info.desc + "</span><code>" + info.badge + "</code>";
    celDetail.hidden = false;
  }
  function clearCel() {
    celSegs.forEach(function (el) { el.classList.remove("active"); });
    if (celDetail) celDetail.hidden = true;
  }
  celSegs.forEach(function (el) {
    el.addEventListener("mouseenter", function () { setCel(el.dataset.cel); });
    el.addEventListener("focus", function () { setCel(el.dataset.cel); });
    el.addEventListener("blur", clearCel);
  });
  if (celBar) {
    celBar.addEventListener("mouseleave", clearCel);
  }

  // ── 3. SVG Chart Renderers ──
  function renderScalingCharts() {
    const data = EDA.scaling;
    const W = 440, H = 232, padL = 46, padR = 38, padT = 18, padB = 34;
    const pw = W - padL - padR, ph = H - padT - padB;

    // Chart 1A: Latency (left Y: 10..16 ms) & QPS (right Y: 70..82 QPS)
    const xPos = function (i) { return padL + (i / (data.length - 1)) * pw; };
    const yLat = function (v) { return padT + ph - ((v - 10) / 6) * ph; };
    const yQps = function (v) { return padT + ph - ((v - 70) / 12) * ph; };

    let latPath = "", qpsPath = "", grid = "", dots = "", xLabels = "";
    [10, 12, 14, 16].forEach(function (v) {
      const y = yLat(v);
      grid += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" class="chart-grid"/>';
      grid += '<text x="' + (padL - 8) + '" y="' + (y + 3.5) + '" text-anchor="end" class="chart-label">' + v + 'ms</text>';
    });
    [70, 74, 78, 82].forEach(function (v) {
      const y = yQps(v);
      grid += '<text x="' + (W - padR + 6) + '" y="' + (y + 3.5) + '" text-anchor="start" class="chart-label" style="fill:#3d6b4f">' + v + '</text>';
    });

    data.forEach(function (d, i) {
      const x = xPos(i), yl = yLat(d.lat), yq = yQps(d.qps);
      latPath += (i === 0 ? "M" : "L") + x.toFixed(1) + "," + yl.toFixed(1) + " ";
      qpsPath += (i === 0 ? "M" : "L") + x.toFixed(1) + "," + yq.toFixed(1) + " ";
      xLabels += '<text x="' + x.toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" class="chart-label">' + d.prompts + 'q</text>';
      const tip = "<strong>" + d.prompts + " Prompts</strong><br>Avg E2E: " + d.lat + " ms<br>SSD Scan: " + d.ioMs.toFixed(2) + " ms<br>Throughput: " + d.qps + " QPS<br>Wall time: " + d.time + " s";
      dots += '<circle cx="' + x.toFixed(1) + '" cy="' + yl.toFixed(1) + '" r="4" fill="#b0532a" class="chart-dot" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      dots += '<circle cx="' + x.toFixed(1) + '" cy="' + yq.toFixed(1) + '" r="4" fill="#3d6b4f" class="chart-dot" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
    });

    const elLat = document.getElementById("chart-scaling-lat");
    if (elLat) {
      elLat.innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '">' +
        grid +
        '<line x1="' + padL + '" y1="' + (padT + ph) + '" x2="' + (W - padR) + '" y2="' + (padT + ph) + '" class="chart-axis"/>' +
        '<path d="' + latPath + '" class="anim-line" stroke="#b0532a"/>' +
        '<path d="' + qpsPath + '" class="anim-line" stroke="#3d6b4f"/>' +
        dots + xLabels + '</svg>';
      bindTips(elLat);
    }

    // Chart 1B: Cumulative I/O (MB) area + line
    const yIo = function (v) { return padT + ph - (v / 450) * ph; };
    let ioPath = "", ioGrid = "", ioDots = "", ioLabels = "";
    [0, 150, 300, 450].forEach(function (v) {
      const y = yIo(v);
      ioGrid += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" class="chart-grid"/>';
      ioGrid += '<text x="' + (padL - 8) + '" y="' + (y + 3.5) + '" text-anchor="end" class="chart-label">' + v + '</text>';
    });
    data.forEach(function (d, i) {
      const x = xPos(i), y = yIo(d.io);
      ioPath += (i === 0 ? "M" : "L") + x.toFixed(1) + "," + y.toFixed(1) + " ";
      ioLabels += '<text x="' + x.toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" class="chart-label">' + d.prompts + 'q</text>';
      const tip = "<strong>" + d.prompts + " Prompts</strong><br>Cumulative I/O: " + d.io + " MB<br>Extents scanned: " + d.extents + "<br>Avg: " + (d.io / d.prompts).toFixed(2) + " MB/query";
      ioDots += '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="4" fill="#1c1b19" class="chart-dot" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
    });
    const areaPath = ioPath + "L" + xPos(data.length - 1).toFixed(1) + "," + (padT + ph) + " L" + xPos(0).toFixed(1) + "," + (padT + ph) + " Z";

    const elIo = document.getElementById("chart-scaling-io");
    if (elIo) {
      elIo.innerHTML =
        '<svg viewBox="0 0 ' + W + ' ' + H + '">' +
        ioGrid +
        '<line x1="' + padL + '" y1="' + (padT + ph) + '" x2="' + (W - padR) + '" y2="' + (padT + ph) + '" class="chart-axis"/>' +
        '<path d="' + areaPath + '" fill="rgba(28,27,25,0.08)"/>' +
        '<path d="' + ioPath + '" class="anim-line" stroke="#1c1b19"/>' +
        ioDots + ioLabels + '</svg>';
      bindTips(elIo);
    }
  }

  function renderSegmentCharts() {
    const W = 440, H = 225, padL = 44, padR = 14, padT = 16, padB = 34;
    const pw = W - padL - padR, ph = H - padT - padB;

    // 2A: 16 segment buckets
    const buckets = EDA.segmentBuckets;
    const maxB = 16000;
    const bw = pw / buckets.length;
    let svg = "";
    [0, 4000, 8000, 12000, 16000].forEach(function (v) {
      const y = padT + ph - (v / maxB) * ph;
      svg += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" class="chart-grid"/>';
      svg += '<text x="' + (padL - 7) + '" y="' + (y + 3.5) + '" text-anchor="end" class="chart-label">' + (v / 1000) + 'k</text>';
    });
    buckets.forEach(function (v, i) {
      const h = (v / maxB) * ph;
      const x = padL + i * bw + 3;
      const y = padT + ph - h;
      const color = i < 8 ? "#b0532a" : "#1c1b19";
      const s0 = i * 16, s1 = s0 + 15;
      const tip = "<strong>Segments " + s0 + "–" + s1 + "</strong><br>Vectors: " + v.toLocaleString() + "<br>Avg/seg: " + Math.round(v / 16);
      svg += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + (bw - 6).toFixed(1) + '" height="' + h.toFixed(1) + '" fill="' + color + '" rx="1.5" class="anim-bar" style="animation-delay:' + (i * 25) + 'ms" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      if (i % 4 === 0 || i === 15) {
        svg += '<text x="' + (x + (bw - 6) / 2).toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" class="chart-label">' + s0 + '</text>';
      }
    });
    const elSeg = document.getElementById("chart-segments");
    if (elSeg) {
      elSeg.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '">' + svg +
        '<line x1="' + padL + '" y1="' + (padT + ph) + '" x2="' + (W - padR) + '" y2="' + (padT + ph) + '" class="chart-axis"/></svg>';
      bindTips(elSeg);
    }

    // 2B: 32-bit LSH tally
    const bits = EDA.bitTally;
    const maxBit = 46000;
    const meanBit = bits.reduce(function (a, b) { return a + b; }, 0) / bits.length;
    const bw2 = pw / bits.length;
    let svg2 = "";
    [0, 15000, 30000, 45000].forEach(function (v) {
      const y = padT + ph - (v / maxBit) * ph;
      svg2 += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y + '" class="chart-grid"/>';
      svg2 += '<text x="' + (padL - 7) + '" y="' + (y + 3.5) + '" text-anchor="end" class="chart-label">' + (v / 1000) + 'k</text>';
    });
    bits.forEach(function (v, i) {
      const h = (v / maxBit) * ph;
      const x = padL + i * bw2 + 1.5;
      const y = padT + ph - h;
      const tip = "<strong>Hyperplane Bit " + i + "</strong><br>1-Bit Count: " + v.toLocaleString();
      svg2 += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + Math.max(4, bw2 - 3).toFixed(1) + '" height="' + h.toFixed(1) + '" fill="#3d6b4f" rx="1" class="anim-bar" style="animation-delay:' + (i * 15) + 'ms" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      if (i % 8 === 0 || i === 31) {
        svg2 += '<text x="' + (x + bw2 / 2).toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" class="chart-label">b' + i + '</text>';
      }
    });
    const yMean = padT + ph - (meanBit / maxBit) * ph;
    svg2 += '<line x1="' + padL + '" y1="' + yMean.toFixed(1) + '" x2="' + (W - padR) + '" y2="' + yMean.toFixed(1) + '" stroke="#b0532a" stroke-width="1.5" stroke-dasharray="5 3"/>';

    const elBits = document.getElementById("chart-lsh-bits");
    if (elBits) {
      elBits.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '">' + svg2 +
        '<line x1="' + padL + '" y1="' + (padT + ph) + '" x2="' + (W - padR) + '" y2="' + (padT + ph) + '" class="chart-axis"/></svg>';
      bindTips(elBits);
    }
  }

  function renderStorageCharts() {
    // 3A: Donut chart
    const total = EDA.storage.reduce(function (s, d) { return s + d.mb; }, 0);
    const R = 64, C = 2 * Math.PI * R;
    let offset = 0, circles = "", legend = "";
    EDA.storage.forEach(function (d) {
      const frac = d.mb / total;
      const dash = frac * C;
      const tip = "<strong>" + d.label + "</strong><br>" + d.mb.toFixed(2) + " MB (" + (frac * 100).toFixed(1) + "%)";
      circles += '<circle cx="85" cy="85" r="' + R + '" class="donut-ring" stroke="' + d.color + '" stroke-dasharray="' + dash.toFixed(2) + ' ' + C.toFixed(2) + '" stroke-dashoffset="' + (-offset).toFixed(2) + '" transform="rotate(-90 85 85)" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      offset += dash;
      legend += '<li><span><i class="swatch" style="background:' + d.color + '"></i>' + d.label + '</span><strong>' + d.mb.toFixed(2) + ' MB</strong></li>';
    });
    const elDonut = document.getElementById("chart-storage-donut");
    if (elDonut) {
      elDonut.innerHTML =
        '<svg viewBox="0 0 170 170" style="width:170px;height:170px;">' +
        circles +
        '<text x="85" y="81" text-anchor="middle" style="font-family:var(--serif);font-size:20px;fill:#1c1b19;">138.3 MB</text>' +
        '<text x="85" y="99" text-anchor="middle" class="chart-label">total DB</text>' +
        '</svg>' +
        '<ul class="donut-legend">' + legend + '</ul>';
      bindTips(elDonut);
    }

    // 3B: Horizontal compression bars
    const W = 440, H = 210, padL = 10, padR = 72;
    const maxMb = 260;
    let bars = "";
    EDA.compression.forEach(function (d, i) {
      const y = 20 + i * 62;
      const w = Math.max(6, (d.mb / maxMb) * (W - padL - padR));
      const tip = "<strong>" + d.label + "</strong><br>" + d.mb.toFixed(1) + " MB";
      bars += '<text x="' + padL + '" y="' + y + '" class="chart-label" style="fill:#1c1b19;font-size:11.5px;">' + d.label + '</text>';
      bars += '<rect x="' + padL + '" y="' + (y + 8) + '" width="' + (W - padL - padR) + '" height="22" fill="#ebe8e0" rx="2"/>';
      bars += '<rect x="' + padL + '" y="' + (y + 8) + '" width="' + w.toFixed(1) + '" height="22" fill="' + d.color + '" rx="2" class="anim-hbar" style="animation-delay:' + (i * 120) + 'ms" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      bars += '<text x="' + (padL + w + 8).toFixed(1) + '" y="' + (y + 23) + '" class="chart-val">' + d.mb.toFixed(1) + ' MB</text>';
    });
    const elComp = document.getElementById("chart-compression");
    if (elComp) {
      elComp.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '">' + bars + '</svg>';
      bindTips(elComp);
    }
  }

  function renderPruningCharts() {
    // 4A: Log-scaled / visual pruning funnel
    const W = 440, H = 215, padL = 10, padR = 95;
    let svg = "";
    const visualWidths = [1.0, 0.24, 0.21]; // proportional emphasis with exact numbers
    EDA.pruning.forEach(function (d, i) {
      const y = 22 + i * 62;
      const w = visualWidths[i] * (W - padL - padR);
      const tip = "<strong>" + d.label + "</strong><br>" + d.count.toLocaleString() + " vectors (" + d.pct + "%)";
      svg += '<text x="' + padL + '" y="' + y + '" class="chart-label" style="fill:#1c1b19;font-size:11.5px;">' + d.label + '</text>';
      svg += '<rect x="' + padL + '" y="' + (y + 8) + '" width="' + (W - padL - padR) + '" height="22" fill="#ebe8e0" rx="2"/>';
      svg += '<rect x="' + padL + '" y="' + (y + 8) + '" width="' + w.toFixed(1) + '" height="22" fill="' + d.color + '" rx="2" class="anim-hbar" style="animation-delay:' + (i * 120) + 'ms" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      svg += '<text x="' + (padL + w + 8).toFixed(1) + '" y="' + (y + 23) + '" class="chart-val">' + d.count.toLocaleString() + ' (' + d.pct + '%)</text>';
    });
    const elFun = document.getElementById("chart-pruning-funnel");
    if (elFun) {
      elFun.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '">' + svg + '</svg>';
      bindTips(elFun);
    }

    // 4B: Extent radii histogram
    const padL2 = 38, padR2 = 14, padT = 16, padB = 34;
    const pw = W - padL2 - padR2, ph = H - padT - padB;
    const counts = EDA.radii.counts, edges = EDA.radii.edges;
    const maxC = 360;
    const bw = pw / counts.length;
    let rSvg = "";
    [0, 120, 240, 360].forEach(function (v) {
      const y = padT + ph - (v / maxC) * ph;
      rSvg += '<line x1="' + padL2 + '" y1="' + y + '" x2="' + (W - padR2) + '" y2="' + y + '" class="chart-grid"/>';
      rSvg += '<text x="' + (padL2 - 6) + '" y="' + (y + 3.5) + '" text-anchor="end" class="chart-label">' + v + '</text>';
    });
    counts.forEach(function (c, i) {
      const h = (c / maxC) * ph;
      const x = padL2 + i * bw + 3;
      const y = padT + ph - h;
      const tip = "<strong>L2 Radius " + edges[i] + "–" + edges[i + 1] + "</strong><br>Extents: " + c;
      rSvg += '<rect x="' + x.toFixed(1) + '" y="' + y.toFixed(1) + '" width="' + (bw - 6).toFixed(1) + '" height="' + h.toFixed(1) + '" fill="#b0532a" rx="1.5" class="anim-bar" style="animation-delay:' + (i * 40) + 'ms" data-tip="' + tip.replace(/"/g, "&quot;") + '"/>';
      if (i % 2 === 0) {
        rSvg += '<text x="' + (x + (bw - 6) / 2).toFixed(1) + '" y="' + (H - 12) + '" text-anchor="middle" class="chart-label">' + Math.round(edges[i]) + '</text>';
      }
    });
    const elRad = document.getElementById("chart-radii");
    if (elRad) {
      elRad.innerHTML = '<svg viewBox="0 0 ' + W + ' ' + H + '">' + rSvg +
        '<line x1="' + padL2 + '" y1="' + (padT + ph) + '" x2="' + (W - padR2) + '" y2="' + (padT + ph) + '" class="chart-axis"/></svg>';
      bindTips(elRad);
    }
  }

  // ── 4. EDA Tab Switching (re-triggers chart animations cleanly) ──
  const rendered = {};
  function activateTab(key) {
    document.querySelectorAll(".eda-tab").forEach(function (btn) {
      const on = btn.dataset.edaTab === key;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll(".eda-panel").forEach(function (p) {
      p.classList.toggle("active", p.id === "panel-" + key);
    });
    if (key === "scaling") renderScalingCharts();
    if (key === "segments") renderSegmentCharts();
    if (key === "storage") renderStorageCharts();
    if (key === "pruning") renderPruningCharts();
    rendered[key] = true;
  }

  document.querySelectorAll(".eda-tab").forEach(function (btn) {
    btn.addEventListener("click", function () { activateTab(btn.dataset.edaTab); });
  });

  // ── 5. Copy buttons ──
  document.querySelectorAll(".copy").forEach(function (b) {
    b.addEventListener("click", function () {
      const target = document.getElementById(b.dataset.target);
      if (!target) return;
      navigator.clipboard.writeText(target.innerText).then(function () {
        b.textContent = "Copied";
        setTimeout(function () { b.textContent = "Copy"; }, 1400);
      });
    });
  });

  // ── 6. Init on load ──
  animateCountUps();
  renderSampleQuery(0);
  activateTab("scaling");
})();
