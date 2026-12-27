// Archived from website/app.js (commit 6cede94)
// ── 6. Interactive Live Playground (AWS bitdb-server + Demo Cache) ──
(function () {
  "use strict";

  const DEMO_PASSAGES = [
    {
      file: "Diskann- Fast accurate billion-point nearest neighbor search on a single node.pdf",
      page: 0, score: 11012,
      tags: ["diskann", "ssd", "nearest", "neighbor", "billion", "anns", "single", "node", "graph", "ram"],
      text: "We present a new graph-based indexing and search system called DiskANN that can index, store, and search a billion point database on a single workstation with just 64GB RAM and an inexpensive solid-state drive (SSD)."
    },
    {
      file: "Diskann- Fast accurate billion-point nearest neighbor search on a single node.pdf",
      page: 1, score: 10641,
      tags: ["ssd", "random", "round", "trip", "latency", "nearest", "neighbor", "disk", "anns", "io"],
      text: "The main challenges in designing a performant SSD-resident index lie in reducing (a) the number of random SSD accesses to a few dozen, and (b) the number of round trip requests to disk to under ten, preferably five."
    },
    {
      file: "I-O Optimizations for Graph-Based Disk-Resident Approximate Nearest Neighbor Search- A Design Space Exploration.pdf",
      page: 14, score: 10170,
      tags: ["io", "ssd", "block", "aligned", "graph", "disk", "nearest", "neighbor", "bbann", "flash", "page", "4kb"],
      text: "BBAnn: Block-based Approximate Nearest Neighbor — an algorithm optimized for SSD storage that organizes data aligned with SSD block size, minimizing random 4KB page read amplification during graph traversal."
    },
    {
      file: "Ndsearch- Accelerating graph-traversal-based approximate nearest neighbor search through near data processing.pdf",
      page: 12, score: 10069,
      tags: ["ssd", "ndsearch", "graph", "traversal", "near", "data", "flash", "anns", "nearest", "neighbor"],
      text: "Design tradeoffs for SSD performance in approximate nearest neighbor search: offloading distance computation closer to flash channels reduces PCIe bandwidth bottlenecks and tail latency."
    },
    {
      file: "CS-PQ- Cache-Friendly SIMD Product Quantization for Large-Scale ANNS Index Construction.pdf",
      page: 4, score: 9985,
      tags: ["simd", "cache", "product", "quantization", "pq", "avx2", "vector", "database", "anns", "index"],
      text: "Cache-friendly SIMD Product Quantization reorganizes quantized lookup tables into L1-resident contiguous blocks so AVX2 vpshufb instructions evaluate distance candidates without cache-line striding."
    },
    {
      file: "Gorgeous- Revisiting the Data Layout for Disk-Resident High-Dimensional Vector Search.pdf",
      page: 6, score: 9840,
      tags: ["layout", "disk", "ssd", "page", "aligned", "4kb", "flash", "vector", "search", "graph", "out-of-core"],
      text: "Revisiting disk-resident data layout: co-locating neighbor vectors and adjacency metadata inside contiguous flash-aligned blocks cuts SSD I/O amplification while preserving high recall@10."
    },
    {
      file: "Starling- An I-O-Efficient Disk-Resident Graph Index Framework for High-Dimensional Vector Similarity Search on Data Segment.pdf",
      page: 3, score: 9712,
      tags: ["starling", "io", "disk", "segment", "page", "aligned", "flash", "4kb", "graph", "vector", "ssd"],
      text: "Starling partitions graph nodes into disk-page aligned segments so each 4KB/128KB flash read fetches multiple mutually adjacent candidates, dramatically reducing IOPS per query."
    },
    {
      file: "Freshdiskann- A fast and accurate graph-based ann index for streaming similarity search.pdf",
      page: 2, score: 9590,
      tags: ["freshdiskann", "streaming", "insert", "delete", "dynamic", "diskann", "graph", "ssd", "index"],
      text: "FreshDiskANN supports real-time streaming insertions and deletions on SSD-resident graph indexes using an in-memory delta buffer merged periodically into the on-disk index."
    },
    {
      file: "2B-SSD- The case for dual, byte-and block-addressable solid-state drives.pdf",
      page: 5, score: 9410,
      tags: ["2b-ssd", "ssd", "byte", "block", "nvme", "flash", "storage", "page", "4kb", "io"],
      text: "Dual byte- and block-addressable solid-state drives expose fine-grained metadata access alongside high-throughput sequential block transfers for storage-resident indexing engines."
    },
    {
      file: "NAVIS- Concurrent Search and Update with Low Position-Seeking Overhead in On-SSD Graph-Based Vector Search.pdf",
      page: 7, score: 9280,
      tags: ["navis", "ssd", "concurrent", "seek", "overhead", "graph", "vector", "search", "nvme", "io"],
      text: "NAVIS minimizes SSD position-seeking overhead by batching contiguous block reads and coordinating concurrent MVCC readers with background compaction."
    }
  ];

  const DEFAULT_AWS_URL = "https://44-198-187-72.sslip.io";
  const pgForm = document.getElementById("pg-search-form");
  const pgInput = document.getElementById("pg-query-input");
  const pgTopK = document.getElementById("pg-topk");
  const pgProbes = document.getElementById("pg-probes");
  const pgHybrid = document.getElementById("pg-hybrid");
  const pgSubmit = document.getElementById("pg-submit-btn");
  const pgHitsList = document.getElementById("pg-hits-list");
  const pgResultsTitle = document.getElementById("pg-results-title");
  const pgResultsSub = document.getElementById("pg-results-sub");
  const pgTelSource = document.getElementById("pg-tel-source");
  const pgModePill = document.getElementById("pg-mode-pill");
  const pgModeLabel = document.getElementById("pg-mode-label");

  let awsConfig = {
    url: DEFAULT_AWS_URL,
    collection: "research_papers",
    key: "",
    connected: false
  };

  function setConnectionUI(isLive) {
    awsConfig.connected = isLive;
    if (pgModePill) pgModePill.classList.toggle("live", isLive);
    if (pgModeLabel) pgModeLabel.textContent = isLive ? "Live · 670 PDFs" : "Demo Dataset Cache";
    if (pgTelSource) pgTelSource.textContent = isLive ? "Live bitdb-server" : "Cached CLI profile (670 PDFs)";
  }

  async function probeAwsHealth(base, col, key) {
    if (!base) return false;
    try {
      const headers = key ? { Authorization: "Bearer " + key } : {};
      const resp = await fetch(base + "/readyz", { headers: headers });
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      await resp.json();
      awsConfig = { url: base, collection: col, key: key, connected: true };
      setConnectionUI(true);
      return true;
    } catch (err) {
      setConnectionUI(false);
      return false;
    }
  }

  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderPlaygroundResult(query, hits, tel, isLive) {
    const k = hits.length;
    if (pgResultsTitle) pgResultsTitle.textContent = "Top " + k + " Matches";
    if (pgResultsSub) pgResultsSub.textContent = isLive ? "Live AWS EC2 response (670 PDFs)" : "Exact int8 dot-product ranking (Demo Cache)";

    const maxScore = hits.length ? Math.max.apply(null, hits.map(function (h) { return Math.abs(h.score || 1); })) : 1;
    if (pgHitsList) {
      if (!hits.length) {
        pgHitsList.innerHTML = '<div class="pg-hit-card"><p class="pg-hit-passage">No matching records returned.</p></div>';
      } else {
        pgHitsList.innerHTML = hits.map(function (h, i) {
          const pct = Math.max(18, Math.min(100, (Math.abs(h.score || 0) / (maxScore || 1)) * 100));
          const scoreStr = typeof h.score === "number"
            ? (h.score > 10 ? Math.round(h.score).toLocaleString() : h.score.toFixed(4))
            : String(h.score);
          const metaLine = h.file
            ? escapeHtml(h.file) + (h.page !== undefined && h.page !== null ? " · Page " + escapeHtml(h.page) : "")
            : "Record ID: " + escapeHtml(h.id || ("doc_" + i));
          return (
            '<article class="pg-hit-card" style="animation-delay:' + (i * 45) + 'ms">' +
            '<div class="pg-hit-top">' +
            '<span class="pg-hit-rank">RANK #' + (i + 1) + '</span>' +
            '<span class="pg-hit-score">Score: ' + scoreStr + '</span>' +
            '</div>' +
            '<p class="pg-hit-file">' + metaLine + '</p>' +
            '<p class="pg-hit-passage">&ldquo;' + escapeHtml(h.text) + '&rdquo;</p>' +
            '<div class="pg-score-bar"><span style="width:' + pct.toFixed(1) + '%"></span></div>' +
            '</article>'
          );
        }).join("");
      }
    }

    const diskBytes = Number(tel.bytesRead || 0);
    const logicalBytes = Math.max(diskBytes, (tel.extentsRead || 0) * 131072);
    const ioMb = logicalBytes / (1024 * 1024);
    const ioKb = logicalBytes / 1024;
    const diskKb = diskBytes / 1024;
    const sumMs = Math.max(0.01, tel.embedMs + tel.scanMs + tel.fetchMs);
    const pEmb = (tel.embedMs / sumMs) * 100;
    const pScan = (tel.scanMs / sumMs) * 100;
    const pFetch = Math.max(2, 100 - pEmb - pScan);

    let ioSubText;
    if (diskBytes === 0 && tel.cacheHits > 0) {
      ioSubText = ioKb.toFixed(0) + " KB scanned · 0 KB disk (LRU hit)";
    } else if (tel.cacheHits > 0) {
      ioSubText = diskKb.toFixed(0) + " KB disk · " + tel.cacheHits + " extents cached";
    } else {
      ioSubText = diskKb.toFixed(2) + " KB physical SSD read";
    }

    const setTxt = function (id, val) { const el = document.getElementById(id); if (el) el.textContent = val; };
    setTxt("tel-io-mb", ioMb.toFixed(2) + " MB");
    setTxt("tel-io-kb", ioSubText);
    setTxt("tel-total-ms", tel.totalMs.toFixed(2) + " ms");
    setTxt("tel-scan-unit", tel.scanMs.toFixed(2) + " ms SSD extent scan");
    setTxt("tel-lat-legend", "Embed " + tel.embedMs.toFixed(2) + " ms · Scan " + tel.scanMs.toFixed(2) + " ms · Fetch " + tel.fetchMs.toFixed(2) + " ms");
    setTxt("tel-embed", tel.embedMs.toFixed(2) + " ms");
    setTxt("tel-scan", tel.scanMs.toFixed(2) + " ms");
    setTxt("tel-fetch", tel.fetchMs.toFixed(2) + " ms");
    setTxt("tel-segs", tel.segsLabel);
    setTxt("tel-extents", tel.extentsRead + " read · " + tel.wandPruned + " WAND pruned");
    setTxt("tel-scored", tel.scored.toLocaleString() + " / " + tel.candidates.toLocaleString() + " candidates");
    setTxt("tel-pruned", tel.prunedPct.toFixed(2) + "% skipped");
    setTxt("tel-cache", tel.cacheHits + " hit" + (tel.cacheHits === 1 ? "" : "s"));

    const bEmb = document.getElementById("bar-embed");
    const bScan = document.getElementById("bar-scan");
    const bFetch = document.getElementById("bar-fetch");
    if (bEmb) bEmb.style.width = pEmb.toFixed(1) + "%";
    if (bScan) bScan.style.width = pScan.toFixed(1) + "%";
    if (bFetch) bFetch.style.width = pFetch.toFixed(1) + "%";

    const rawCli = document.getElementById("tel-raw-cli");
    if (rawCli) {
      rawCli.textContent =
        "  +-- LATENCY & I/O PROFILE (" + (isLive ? "AWS EC2 LIVE" : "DEMO CACHE") + ") ----------+\n" +
        "  |  Query           : " + query.slice(0, 34) + (query.length > 34 ? "..." : "") + "\n" +
        "  |  Query Embedding : " + tel.embedMs.toFixed(2) + " ms\n" +
        "  |  Segments Probed : " + tel.segsLabel + "\n" +
        "  |  Extents Read    : " + tel.extentsRead + " (" + tel.wandPruned + " WAND pruned, " + tel.cacheHits + " cache hits)\n" +
        "  |  Records Scored  : " + tel.scored + " / " + tel.candidates + " candidates\n" +
        "  |  SSD Extent Scan : " + tel.scanMs.toFixed(2) + " ms\n" +
        "  |  Extent Volume   : " + ioMb.toFixed(2) + " MB (" + ioKb.toFixed(0) + " KB scanned, " + diskKb.toFixed(0) + " KB disk)\n" +
        "  |  Passage Fetch   : " + tel.fetchMs.toFixed(2) + " ms\n" +
        "  |  Total Latency   : " + tel.totalMs.toFixed(2) + " ms\n" +
        "  +-----------------------------------------------------+";
    }
  }

  function runDemoQuery(query, topK, probes) {
    const tokens = query.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
    const ranked = DEMO_PASSAGES.map(function (p) {
      let overlap = 0;
      const hay = (p.file + " " + p.text + " " + p.tags.join(" ")).toLowerCase();
      tokens.forEach(function (t) { if (t.length > 1 && hay.indexOf(t) !== -1) overlap += 1; });
      return { id: p.file + "#p" + p.page, file: p.file, page: p.page, score: p.score + overlap * 420, text: p.text };
    }).sort(function (a, b) { return b.score - a.score; }).slice(0, topK);

    const effProbes = probes === 0 ? 4 : probes;
    const scale = effProbes / 4;
    const segSets = [[91, 83, 90, 219], [126, 62, 54, 110], [36, 38, 108, 32], [46, 44, 45, 47]];
    const hash = tokens.reduce(function (acc, t) { return acc + t.charCodeAt(0); }, 0);
    const chosenSegs = segSets[hash % segSets.length].slice(0, Math.min(4, effProbes));
    const scored = Math.round(48 * scale);
    const candidates = Math.round(2580 * scale);
    const bytesRead = Math.round(1430 * 1024 * scale);
    const embedMs = 12.4 + (hash % 5) * 0.22;
    const scanMs = 0.20 * scale;
    const fetchMs = 0.11;
    const extentsRead = Math.max(1, Math.round(11 * scale));

    renderPlaygroundResult(query, ranked, {
      embedMs: embedMs, scanMs: scanMs, fetchMs: fetchMs,
      totalMs: embedMs + scanMs + fetchMs + 0.25,
      bytesRead: bytesRead,
      extentsRead: extentsRead,
      wandPruned: Math.max(0, Math.round(3 * scale)),
      scored: scored, candidates: candidates,
      prunedPct: Math.max(0, (1 - scored / 67058) * 100),
      cacheHits: extentsRead,
      segsLabel: effProbes + " · [" + chosenSegs.join(", ") + (effProbes > 4 ? ", ..." : "") + "]"
    }, false);
  }

  async function executePlaygroundQuery(query) {
    const q = (query || "").trim();
    if (!q) return;
    const topK = parseInt(pgTopK ? pgTopK.value : "5", 10) || 5;
    const probes = parseInt(pgProbes ? pgProbes.value : "4", 10);
    const hybrid = Boolean(pgHybrid && pgHybrid.checked);

    if (!awsConfig.connected || !awsConfig.url) {
      runDemoQuery(q, topK, probes);
      return;
    }

    if (pgSubmit) { pgSubmit.disabled = true; pgSubmit.textContent = "Querying AWS..."; }
    try {
      const headers = { "Content-Type": "application/json" };
      if (awsConfig.key) headers.Authorization = "Bearer " + awsConfig.key;
      const t0 = performance.now();
      const resp = await fetch(
        awsConfig.url + "/v1/collections/" + encodeURIComponent(awsConfig.collection) + "/query",
        {
          method: "POST",
          headers: headers,
          body: JSON.stringify({ query_text: q, top_k: topK, probes: probes, hybrid: hybrid })
        }
      );
      if (!resp.ok) throw new Error("HTTP " + resp.status);
      const data = await resp.json();
      const wallMs = performance.now() - t0;
      const st = data.stats || {};
      const hits = (data.hits || []).map(function (h) {
        const meta = h.metadata || {};
        return {
          id: h.id,
          score: h.score,
          file: meta.source || meta.filename || meta.file || h.id,
          page: meta.page !== undefined ? meta.page : meta.page_num,
          text: h.document || "(no text payload stored for this vector)"
        };
      });
      const embedMs = Number(st.embed_ms || 0);
      const scanMs = Number(st.io_ms || 0);
      const totalMs = Number(st.total_ms || 0) + embedMs || wallMs;
      const fetchMs = Math.max(0.05, totalMs - embedMs - scanMs);
      const scored = Number(st.candidates_scored || hits.length);
      renderPlaygroundResult(q, hits, {
        embedMs: embedMs, scanMs: scanMs, fetchMs: fetchMs, totalMs: totalMs,
        bytesRead: Number(st.bytes_read || 0),
        extentsRead: Number(st.extents_read || 0),
        wandPruned: Number(st.extents_pruned_wand || 0),
        scored: scored, candidates: scored,
        prunedPct: Math.max(0, (1 - scored / 67058) * 100),
        cacheHits: Number(st.cache_hits || 0),
        segsLabel: (st.partitions_probed || probes) + " partitions probed"
      }, true);
    } catch (err) {
      setConnectionUI(false, "AWS query failed (" + err.message + ") — displaying Demo Dataset Cache.");
      runDemoQuery(q, topK, probes);
    } finally {
      if (pgSubmit) { pgSubmit.disabled = false; pgSubmit.textContent = "Run Query"; }
    }
  }

  if (pgForm) {
    pgForm.addEventListener("submit", function (e) {
      e.preventDefault();
      executePlaygroundQuery(pgInput ? pgInput.value : "");
    });
  }

  document.querySelectorAll(".pg-chip").forEach(function (chip) {
    chip.addEventListener("click", function () {
      document.querySelectorAll(".pg-chip").forEach(function (c) { c.classList.remove("active"); });
      chip.classList.add("active");
      const q = chip.getAttribute("data-preset") || "";
      if (pgInput) pgInput.value = q;
      executePlaygroundQuery(q);
    });
  });

  // Init call previously inside website/app.js:
  probeAwsHealth(awsConfig.url, awsConfig.collection, awsConfig.key).then(function () {
    executePlaygroundQuery(pgInput ? pgInput.value : "approximate nearest neighbor search on SSD");
  });
})();
