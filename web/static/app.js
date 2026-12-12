(() => {
  const state = {
    urlItems: [],
    urlFilter: "all",
    liveItems: [],
    csvItems: [],
    queue: [],
    history: [],
    evalLoaded: false,
  };

  const VIEW_META = {
    url: [
      "URL Comment Scanner",
      "Quét Link Bài Viết",
      "Tự động trích xuất bình luận từ URL bài viết, phát hiện độc hại chủ động và cảnh báo thiên kiến định danh.",
      "Automatically extract comments from article URLs, detect toxicity proactively, and flag identity bias.",
    ],
    live: [
      "Proactive Live Feed",
      "Live Feed Chủ Động",
      "Mô phỏng mạng xã hội thực tế: mỗi bình luận mới được chấm điểm và áp chính sách 3 mức ngay tức thì.",
      "Simulated social feed: every incoming comment is scored and moderated automatically in real time.",
    ],
    csv: [
      "Batch CSV Scanner",
      "Quét Hàng Loạt (CSV)",
      "Tải lên file bình luận lớn, xem biểu đồ phân bố rủi ro và xuất báo cáo kiểm duyệt CSV.",
      "Upload bulk comment CSV files, inspect risk distribution charts, and export moderation reports.",
    ],
    queue: [
      "Moderator Queue",
      "Hàng Đợi Kiểm Duyệt",
      "Quy trình Human-in-the-Loop để người kiểm duyệt duyệt lại các bình luận bị gắn cờ và ca Bias Watch.",
      "Human-in-the-Loop review queue for flagged comments and potential identity-bias cases.",
    ],
    eval: [
      "Evaluation & Bias Audit",
      "Đánh Giá & Thiên Kiến",
      "So sánh TF-IDF + Logistic Regression với DistilBERT và phân tích thiên kiến định danh (Identity Bias FPR).",
      "Compare TF-IDF + Logistic Regression against DistilBERT and audit identity-term false-positive rates.",
    ],
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function getSettings() {
    return {
      mode: $("modelMode").value,
      review_threshold: parseFloat($("reviewThr").value),
      block_threshold: parseFloat($("blockThr").value),
      blur: $("blurToggle").checked,
    };
  }

  function showToast(msg, type = "") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = msg;
    $("toastContainer").appendChild(el);
    setTimeout(() => el.remove(), 3800);
  }

  function updateQueueBadge(count) {
    $("navQueueBadge").textContent = count;
    $("queueCountChip").textContent = `${count} items · ${count} mục`;
  }

  function riskLabel(level) {
    return {
      safe: "🟢 Safe · An toàn",
      review: "🟡 Review · Cần duyệt",
      block: "🔴 High risk · Độc hại",
    }[level] || level;
  }

  function renderKpis(containerId, items) {
    const total = items.length;
    const safe = items.filter((i) => i.risk_level === "safe").length;
    const review = items.filter((i) => i.risk_level === "review").length;
    const block = items.filter((i) => i.risk_level === "block").length;
    const bias = items.filter((i) => i.bias_watch).length;
    const pct = total ? Math.round((safe / total) * 100) : 0;

    $(containerId).innerHTML = `
      <div class="kpi">
        <div class="kpi-label"><span class="kpi-en">Total Comments</span>Tổng bình luận</div>
        <div class="kpi-val">${total}</div>
        <div class="kpi-sub">Scanned · Đã quét</div>
      </div>
      <div class="kpi safe">
        <div class="kpi-label"><span class="kpi-en">Safe</span>An toàn</div>
        <div class="kpi-val">${safe}</div>
        <div class="kpi-sub">${pct}% visible · hiển thị</div>
      </div>
      <div class="kpi review">
        <div class="kpi-label"><span class="kpi-en">Needs Review</span>Cần kiểm duyệt</div>
        <div class="kpi-val">${review}</div>
        <div class="kpi-sub">Held · Tạm ẩn (Queue)</div>
      </div>
      <div class="kpi block">
        <div class="kpi-label"><span class="kpi-en">High Risk</span>Độc hại cao</div>
        <div class="kpi-val">${block}</div>
        <div class="kpi-sub">Auto-hidden · Tự động ẩn</div>
      </div>
      <div class="kpi bias">
        <div class="kpi-label"><span class="kpi-en">Bias Watch</span>Cảnh báo định danh</div>
        <div class="kpi-val">${bias}</div>
        <div class="kpi-sub">Identity term · Từ khóa</div>
      </div>
    `;
  }

  function renderCommentCard(item, opts = {}) {
    const pct = Math.max(0, Math.min(100, item.p_toxic * 100)).toFixed(1);
    const blurred = opts.blur && item.risk_level === "block" ? "blurred" : "";
    const biasBadge = item.bias_watch
      ? `<span class="badge bias">⚠️ Bias Watch (${esc((item.identity_groups || []).join(", "))})</span>`
      : "";
    const modelBadge =
      item.distilbert_prob !== null && item.baseline_prob !== null
        ? `<span class="badge model">DistilBERT ${item.distilbert_prob.toFixed(2)} · Baseline ${item.baseline_prob.toFixed(2)}</span>`
        : `<span class="badge model">${esc(item.model_used)}</span>`;
    const triggers = (item.trigger_terms || []).length
      ? ` · 🔎 <strong>${esc(item.trigger_terms.join(", "))}</strong>`
      : "";
    const actionEn = {
      safe: "Display normally",
      review: "Hold for moderator queue",
      block: "Auto-hide & warn author",
    }[item.risk_level] || "";
    const queueActions = opts.isQueue
      ? `<div class="q-actions">
           <button class="btn btn-safe btn-sm" data-decide="approve" data-id="${esc(item.id)}">✅ Approve · Duyệt</button>
           <button class="btn btn-danger btn-sm" data-decide="remove" data-id="${esc(item.id)}">🗑️ Remove · Xóa</button>
         </div>`
      : "";

    return `
      <article class="c-card ${item.risk_level}">
        <div class="c-top">
          <div>
            <span class="c-author">@${esc(item.author)}</span>
            <span class="c-meta">${esc(item.source)} · ${esc(item.timestamp || "")}</span>
          </div>
          <div class="badges">
            <span class="badge ${item.risk_level}">${riskLabel(item.risk_level)} · ${pct}%</span>
            ${biasBadge}
            ${modelBadge}
          </div>
        </div>
        <div class="prob-bar"><div class="prob-fill ${item.risk_level}" style="width:${pct}%"></div></div>
        <div class="c-body ${blurred}">${item.highlighted_html || esc(item.text)}</div>
        <div class="c-foot">
          <span>⚡ <strong>Action / Hành động:</strong> ${esc(item.action)} <span class="bi-en-inline">(${actionEn})</span>${triggers}</span>
          ${queueActions}
        </div>
      </article>
    `;
  }

  function exportItemsCsv(items, filename) {
    if (!items.length) return showToast("No data to export · Chưa có dữ liệu để xuất CSV.", "error");
    const headers = ["author", "source", "p_toxic", "risk_level", "bias_watch", "identity_groups", "trigger_terms", "distilbert_prob", "baseline_prob", "comment_text"];
    const csvCell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const lines = [headers.join(",")];
    for (const it of items) {
      lines.push([
        csvCell(it.author), csvCell(it.source), it.p_toxic, csvCell(it.risk_level),
        it.bias_watch, csvCell((it.identity_groups || []).join("; ")),
        csvCell((it.trigger_terms || []).join("; ")),
        it.distilbert_prob ?? "", it.baseline_prob ?? "", csvCell(it.text),
      ].join(","));
    }
    const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    return data;
  }

  // ---- Init Status ----
  async function loadStatus() {
    const data = await apiFetch("/api/status");
    const pill = $("modelStatusPill");
    if (data.is_demo_mode) {
      pill.className = "status-pill demo";
      pill.textContent = "Demo Heuristic Mode";
      $("demoBanner").classList.remove("hidden");
    } else {
      pill.className = "status-pill live";
      pill.textContent = `Ready · Sẵn sàng: ${data.available_models.join(" + ")}`;
      $("topModelChip").textContent = `Model: ${data.available_models.join(" + ")}`;
    }

    const sel = $("modelMode");
    sel.innerHTML = "";
    const opts = [];
    if (data.available_models.includes("distilbert") && data.available_models.includes("baseline")) {
      opts.push(["compare", "Compare · DistilBERT + Baseline"], ["distilbert", "DistilBERT only"], ["baseline", "Baseline only"]);
    } else if (data.available_models.includes("distilbert")) {
      opts.push(["distilbert", "DistilBERT"]);
    } else if (data.available_models.includes("baseline")) {
      opts.push(["baseline", "TF-IDF + Logistic Regression"]);
    } else {
      opts.push(["auto", "Demo Heuristic (no model / chưa có)"]);
    }
    for (const [val, label] of opts) {
      const o = document.createElement("option");
      o.value = val;
      o.textContent = label;
      sel.appendChild(o);
    }

    updateQueueBadge(data.queue_count);

    const wrap = $("sampleButtons");
    wrap.innerHTML = "";
    for (const s of data.samples) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-btn";
      btn.textContent = `📰 ${s.id} (${s.count})`;
      btn.addEventListener("click", () => runUrlScan({ sample_id: s.id }));
      wrap.appendChild(btn);
    }
  }

  // ---- URL Scanner ----
  function renderUrlList() {
    const { blur } = getSettings();
    const filtered = state.urlItems.filter((it) => {
      if (state.urlFilter === "all") return true;
      if (state.urlFilter === "bias") return it.bias_watch;
      return it.risk_level === state.urlFilter;
    });
    renderKpis("urlKpis", state.urlItems);
    $("urlCommentsList").innerHTML = filtered.length
      ? filtered.map((it) => renderCommentCard(it, { blur })).join("")
      : `<div class="empty-state">No comments match this filter · Không có bình luận nào khớp bộ lọc.</div>`;
  }

  async function runUrlScan(extra) {
    const btn = $("urlScanBtn");
    btn.disabled = true;
    btn.textContent = "⏳ Scanning… / Đang quét…";
    try {
      const s = getSettings();
      const data = await apiFetch("/api/scan-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          max_comments: parseInt($("urlMax").value || "25", 10),
          mode: s.mode,
          review_threshold: s.review_threshold,
          block_threshold: s.block_threshold,
          ...extra,
        }),
      });
      state.urlItems = data.items;
      $("urlResultTitle").textContent = data.title;
      $("urlResultMeta").textContent = `Source / Nguồn: ${data.source_type} · ${data.url} — ${data.note}`;
      $("urlResultsWrap").classList.remove("hidden");
      renderUrlList();
      updateQueueBadge(data.queue_count);
      showToast(
        data.enqueued > 0
          ? `Scanned ${data.items.length} comments · Queued ${data.enqueued} flagged! / Đã quét ${data.items.length}, chuyển ${data.enqueued} vào Hàng đợi.`
          : `Scanned ${data.items.length} comments. / Đã quét ${data.items.length} bình luận.`,
        "success"
      );
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "🔍 Scan · Quét ngay";
    }
  }

  // ---- Live Feed ----
  function renderLiveFeed() {
    const { blur } = getSettings();
    renderKpis("liveKpis", state.liveItems);
    $("liveCommentsList").innerHTML = state.liveItems.length
      ? state.liveItems.map((it) => renderCommentCard(it, { blur })).join("")
      : `<div class="empty-state">Bấm <strong>▶️ Stream 3 · Đổ mẫu</strong> hoặc gửi bình luận mới để xem hệ thống phân loại tức thì.<span class="sub-en">Click Stream 3 or post a new comment to see real-time auto-moderation.</span></div>`;
  }

  // ---- Queue ----
  async function loadQueue() {
    const data = await apiFetch("/api/queue");
    state.queue = data.queue;
    state.history = data.history;
    updateQueueBadge(data.queue.length);
    renderQueue();
  }

  function renderQueue() {
    $("queueList").innerHTML = state.queue.length
      ? state.queue.map((it) => renderCommentCard(it, { isQueue: true })).join("")
      : `<div class="empty-state">🎉 Queue is empty! · Hàng đợi hiện đang trống!</div>`;

    document.querySelectorAll("[data-decide]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          const data = await apiFetch(`/api/queue/${encodeURIComponent(btn.dataset.id)}/decide`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision: btn.dataset.decide }),
          });
          state.queue = data.queue;
          state.history = data.history;
          updateQueueBadge(data.queue.length);
          renderQueue();
          showToast(
            btn.dataset.decide === "approve"
              ? "Approved (False Positive) · Đã duyệt hiển thị."
              : "Removed (Confirmed Toxic) · Đã xóa bình luận độc hại.",
            "success"
          );
        } catch (err) {
          showToast(err.message, "error");
        }
      });
    });

    const tbody = $("historyTable").querySelector("tbody");
    tbody.innerHTML = state.history.length
      ? state.history
          .map(
            (h) => `<tr>
              <td>${esc(h.decided_at)}</td>
              <td>${esc(h.source)}</td>
              <td>@${esc(h.author)}</td>
              <td><strong>${(h.p_toxic * 100).toFixed(1)}%</strong></td>
              <td>${h.bias_watch ? '<span class="badge bias">Yes</span>' : "—"}</td>
              <td><span class="badge ${h.decision_code === "approve" ? "safe" : "block"}">${esc(h.decision)}</span></td>
              <td>${esc(h.text.slice(0, 110))}</td>
            </tr>`
          )
          .join("")
      : `<tr><td colspan="7" class="muted" style="text-align:center;">No decisions yet · Chưa có quyết định nào trong phiên này.</td></tr>`;
  }

  // ---- Evaluation ----
  async function loadEvaluation() {
    if (state.evalLoaded) return;
    const data = await apiFetch("/api/evaluation");
    state.evalLoaded = true;
    $("evalSourceNote").innerHTML = data.is_live_results
      ? "📂 Live results loaded from <code>results/</code> · Đang đọc số liệu trực tiếp từ thư mục <code>results/</code>."
      : "ℹ️ Using <code>README.md</code> fallback metrics · Chưa tìm thấy <code>results/metrics.json</code> (chạy <code>python -m src.evaluate</code> để cập nhật động).";

    const mainModel = data.metrics.distilbert || data.metrics.baseline;
    const mainLabel = data.metrics.distilbert ? "DistilBERT" : "Baseline";
    if (mainModel) {
      $("evalKpis").innerHTML = `
        <div class="kpi"><div class="kpi-label"><span class="kpi-en">${mainLabel} Macro-F1</span>Macro-F1 (${mainLabel})</div><div class="kpi-val">${mainModel.macro_f1.toFixed(4)}</div><div class="kpi-sub">Primary metric · Chỉ số chính</div></div>
        <div class="kpi"><div class="kpi-label"><span class="kpi-en">${mainLabel} ROC-AUC</span>ROC-AUC (${mainLabel})</div><div class="kpi-val">${mainModel.roc_auc.toFixed(4)}</div><div class="kpi-sub">Separability · Phân tách 2 lớp</div></div>
        <div class="kpi review"><div class="kpi-label"><span class="kpi-en">False Negatives</span>Bỏ sót (FN)</div><div class="kpi-val">${mainModel.fn.toLocaleString()}</div><div class="kpi-sub">Missed toxic · Toxic đoán nhầm</div></div>
        <div class="kpi block"><div class="kpi-label"><span class="kpi-en">False Positives</span>Báo nhầm (FP)</div><div class="kpi-val">${mainModel.fp.toLocaleString()}</div><div class="kpi-sub">Clean flagged · Sạch đoán nhầm</div></div>
      `;
    }

    $("evalMetricsTable").querySelector("tbody").innerHTML = Object.entries(data.metrics)
      .map(
        ([name, m]) => `<tr>
          <td><strong>${esc(name)}</strong></td>
          <td>${m.macro_f1.toFixed(4)}</td>
          <td>${m.roc_auc.toFixed(4)}</td>
          <td>${m.toxic_f1.toFixed(4)}</td>
          <td>${m.fn.toLocaleString()}</td>
          <td>${m.fp.toLocaleString()}</td>
        </tr>`
      )
      .join("");

    const maxFpr = Math.max(...data.bias.map((r) => Math.max(r.baseline || 0, r.distilbert || 0)), 1);
    const hasBertBias = data.bias.some((r) => typeof r.distilbert === "number");
    $("biasChart").innerHTML = `
      <div class="muted" style="display:flex; gap:1rem; font-size:0.76rem; margin-bottom:0.2rem;">
        <span><strong style="color:#f87171;">■</strong> Baseline</span>
        ${hasBertBias ? '<span><strong style="color:#4f46e5;">■</strong> DistilBERT</span>' : ""}
      </div>
      ${data.bias
        .map((r) => {
          const wb = ((r.baseline || 0) / maxFpr) * 100;
          const wd = ((r.distilbert || 0) / maxFpr) * 100;
          const textVal = hasBertBias
            ? `${(r.baseline ?? 0).toFixed(1)}% vs ${(r.distilbert ?? 0).toFixed(1)}% (n=${r.n_nontoxic ?? "?"})`
            : `${(r.baseline ?? 0).toFixed(1)}% (n=${r.n_nontoxic ?? "?"})`;
          return `<div class="bias-item">
            <div class="bias-label"><strong>${esc(r.group)}</strong><span class="muted">${textVal}</span></div>
            <div class="bias-bars">
              <div class="bias-bar base" style="width:${wb}%"></div>
              ${hasBertBias ? `<div class="bias-bar bert" style="width:${wd}%"></div>` : ""}
            </div>
          </div>`;
        })
        .join("")}
    `;

    if (data.figures && data.figures.length) {
      $("evalFiguresWrap").classList.remove("hidden");
      $("evalFigures").innerHTML = data.figures
        .map((f) => `<figure><img src="${esc(f.url)}" alt="${esc(f.name)}" /><figcaption>${esc(f.name)}</figcaption></figure>`)
        .join("");
    }
  }

  // ---- Wire Events ----
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const view = btn.dataset.view;
      const [enTitle, viTitle, viSub, enSub] = VIEW_META[view];
      document.querySelectorAll(".nav-item").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
      $("pageTitle").innerHTML = `<span class="bi-en">${enTitle}</span>${viTitle}`;
      $("pageSubtitle").innerHTML = `${viSub}<span class="sub-en">${enSub}</span>`;
      if (view === "queue") loadQueue();
      if (view === "eval") loadEvaluation();
    });
  });

  $("reviewThr").addEventListener("input", () => { $("reviewThrVal").textContent = parseFloat($("reviewThr").value).toFixed(2); });
  $("blockThr").addEventListener("input", () => { $("blockThrVal").textContent = parseFloat($("blockThr").value).toFixed(2); });
  $("blurToggle").addEventListener("change", () => { renderUrlList(); renderLiveFeed(); });

  $("themeToggle").addEventListener("click", () => {
    const html = document.documentElement;
    const isDark = html.getAttribute("data-theme") === "dark";
    html.setAttribute("data-theme", isDark ? "light" : "dark");
    $("themeToggle").textContent = isDark ? "🌙 Dark Mode · Giao diện tối" : "☀️ Light Mode · Giao diện sáng";
  });

  $("urlForm").addEventListener("submit", (e) => {
    e.preventDefault();
    runUrlScan({ url: $("urlInput").value.trim() });
  });

  document.querySelectorAll("#urlFilters .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll("#urlFilters .pill").forEach((p) => p.classList.toggle("active", p === pill));
      state.urlFilter = pill.dataset.filter;
      renderUrlList();
    });
  });

  $("urlExportBtn").addEventListener("click", () => exportItemsCsv(state.urlItems, "url_moderation_report.csv"));
  $("csvExportBtn").addEventListener("click", () => exportItemsCsv(state.csvItems, "csv_moderation_report.csv"));

  $("liveForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("liveInput").value.trim();
    if (!text) return;
    try {
      const s = getSettings();
      const data = await apiFetch("/api/analyze-text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, author: "you", mode: s.mode, review_threshold: s.review_threshold, block_threshold: s.block_threshold }),
      });
      state.liveItems.unshift(data.item);
      $("liveInput").value = "";
      updateQueueBadge(data.queue_count);
      const fb = $("liveFeedback");
      fb.className = `feedback-bar ${data.item.risk_level}`;
      fb.textContent =
        data.item.risk_level === "block"
          ? "🚫 Auto-hidden: High toxicity risk detected. / Bình luận độc hại cao đã bị tự động ẩn."
          : data.item.risk_level === "review"
          ? "⏳ Sent to Queue for review. / Bình luận đã gắn cờ Cần kiểm duyệt và chuyển vào Hàng đợi."
          : "✅ Safe: Published immediately. / Bình luận an toàn và đã hiển thị ngay.";
      renderLiveFeed();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("streamBtn").addEventListener("click", async () => {
    try {
      const s = getSettings();
      const data = await apiFetch("/api/stream-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ count: 3, mode: s.mode, review_threshold: s.review_threshold, block_threshold: s.block_threshold }),
      });
      state.liveItems = [...data.items.reverse(), ...state.liveItems];
      updateQueueBadge(data.queue_count);
      renderLiveFeed();
      if (data.enqueued > 0) showToast(`Queued ${data.enqueued} flagged comments! / Chuyển ${data.enqueued} bình luận vào Hàng đợi.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("clearFeedBtn").addEventListener("click", () => {
    state.liveItems = [];
    $("liveFeedback").classList.add("hidden");
    renderLiveFeed();
  });

  $("csvFile").addEventListener("change", () => {
    const f = $("csvFile").files[0];
    $("csvFileName").textContent = f ? `Selected / Đã chọn: ${f.name}` : "Drop or select a .csv file · Chọn hoặc kéo thả file .csv";
  });

  $("csvForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = $("csvFile").files[0];
    if (!f) return showToast("Please select a CSV file first! · Vui lòng chọn file CSV trước!", "error");
    const s = getSettings();
    const fd = new FormData();
    fd.append("file", f);
    fd.append("max_rows", $("csvMaxRows").value || "100");
    fd.append("mode", s.mode);
    fd.append("review_threshold", s.review_threshold);
    fd.append("block_threshold", s.block_threshold);
    const btn = $("csvScanBtn");
    btn.disabled = true;
    btn.textContent = "⏳ Scanning… / Đang quét…";
    try {
      const data = await apiFetch("/api/scan-csv", { method: "POST", body: fd });
      state.csvItems = data.items;
      updateQueueBadge(data.queue_count);
      $("csvResultsWrap").classList.remove("hidden");
      renderKpis("csvKpis", data.items);
      const total = Math.max(data.summary.total, 1);
      $("csvChart").innerHTML = [
        ["safe", "🟢 Safe · An toàn", data.summary.safe],
        ["review", "🟡 Review · Cần duyệt", data.summary.review],
        ["block", "🔴 High risk · Độc hại", data.summary.block],
      ]
        .map(
          ([cls, lbl, n]) => `<div class="hbar-row">
            <span>${lbl}</span>
            <div class="hbar-track"><div class="hbar-fill ${cls}" style="width:${(n / total) * 100}%"></div></div>
            <strong>${n}</strong>
          </div>`
        )
        .join("");

      $("csvTable").querySelector("tbody").innerHTML = data.items
        .map(
          (it, idx) => `<tr>
            <td>${idx + 1}</td>
            <td><strong>${(it.p_toxic * 100).toFixed(1)}%</strong></td>
            <td><span class="badge ${it.risk_level}">${riskLabel(it.risk_level)}</span></td>
            <td>${it.bias_watch ? '<span class="badge bias">Bias Watch</span>' : "—"}</td>
            <td>${it.highlighted_html || esc(it.text)}</td>
          </tr>`
        )
        .join("");
      showToast(`Scanned ${data.items.length} rows from '${data.text_column}'! / Đã quét ${data.items.length} dòng.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "🚀 Scan CSV · Bắt đầu quét";
    }
  });

  loadStatus().catch((err) => showToast(`Status error / Lỗi tải trạng thái: ${err.message}`, "error"));
})();
