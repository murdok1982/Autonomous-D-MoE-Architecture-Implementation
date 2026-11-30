"use strict";

const state = {
  snapshot: null,
  timer: null,
  activePanel: "overview",
  inFlight: false,
  connected: false,
  lastError: null,
};

const SVG_NS = "http://www.w3.org/2000/svg";

const PANEL_LABELS = {
  overview: "Overview",
  topology: "Topology",
  lifecycle: "Lifecycle",
  evolution: "Evolution",
  continual: "Continual",
  routing: "Routing",
  memory: "Memory",
  models: "Models",
  security: "Security",
  observability: "Observability",
};

const ROUTING_RE = /router|routing|expert_util|imbalance|entropy/i;
const CONTINUAL_RE = /forget|retention|bwt|fwt|continual/i;

const $ = (selector, root = document) => root.querySelector(selector);

function el(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(options)) {
    if (value === undefined || value === null) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "title") node.title = value;
    else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
    else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2).toLowerCase(), value);
    else node.setAttribute(key, value);
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function icon(name, className = "icon") {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", className);
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("focusable", "false");
  const use = document.createElementNS(SVG_NS, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

function clear(node) {
  while (node && node.firstChild) node.removeChild(node.firstChild);
}

function emptyState({ icon: iconName = "inbox", title, detail, action } = {}) {
  const nodes = [el("span", { class: "empty-icon" }, [icon(iconName)])];
  nodes.push(el("p", { class: "empty-title", text: title || "No data in this snapshot" }));
  if (detail) nodes.push(el("p", { class: "empty-detail", text: detail }));
  if (action) {
    nodes.push(el("button", { class: "button button--small", type: "button", onClick: action.onClick || refresh }, [
      icon("refresh"),
      el("span", { text: action.label || "Refresh snapshot" }),
    ]));
  }
  return el("div", { class: "empty" }, nodes);
}

function fmt(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (typeof value === "number") {
    if (Number.isInteger(value)) return value.toLocaleString();
    return value.toLocaleString(undefined, { maximumFractionDigits: digits });
  }
  return String(value);
}

function pct(value) {
  if (value === null || value === undefined) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  const percent = number * 100;
  if (percent === 0) return "0%";
  const digits = Math.abs(percent) >= 10 ? 1 : Math.abs(percent) >= 1 ? 2 : 3;
  return `${percent.toFixed(digits)}%`;
}

function bytes(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let amount = number;
  let index = 0;
  while (amount >= 1024 && index < units.length - 1) {
    amount /= 1024;
    index += 1;
  }
  const digits = index === 0 ? 0 : amount >= 100 ? 0 : 1;
  return `${amount.toFixed(digits)} ${units[index]}`;
}

function short(value, length = 22) {
  const text = String(value ?? "—");
  return text.length > length ? `${text.slice(0, length)}…` : text;
}

function clock(iso) {
  const match = /T(\d{2}:\d{2}:\d{2})/.exec(String(iso || ""));
  return match ? `${match[1]}Z` : "—";
}

function plural(count, singular, pluralForm) {
  return `${fmt(count)} ${count === 1 ? singular : pluralForm || `${singular}s`}`;
}

function badge(text, tone = "neutral") {
  return el("span", { class: `badge is-${tone}`, text });
}

function stateBadge(value) {
  const label = value ?? "UNKNOWN";
  const tone = label === "ACTIVE" || label === "APPROVED"
    ? "ok"
    : label === "DEGRADED" || label === "TRAINING"
      ? "warn"
      : label === "CANDIDATE" || label === "SHADOW_VALIDATION"
        ? "violet"
        : "neutral";
  return badge(label, tone);
}

function kv(pairs) {
  const node = el("dl", { class: "kv" });
  for (const [key, value] of pairs) {
    const dd = el("dd", { class: "value" });
    if (value instanceof Node) dd.append(value);
    else dd.textContent = value === null || value === undefined || value === "" ? "—" : String(value);
    node.append(el("div", { class: "kv-row" }, [el("dt", { text: key }), dd]));
  }
  return node;
}

function stat(label, value, note, options = {}) {
  const valueClass = ["stat-value", options.id ? "is-id" : "", options.tone || ""]
    .filter(Boolean)
    .join(" ");
  return el("article", { class: `stat${options.wide ? " stat--wide" : ""}`, role: "listitem" }, [
    el("span", { class: "stat-label", text: label }),
    el("strong", { class: valueClass, text: String(value), title: options.title || null }),
    note ? el("div", { class: "stat-note", text: note }) : null,
  ]);
}

function barRow(label, ratio, valueText, tone = "") {
  const numeric = Number(ratio);
  const clamped = Number.isFinite(numeric) ? Math.max(0, Math.min(1, numeric)) : 0;
  const fill = el("div", { class: `bar-fill${tone ? ` ${tone}` : ""}` });
  fill.style.width = `${(clamped * 100).toFixed(2)}%`;
  if (clamped === 0) fill.style.minWidth = "0";
  return el("div", { class: "bar-row", title: `${label}: ${valueText}` }, [
    el("span", { class: "bar-label", text: label }),
    el("div", { class: "bar-track", "aria-hidden": "true" }, [fill]),
    el("span", { class: "bar-value", text: valueText }),
  ]);
}

function table(headers, rows, options = {}) {
  if (!rows.length) {
    return emptyState({
      icon: options.emptyIcon || "inbox",
      title: options.emptyTitle || "No records available",
      detail: options.emptyDetail,
      action: options.emptyAction === null ? null : options.emptyAction || { label: "Refresh snapshot" },
    });
  }
  const caption = options.caption || headers.join(", ");
  const head = el("tr", { role: "row" }, headers.map((header) => el("th", { scope: "col", role: "columnheader", text: header })));
  const body = el("tbody", { role: "rowgroup" }, rows.map((row) => el("tr", { role: "row" }, row.map((cell, index) => {
    const label = headers[index];
    return cell instanceof Node
      ? el("td", { role: "cell", "data-label": label }, [cell])
      : el("td", { class: "mono", role: "cell", "data-label": label, text: fmt(cell) });
  }))));
  return el("div", { class: "table-scroll" }, [
    el("table", { class: options.wide ? "table--wide" : null, role: "table" }, [
      el("caption", { class: "sr-only", text: caption }),
      el("thead", { role: "rowgroup" }, [head]),
      body,
    ]),
  ]);
}

function section(title, content, note) {
  const children = [el("h3", { text: title })];
  if (note) children.push(el("p", { class: "muted", text: note }));
  children.push(content);
  return el("article", { class: "card" }, children);
}

function setMeta(id, text) {
  const node = $(`#${id}`);
  if (node) node.textContent = text;
}

function metricBars(metrics, predicate, options = {}) {
  const gauges = Object.entries(metrics.gauges || {}).filter(([name]) => predicate(name));
  const histograms = Object.entries(metrics.histograms || {}).filter(([name]) => predicate(name));
  const entries = [
    ...gauges.map(([name, value]) => ({ name, value, kind: "gauge" })),
    ...histograms.map(([name, stats]) => ({ name, value: stats.p95, kind: "histogram" })),
  ];
  if (!entries.length) {
    return emptyState({
      icon: options.emptyIcon || "pulse",
      title: options.emptyTitle || "No matching metrics",
      detail: options.emptyDetail || "The registry has not recorded a signal in this group for the current snapshot.",
      action: options.emptyAction === null ? null : options.emptyAction || { label: "Refresh snapshot" },
    });
  }
  const max = Math.max(...entries.map((entry) => Math.abs(Number(entry.value) || 0)), 1e-9);
  const bars = el("div", { class: "bars" });
  for (const entry of entries.slice(0, 24)) {
    const value = Number(entry.value) || 0;
    bars.append(barRow(
      short(entry.name, 30),
      Math.abs(value) / max,
      fmt(value, 4),
      entry.kind === "histogram" ? "is-teal" : "",
    ));
  }
  const note = options.note || "Bar length is relative to the largest value in this group; labels show exact values.";
  const truncated = entries.length > 24 ? ` Showing 24 of ${entries.length} series.` : "";
  return el("div", {}, [bars, el("p", { class: "bars-note", text: `${note}${truncated}` })]);
}

function payloadSummary(payload) {
  const container = document.createDocumentFragment();
  const entries = Object.entries(payload || {});
  entries.slice(0, 4).forEach(([key, value], index) => {
    if (index) container.append(el("span", { class: "payload-sep", "aria-hidden": "true", text: "·" }));
    container.append(el("span", { class: "payload-pair" }, [
      el("span", { class: "payload-key", text: `${key} = ` }),
      el("span", { class: "payload-val", text: formatPayloadValue(value) }),
    ]));
  });
  if (entries.length > 4) container.append(el("span", { class: "payload-more", text: `+${entries.length - 4}` }));
  if (!entries.length) container.append(el("span", { class: "payload-more", text: "no payload" }));
  return container;
}

function formatPayloadValue(value) {
  if (value === null) return "null";
  if (Array.isArray(value)) return value.length ? value.map((item) => short(item, 20)).join(", ") : "[]";
  if (typeof value === "object") return short(JSON.stringify(value), 48);
  return short(value, 64);
}

function renderOverview(snapshot) {
  const runtime = snapshot.runtime || {};
  const versions = runtime.versions || {};
  const genome = snapshot.genome || {};
  const memory = snapshot.memory || {};
  const metrics = snapshot.metrics || {};
  const events = snapshot.events || [];
  const chain = snapshot.audit_chain;
  const versionList = Object.values(versions);

  const stats = $("#overview-stats");
  if (stats) {
    clear(stats);
    const expertTotal = genome.total ?? 0;
    const activeExperts = (genome.by_state || {}).ACTIVE ?? 0;
    stats.append(
      stat("Active model", runtime.active_version || "none", `${plural(versionList.length, "retained version")}`, {
        wide: true,
        id: true,
        title: runtime.active_version || "no active version",
      }),
      stat("Active experts", fmt(activeExperts), `${plural(expertTotal, "genome")} total`),
      stat("L1 pressure", pct(memory.l1_pressure), `${fmt(memory.resident)} resident / ${plural(memory.entries, "entry", "entries")}`),
      stat("Promotions", fmt(runtime.promotions ?? 0), `${plural(runtime.rollbacks ?? 0, "rollback")} · ${fmt(runtime.rejected_promotions ?? 0)} rejected`),
      stat("Audit events", fmt(events.length), chain && chain.valid ? "chain valid" : "chain unverified", {
        tone: chain ? (chain.valid ? "is-ok" : "is-danger") : "",
      }),
    );
  }

  const runtimeNode = $("#overview-runtime");
  if (runtimeNode) {
    clear(runtimeNode);
    runtimeNode.append(kv([
      ["Active version", runtime.active_version || "none"],
      ["Shadow comparisons", fmt(runtime.shadow_comparisons ?? 0)],
      ["Training candidates", fmt(versionList.filter((version) => version.state === "CANDIDATE").length)],
      ["Draining", fmt(versionList.filter((version) => version.state === "DRAINING").length)],
      ["Metrics", `${plural(Object.keys(metrics.counters || {}).length, "counter")} · ${plural(Object.keys(metrics.gauges || {}).length, "gauge")}`],
    ]));
  }

  const auditNode = $("#overview-audit");
  if (auditNode) {
    clear(auditNode);
    auditNode.append(kv([
      ["Chain status", chain ? badge(chain.valid ? "valid" : "broken", chain.valid ? "ok" : "danger") : badge("not provided", "neutral")],
      ["Errors", chain && chain.errors && chain.errors.length ? String(chain.errors.length) : "0"],
      ["Generated", el("time", { datetime: snapshot.generated_at || "", text: snapshot.generated_at || "—" })],
      ["Schema", snapshot.schema_version === undefined ? "—" : `v${snapshot.schema_version}`],
    ]));
  }

  const feed = $("#overview-events");
  if (feed) {
    clear(feed);
    if (!events.length) {
      feed.append(emptyState({
        icon: "inbox",
        title: "No audit events recorded",
        detail: "The audit chain is empty. Events appear here as the runtime registers genomes and promotes versions.",
        action: { label: "Refresh snapshot" },
      }));
    }
    for (const event of events.slice().reverse().slice(0, 12)) {
      const payloadJson = JSON.stringify(event.payload || {});
      feed.append(el("div", { class: "event-row" }, [
        el("div", { class: "event-head" }, [
          el("span", { class: "event-type", text: event.event_type || "event" }),
          el("span", { class: "event-actor", text: event.actor || "unknown" }),
          el("time", { class: "event-time", datetime: event.timestamp || "", text: clock(event.timestamp) }),
        ]),
        el("p", { class: "event-payload", title: short(payloadJson, 320) }, [payloadSummary(event.payload)]),
      ]));
    }
  }

  setGeneratedAt(snapshot.generated_at);
}

function renderTopology(snapshot) {
  const genome = snapshot.genome || {};
  const experts = genome.experts || [];
  setMeta("topology-count", plural(experts.length, "expert"));

  const lineageNode = $("#topology-lineage");
  if (lineageNode) {
    clear(lineageNode);
    if (!experts.length) {
      lineageNode.append(emptyState({
        icon: "network",
        title: "No expert genomes registered",
        detail: "Lineage appears once the genome manager registers a first expert or derives a child genome.",
        action: { label: "Refresh snapshot" },
      }));
    } else {
      const sorted = experts.slice().sort((a, b) => (a.generation - b.generation) || String(a.expert_id).localeCompare(String(b.expert_id)));
      for (const expert of sorted) {
        lineageNode.append(el("div", { class: "lineage-row" }, [
          el("span", { class: "lineage-depth", text: `G${expert.generation ?? 0}` }),
          el("span", { class: "lineage-id", text: expert.expert_id || "unknown expert" }),
          el("span", { class: "lineage-parents", text: (expert.parent_ids || []).length ? `← ${expert.parent_ids.map((id) => short(id, 26)).join(", ")}` : "root" }),
        ]));
      }
      const lineage = genome.lineage || {};
      const parentLinks = Object.values(lineage.parents || {}).reduce((sum, list) => sum + (Array.isArray(list) ? list.length : 0), 0);
      const childLinks = Object.values(lineage.children || {}).reduce((sum, list) => sum + (Array.isArray(list) ? list.length : 0), 0);
      lineageNode.append(el("p", { class: "lineage-summary" }, [
        el("span", {}, ["parent links ", el("strong", { text: fmt(parentLinks) })]),
        el("span", {}, ["child links ", el("strong", { text: fmt(childLinks) })]),
        el("span", {}, ["generations ", el("strong", { text: fmt(maxGeneration(experts)) })]),
      ]));
    }
  }

  const tableNode = $("#topology-table");
  if (tableNode) {
    clear(tableNode);
    tableNode.append(table(["Expert", "Domain", "Generation", "State", "Parents", "Version"], experts.map((expert) => [
      el("span", { class: "mono", text: short(expert.expert_id, 34), title: expert.expert_id || "" }),
      expert.domain ?? "—",
      expert.generation ?? 0,
      stateBadge(expert.lifecycle_state),
      (expert.parent_ids || []).length,
      expert.version ?? 1,
    ]), {
      caption: "Expert inventory with lineage generation, lifecycle state and version",
      wide: true,
      emptyTitle: "No expert inventory",
      emptyDetail: "The snapshot exposes a genome section but no expert records.",
      emptyAction: { label: "Refresh snapshot" },
    }));
  }
}

function maxGeneration(experts) {
  return experts.reduce((max, expert) => Math.max(max, Number(expert.generation) || 0), 0);
}

function renderLifecycle(snapshot) {
  const genome = snapshot.genome || {};
  const experts = genome.experts || [];
  setMeta("lifecycle-count", plural(experts.length, "expert"));

  const statesNode = $("#lifecycle-states");
  if (statesNode) {
    clear(statesNode);
    for (const [name, count] of Object.entries(genome.by_state || {})) {
      const numeric = Number(count) || 0;
      const classes = ["state-chip"];
      if (numeric === 0) classes.push("is-zero");
      if (name === "ACTIVE" && numeric > 0) classes.push("is-hot");
      statesNode.append(el("div", { class: classes.join(" ") }, [
        el("strong", { text: fmt(numeric) }),
        el("span", { text: name, title: name }),
      ]));
    }
  }

  const list = $("#lifecycle-list");
  if (list) {
    clear(list);
    if (!experts.length) {
      list.append(emptyState({
        icon: "branch",
        title: "No lifecycle records",
        detail: "No expert genome has entered the lifecycle state machine for this snapshot.",
        action: { label: "Refresh snapshot" },
      }));
      return;
    }
    for (const expert of experts) {
      const history = expert.evaluation_history || [];
      const evaluation = history.length ? history[history.length - 1] : null;
      list.append(el("article", { class: "expert-card" }, [
        el("header", {}, [
          el("span", { class: "expert-id", text: short(expert.expert_id, 32), title: expert.expert_id || "" }),
          stateBadge(expert.lifecycle_state),
        ]),
        el("div", { class: "expert-meta" }, [
          el("span", { text: `domain ${expert.domain ?? "—"}` }),
          el("span", { text: `gen ${expert.generation ?? 0}` }),
          el("span", { text: plural((expert.mutations || []).length, "mutation") }),
          el("span", { text: plural(history.length, "eval") }),
        ]),
        evaluation
          ? el("p", { class: "expert-eval" }, [
            el("span", { text: `${evaluation.dataset_id}@${evaluation.dataset_version}: ` }),
            badge(evaluation.passed ? "passed" : "failed", evaluation.passed ? "ok" : "danger"),
          ])
          : null,
      ]));
    }
  }
}

function renderEvolution(snapshot) {
  const node = $("#evolution-content");
  if (!node) return;
  clear(node);
  const extra = (snapshot.extra || {}).evolution;
  if (!extra) {
    setMeta("evolution-meta", "not provided");
    node.append(section("Meta-learning", emptyState({
      icon: "trend",
      title: "Evolution snapshot not attached",
      detail: "The control plane did not include extra.evolution in this snapshot. The dashboard never synthesises strategy data.",
      action: { label: "Refresh snapshot" },
    })));
    return;
  }
  setMeta("evolution-meta", "attached");
  const meta = extra.strategy_selector || {};
  const strategies = Object.entries(meta.strategies || {});
  const rows = strategies.map(([name, stats]) => [
    el("span", { class: "mono", text: name }),
    stats.pulls,
    fmt(stats.mean_reward, 4),
    fmt(stats.total_reward, 4),
  ]);
  node.append(section("Strategy bandit", table(["Strategy", "Pulls", "Mean reward", "Total"], rows, {
    caption: "Meta-learning strategy bandit statistics",
    wide: true,
    emptyTitle: "No strategy pulls recorded",
    emptyDetail: "The strategy selector is attached but has not recorded a pull yet.",
  }), `selector: ${meta.strategy || "ucb"} · pulls: ${meta.total_pulls ?? 0}`));

  const config = extra.config || {};
  node.append(section("Evolution policy", kv([
    ["Max operations / cycle", fmt(config.max_operations_per_cycle)],
    ["Quarantine cycles", fmt(config.prune_quarantine_cycles)],
    ["Split min gain", fmt(config.split_min_gain, 4)],
    ["Mutation max delta", fmt(config.mutation_max_relative_delta, 4)],
  ])));
}

function countMetrics(metrics, pattern) {
  const gauges = Object.keys(metrics.gauges || {}).filter((name) => pattern.test(name));
  const histograms = Object.keys(metrics.histograms || {}).filter((name) => pattern.test(name));
  return gauges.length + histograms.length;
}

function renderContinual(snapshot) {
  const node = $("#continual-content");
  if (!node) return;
  clear(node);
  const metrics = snapshot.metrics || {};
  setMeta("continual-count", plural(countMetrics(metrics, CONTINUAL_RE), "signal"));

  node.append(section("Forgetting & retention signals", metricBars(metrics, (name) => CONTINUAL_RE.test(name), {
    emptyTitle: "No continual-learning signals",
    emptyDetail: "No gauge or histogram name matches forgetting, retention, BWT, FWT or continual in this snapshot.",
    emptyIcon: "repeat",
    note: "Bar length is relative to the largest continual signal in this snapshot; labels show exact values.",
  })));

  const experiments = snapshot.experiments || [];
  const continual = experiments.filter((item) => CONTINUAL_RE.test(JSON.stringify(item.metrics || {})));
  setMeta("continual-count", `${plural(countMetrics(metrics, CONTINUAL_RE), "signal")} · ${plural(continual.length, "run")}`);
  node.append(section("Continual experiments", table(
    ["Experiment", "Seed", "Status", "Forgetting"],
    continual.slice(-20).map((item) => [
      el("span", { class: "mono", text: short(item.experiment_id, 18), title: item.experiment_id || "" }),
      item.seed ?? "—",
      item.validation_status ?? "—",
      fmt((item.metrics || {}).forgetting, 4),
    ]),
    {
      caption: "Continual-learning experiments with forgetting metrics",
      wide: true,
      emptyTitle: "No continual-learning runs",
      emptyDetail: "No experiment in this snapshot reports a forgetting metric. Runs appear here once the trainer logs one.",
      emptyAction: { label: "Refresh snapshot" },
    },
  )));
}

function renderRouting(snapshot) {
  const node = $("#routing-content");
  if (!node) return;
  clear(node);
  const metrics = snapshot.metrics || {};
  setMeta("routing-count", plural(countMetrics(metrics, ROUTING_RE), "signal"));
  node.append(section("Routing distribution", metricBars(metrics, (name) => ROUTING_RE.test(name), {
    emptyTitle: "No routing signals",
    emptyDetail: "No router, routing, utilisation, imbalance or entropy metric is present in this snapshot.",
    emptyIcon: "route",
    note: "Bar length is relative to the largest routing signal in this snapshot; labels show exact values.",
  })));
}

function renderMemory(snapshot) {
  const node = $("#memory-content");
  if (!node) return;
  clear(node);
  const memory = snapshot.memory || {};
  if (!Object.keys(memory).length) {
    setMeta("memory-meta", "not attached");
    node.append(section("Memory hierarchy", emptyState({
      icon: "chip",
      title: "Memory manager not attached",
      detail: "The snapshot contains no memory section, so residency pressure cannot be reported.",
      action: { label: "Refresh snapshot" },
    })));
    return;
  }
  setMeta("memory-meta", `${plural(memory.entries, "entry", "entries")} · L1/L2`);

  const l1 = Number(memory.l1_pressure) || 0;
  const l2 = Number(memory.l2_pressure) || 0;
  const content = el("div", {}, [
    el("div", { class: "bars" }, [
      barRow(`L1 resident · ${pct(l1)}`, l1, `${bytes(memory.l1_used_bytes)} / ${bytes(memory.l1_budget_bytes)}`, l1 > 0.85 ? "is-danger" : ""),
      barRow(`L2 host cache · ${pct(l2)}`, l2, `${bytes(memory.l2_used_bytes)} / ${bytes(memory.l2_budget_bytes)}`, "is-teal"),
    ]),
    el("p", { class: "bars-note", text: "Pressure is the fraction of the tier budget in use; bar length is absolute, not relative." }),
  ]);
  node.append(section("Hierarchy pressure", content));
  node.append(section("Transfer activity", kv([
    ["Entries", fmt(memory.entries)],
    ["Resident", fmt(memory.resident)],
    ["Leased", fmt(memory.leased)],
    ["Loads", fmt(memory.loads)],
    ["Evictions", fmt(memory.evictions)],
    ["Rejections", fmt(memory.rejections)],
    ["Tier L1/L2/L3", `${fmt((memory.tiers || {}).L1)} / ${fmt((memory.tiers || {}).L2)} / ${fmt((memory.tiers || {}).L3)}`],
  ])));
}

function renderModels(snapshot) {
  const node = $("#models-content");
  if (!node) return;
  clear(node);
  const models = snapshot.models || [];
  setMeta("models-count", plural(models.length, "model"));
  node.append(table(["Model", "Version", "Status", "Manifest", "Signature", "Created"], models.map((model) => [
    el("span", { class: "mono", text: short(model.model_id, 26), title: model.model_id || "" }),
    model.version ?? "—",
    badge(model.status ?? "UNKNOWN", model.status === "ACTIVE" ? "ok" : model.status === "APPROVED" ? "violet" : "neutral"),
    model.manifest_verified ? badge("verified", "ok") : badge("unverified", "warn"),
    model.signature_verified ? badge("valid", "ok") : badge("unsigned", "neutral"),
    short(model.created_at, 20),
  ]), {
    caption: "Registered model artifacts, verification status and creation time",
    wide: true,
    emptyTitle: "No models registered",
    emptyDetail: "The model registry is empty for this snapshot. Artifacts appear here after a version is registered and verified.",
    emptyAction: { label: "Refresh snapshot" },
  }));
}

function renderSecurity(snapshot) {
  const node = $("#security-content");
  if (!node) return;
  clear(node);
  const chain = snapshot.audit_chain;
  const models = snapshot.models || [];
  const events = snapshot.events || [];
  const alerts = events.filter((event) => /security|alert|policy/i.test(event.event_type || ""));
  setMeta("security-meta", `${plural(events.length, "event")} · ${plural(alerts.length, "alert")}`);

  node.append(section("Audit chain", kv([
    ["Valid", chain ? badge(chain.valid ? "valid" : "broken", chain.valid ? "ok" : "danger") : badge("not provided", "neutral")],
    ["Errors", chain && (chain.errors || []).length ? String(chain.errors.length) : "0"],
    ["Events", fmt(events.length)],
  ])));

  node.append(section("Artifact provenance", table(
    ["Model", "Version", "Manifest", "Signature"],
    models.map((model) => [
      el("span", { class: "mono", text: short(model.model_id, 26), title: model.model_id || "" }),
      model.version ?? "—",
      model.manifest_verified ? badge("verified", "ok") : badge("unverified", "warn"),
      model.signature_verified ? badge("valid", "ok") : badge("unsigned", "neutral"),
    ]),
    {
      caption: "Artifact provenance verification for registered models",
      wide: true,
      emptyTitle: "No artifacts to verify",
      emptyDetail: "No model artifact is registered, so there is no manifest or signature to report.",
    },
  )));

  node.append(section("Security events", table(
    ["Type", "Actor", "Payload"],
    alerts.slice(-20).map((event) => [
      el("span", { class: "mono", text: event.event_type || "event" }),
      event.actor ?? "—",
      short(JSON.stringify(event.payload || {}), 90),
    ]),
    {
      caption: "Events whose type mentions security, alert or policy",
      wide: true,
      emptyTitle: "No security events",
      emptyDetail: "No event type in this snapshot contains security, alert or policy. This is a filter result, not a health check.",
    },
  )));
}

function renderObservability(snapshot) {
  const node = $("#observability-content");
  if (!node) return;
  clear(node);
  const metrics = snapshot.metrics || {};
  const counters = Object.entries(metrics.counters || {});
  const gauges = Object.entries(metrics.gauges || {});
  const histograms = Object.entries(metrics.histograms || {});
  setMeta("observability-meta", plural(counters.length + gauges.length + histograms.length, "series", "series"));

  node.append(section("Counters", table(["Metric", "Value"], counters.map(([name, value]) => [
    el("span", { class: "mono", text: short(name, 48), title: name }),
    fmt(value, 3),
  ]), { caption: "Monotonic counters", emptyTitle: "No counters registered", emptyDetail: "The metric registry has no counter series in this snapshot." })));

  node.append(section("Gauges", table(["Metric", "Value"], gauges.map(([name, value]) => [
    el("span", { class: "mono", text: short(name, 48), title: name }),
    fmt(value, 3),
  ]), { caption: "Current gauge values", emptyTitle: "No gauges registered", emptyDetail: "The metric registry has no gauge series in this snapshot." })));

  node.append(section("Latency / histograms", table(
    ["Metric", "Count", "p50", "p95", "p99"],
    histograms.map(([name, stats]) => [
      el("span", { class: "mono", text: short(name, 40), title: name }),
      stats.count,
      fmt(stats.p50, 3),
      fmt(stats.p95, 3),
      fmt(stats.p99, 3),
    ]),
    { caption: "Histogram percentiles", wide: true, emptyTitle: "No histograms registered", emptyDetail: "The metric registry has no histogram series in this snapshot." },
  )));

  const traces = (snapshot.extra || {}).traces;
  const spans = traces && Array.isArray(traces.spans) ? traces.spans : [];
  node.append(section("Recent spans", table(
    ["Span", "Duration ms", "Status", "Trace"],
    spans.slice(-25).map((span) => [
      el("span", { text: span.name || "span" }),
      fmt(span.duration_ms, 3),
      badge(span.status || "UNKNOWN", span.status === "OK" ? "ok" : "warn"),
      el("span", { class: "mono", text: short(span.trace_id, 14), title: span.trace_id || "" }),
    ]),
    {
      caption: "Recent trace spans",
      wide: true,
      emptyTitle: "No spans recorded",
      emptyDetail: "No trace span was attached to this snapshot.",
    },
  )));
}

const renderers = {
  overview: renderOverview,
  topology: renderTopology,
  lifecycle: renderLifecycle,
  evolution: renderEvolution,
  continual: renderContinual,
  routing: renderRouting,
  memory: renderMemory,
  models: renderModels,
  security: renderSecurity,
  observability: renderObservability,
};

function render() {
  if (!state.snapshot) return;
  try {
    renderers[state.activePanel](state.snapshot);
  } catch (error) {
    showError(`Panel render failed: ${error.message}`);
  }
}

function setGeneratedAt(value) {
  const node = $("#generated-at");
  if (!node) return;
  node.textContent = value || "";
  node.hidden = !value;
}

function showError(message) {
  const banner = $("#error-banner");
  const text = $("#error-text");
  if (!banner || !text) return;
  if (text.textContent !== message) text.textContent = message;
  banner.hidden = false;
}

function clearError() {
  const banner = $("#error-banner");
  const text = $("#error-text");
  if (!banner || !text) return;
  banner.hidden = true;
  text.textContent = "";
}

function setConnection(mode, label) {
  const dot = $("#conn-dot");
  const labelNode = $("#conn-label");
  const foot = $(".rail-foot");
  if (dot) dot.className = `dot${mode === "live" ? " is-live" : mode === "error" ? " is-error" : mode === "paused" ? " is-paused" : ""}`;
  if (labelNode && labelNode.textContent !== label) labelNode.textContent = label;
  if (foot) foot.dataset.state = mode;
}

function updateConnection() {
  if (state.connected) {
    const live = $("#auto-refresh") && $("#auto-refresh").checked;
    setConnection(live ? "live" : "paused", live ? "Live · polling 5s" : "Paused · manual");
  } else if (state.lastError) {
    setConnection("error", "Offline");
  } else {
    setConnection("idle", "Connecting…");
  }
}

function skeleton() {
  return el("div", { class: "panel-skeleton", "aria-hidden": "true" }, [
    el("div", { class: "sk-stats" }, [
      el("div", { class: "sk-stat sk-stat--wide" }),
      el("div", { class: "sk-stat" }),
      el("div", { class: "sk-stat" }),
      el("div", { class: "sk-stat" }),
      el("div", { class: "sk-stat" }),
    ]),
    el("div", { class: "sk-card" }, [
      el("span", { class: "sk-line sk-w30" }),
      el("span", { class: "sk-line" }),
      el("span", { class: "sk-line sk-w80" }),
      el("span", { class: "sk-line sk-w60" }),
    ]),
    el("div", { class: "sk-card" }, [
      el("span", { class: "sk-line sk-w45" }),
      el("span", { class: "sk-line" }),
      el("span", { class: "sk-line sk-w80" }),
    ]),
  ]);
}

function showSkeleton() {
  const target = $(`#panel-${state.activePanel}`);
  if (!target || target.querySelector(".panel-skeleton")) return;
  target.dataset.state = "loading";
  target.setAttribute("aria-busy", "true");
  target.append(skeleton());
}

function clearSkeletons() {
  document.querySelectorAll(".panel-skeleton").forEach((node) => {
    const panel = node.closest(".panel");
    if (panel) {
      panel.removeAttribute("aria-busy");
      if (panel.dataset.state === "loading") delete panel.dataset.state;
    }
    node.remove();
  });
}

function showPanelNotice() {
  const target = $(`#panel-${state.activePanel}`);
  if (!target || target.querySelector(".panel-notice")) return;
  target.dataset.state = "unavailable";
  target.append(el("div", { class: "panel-notice", role: "status" }, [
    emptyState({
      icon: "alert",
      title: "No snapshot loaded",
      detail: "The console could not read /api/snapshot. Confirm the local server is running, then retry or wait for the next poll.",
      action: { label: "Retry now" },
    }),
  ]));
}

function clearPanelNotices() {
  document.querySelectorAll(".panel-notice").forEach((node) => {
    const panel = node.closest(".panel");
    if (panel && panel.dataset.state === "unavailable") delete panel.dataset.state;
    node.remove();
  });
}

async function refresh() {
  if (state.inFlight) return;
  state.inFlight = true;
  const button = $("#refresh");
  if (button) button.setAttribute("aria-busy", "true");
  if (!state.snapshot) {
    clearPanelNotices();
    showSkeleton();
  }
  try {
    const response = await fetch("/api/snapshot", { cache: "no-store", headers: { Accept: "application/json" } });
    if (!response.ok) throw new Error(`snapshot HTTP ${response.status}`);
    const payload = await response.json();
    if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
      throw new Error("unexpected snapshot payload");
    }
    state.snapshot = payload;
    state.connected = true;
    state.lastError = null;
    clearSkeletons();
    clearPanelNotices();
    clearError();
    updateConnection();
    render();
    setGeneratedAt(payload.generated_at);
  } catch (error) {
    state.connected = false;
    state.lastError = error;
    clearSkeletons();
    updateConnection();
    showError(`Unable to load system snapshot: ${error.message}`);
    if (!state.snapshot) showPanelNotice();
  } finally {
    state.inFlight = false;
    if (button) button.removeAttribute("aria-busy");
  }
}

function selectPanel(name) {
  if (!renderers[name]) return;
  state.activePanel = name;
  document.querySelectorAll(".nav-item").forEach((button) => {
    const active = button.dataset.panel === name;
    button.classList.toggle("is-active", active);
    if (active) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    const active = panel.id === `panel-${name}`;
    panel.classList.toggle("is-active", active);
    panel.hidden = !active;
  });
  document.title = name === "overview" ? "D-MoE 3.0 · Evolution Console" : `${PANEL_LABELS[name]} · D-MoE Console`;
  if (state.snapshot) render();
  else if (state.lastError) showPanelNotice();
  else showSkeleton();
}

function ensureNavVisible(button) {
  const nav = $("#nav");
  if (!nav || nav.scrollWidth <= nav.clientWidth + 1) return;
  const item = button.getBoundingClientRect();
  const box = nav.getBoundingClientRect();
  if (item.left >= box.left + 8 && item.right <= box.right - 8) return;
  const target = nav.scrollLeft + (item.left - box.left) - (nav.clientWidth - item.width) / 2;
  nav.scrollLeft = Math.max(0, Math.min(target, nav.scrollWidth - nav.clientWidth));
}

function onNavKeydown(event) {
  const keys = ["ArrowDown", "ArrowRight", "ArrowUp", "ArrowLeft", "Home", "End"];
  if (!keys.includes(event.key)) return;
  const buttons = Array.from(document.querySelectorAll(".nav-item"));
  const index = buttons.indexOf(document.activeElement);
  if (index < 0) return;
  event.preventDefault();
  let next = index;
  if (event.key === "Home") next = 0;
  else if (event.key === "End") next = buttons.length - 1;
  else if (event.key === "ArrowDown" || event.key === "ArrowRight") next = (index + 1) % buttons.length;
  else next = (index - 1 + buttons.length) % buttons.length;
  buttons[next].focus();
  selectPanel(buttons[next].dataset.panel);
  ensureNavVisible(buttons[next]);
}

function startTimer() {
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
  if ($("#auto-refresh") && $("#auto-refresh").checked) {
    state.timer = setInterval(refresh, 5000);
  }
  updateConnection();
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((button) => {
    button.addEventListener("click", () => {
      selectPanel(button.dataset.panel);
      ensureNavVisible(button);
    });
  });
  const nav = $("#nav");
  if (nav) nav.addEventListener("keydown", onNavKeydown);
  const refreshButton = $("#refresh");
  if (refreshButton) refreshButton.addEventListener("click", refresh);
  const retryButton = $("#retry");
  if (retryButton) retryButton.addEventListener("click", refresh);
  const autoRefresh = $("#auto-refresh");
  if (autoRefresh) autoRefresh.addEventListener("change", startTimer);
  selectPanel("overview");
  refresh();
  startTimer();
});
