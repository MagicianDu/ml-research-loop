"use strict";
const page = document.getElementById("page"), where = document.getElementById("where"), notice = document.getElementById("notice");
let timer = null, picked = null, seen = new Set(), shown = "", drawn = "", whole = false, grew = "", shelf = {};

function h(tag, props = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (k in node && k !== "list" && k !== "for") node[k] = v;
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  node.append(...kids.flat().filter((x) => x != null && x !== false));
  return node;
}
function warn(text) { notice.textContent = text; clearTimeout(warn.t); warn.t = setTimeout(() => (notice.textContent = ""), 9000); }
async function call(path, { body, headers, json } = {}) {
  const post = body !== undefined || json !== undefined;
  let reply;
  try {
    reply = await fetch(path, post ? { method: "POST", body: json !== undefined ? JSON.stringify(json) : body, headers: { "X-Research-Loop": "1", ...headers } } : {});
  } catch { warn("程序没有响应。请确认启动窗口还开着，再刷新页面。"); throw new Error("offline"); }
  const data = await reply.json();
  if (!reply.ok) { warn(data.error || "没有成功，请再试一次。"); throw new Error(data.error); }
  return data;
}

function picker(text, onFile) {
  const input = h("input", { type: "file", id: "f" + Math.random().toString(36).slice(2), accept: ".csv,.xlsx,.txt,.tsv" });
  const name = h("span", { className: "quiet small" }, "也可以直接拖进来。支持 Excel（.xlsx）和 CSV。");
  const box = h("div", { className: "file" }, input, h("label", { for: input.id }, text), name);
  const take = (file) => { if (file) { name.textContent = file.name; onFile(file); } };
  input.addEventListener("change", () => take(input.files[0]));
  box.addEventListener("dragover", (e) => { e.preventDefault(); box.classList.add("over"); });
  box.addEventListener("dragleave", () => box.classList.remove("over"));
  box.addEventListener("drop", (e) => { e.preventDefault(); box.classList.remove("over"); take(e.dataTransfer.files[0]); });
  return box;
}

/* ---- 说问题 ---- */
async function home() {
  where.textContent = "";
  const { projects, samples, claude } = await call("/api/projects");
  const [help, box] = helper(claude, true);
  let file = null;
  const text = h("textarea", { id: "say", placeholder: "例如：我们门店总是断货又积压，想知道每家店明天该备多少货。" });
  const go = h("button", { className: "button", onclick: async () => {
    if (!text.value.trim()) return warn("先用一句话说说你的问题。"), text.focus();
    if (!file) return warn("再选一张表，里面要有过去的结果。");
    go.disabled = true;
    try { open((await call("/api/new", { body: file, headers: { "X-Sentence": encodeURIComponent(text.value), "X-Filename": encodeURIComponent(file.name), "X-Claude": help.checked ? "1" : "0" } })).id); }
    catch { go.disabled = false; }
  } }, "开始分析");
  page.replaceChildren(
    h("section", { className: "ask" }, h("h1", {}, h("label", { for: "say" }, "你遇到了什么问题，想得到什么结果？")), text,
      picker("选一张有过去结果的表", (f) => (file = f)), claude ? box : "",
      h("div", { className: "send" }, go, h("span", { className: "quiet small" }, "数据在这台电脑上处理，不会自动上传。")),
      h("p", { className: "small", style: "margin-top:1.5rem" }, "手边没有表？用模拟数据试试：", samples.map((s, i) => [i ? "、" : "", h("button", { className: "link", onclick: async () =>
        open((await call("/api/new", { body: "", headers: { "X-Sample": s.id, "X-Claude": help.checked ? "1" : "0" } })).id) }, s.title)]).flat())),
    projects.length ? h("section", { className: "past" }, h("h2", {}, "之前的问题"), h("ul", {}, projects.map((p) => h("li", {}, h("a", { href: "#/" + p.id },
      h("strong", {}, p.sentence || "没有写描述"), h("span", { className: "quiet small" }, `${p.created}，${p.headline || p.status}`)))))) : "");
  text.focus();
}
const open = (id) => { location.hash = "#/" + id; };

/** 请 Claude 那一项下面的说明。勾了由它主持研究，时间和发什么这两处要换一种说法，不然和下面矛盾。 */
function helping(led) {
  const wait = led ? "要等多久还没有实测，比原来的做法长" : "通常要等半小时左右";
  const sent = led ? "只主动发送你写的那句话、列名、类别名称（例如店名）和汇总数字；研究员自己查到的结果也会发，见下面" : "只发送你写的那句话、列名、类别名称（例如店名）和汇总数字，不发送原始记录";
  return `每一步由 Claude 判断，打分由程序来做，它改不了成绩。${wait}，用量算在你自己的 Claude 账号上。不勾就只用现成的算法，几分钟，误差通常大一些。等的时候可以关掉网页，但别关启动窗口；随时也能按停，用当时最好的办法。${sent}；发送过的全文存在项目文件夹里，可以查。写出来的办法和其他办法一起比，不好就不用。`;
}

/** 要不要请 Claude 帮忙：首页和确认页用同一段话，发送什么写在旁边。 */
function helper(ready, chosen, onchange) {
  const help = h("input", { type: "checkbox", id: "q-claude", checked: chosen, "aria-describedby": "q-claude-why", onchange });
  const box = ready
    ? h("fieldset", { className: "question" }, h("legend", {}, "由 Claude 全程主持"), h("div", { className: "checks" }, h("label", {}, help, "陪我问清问题、查数据、提方案、改算法、写说明")),
      h("p", { className: "why", id: "q-claude-why" }, helping(false)))
    : h("p", { className: "why" }, "这台电脑没有装 Claude Code，这次只用现成的算法，数据不离开这台电脑。");
  return [help, box];
}

/** 由 Claude 主持研究：勾了请 Claude 才出现，默认不勾。cap 是这一次花费的上限。 */
function leading(chosen, shown, cap, onchange) {
  const lead = h("input", { type: "checkbox", id: "q-led", checked: chosen, "aria-describedby": "q-led-why", onchange });
  return [lead, h("div", { className: "question", hidden: !shown }, h("div", { className: "checks" }, h("label", {}, lead, "由 Claude 主持研究（试用）")),
    h("p", { className: "why", id: "q-led-why" }, `两条路线各由一位 Claude 连续研究，再请 Claude 单独做一份作对照。估计每次 $13 到 $18，这一次的上限是 $${cap}，可能略超一点，时间也更长；都还没有实测。不勾就按原来的步骤做，大约 $5。这些对话会存在这台电脑上，由 Claude Code 保管。研究员会自己查数据，查到的结果（每次最多 1 万字）会发给 Claude；我们要求它只查汇总数字，但程序不会逐字核对。`))];
}

/* ---- 确认理解 ---- */
let more = false;
const lasted = (n) => (n < 60 ? `${n} 秒` : `${Math.floor(n / 60)} 分 ${n % 60} 秒`);
/** 等 Claude 的时候：在想什么、想了多久、通常要多久。离开页面就停。 */
function thinking(text, usual) {
  const begin = Date.now(), clock = h("span", {}, "刚开始");
  const node = h("p", { className: "thinking", role: "status" }, h("i", { "aria-hidden": "true" }), h("span", {}, h("strong", {}, text), h("span", { className: "quiet small" }, " 已经想了 ", clock, `，${usual}`)));
  const tick = setInterval(() => (node.isConnected ? (clock.textContent = lasted(Math.round((Date.now() - begin) / 1000))) : clearInterval(tick)), 1000);
  return node;
}
const plainTable = (columns, rows) => h("table", {}, h("thead", {}, h("tr", {}, columns.map((c) => h("th", {}, c)))), h("tbody", {}, rows.map((x) => h("tr", {}, x.map((v) => h("td", {}, v))))));
/** 用一句大白话复述会给出什么。改了哪个回答，这句话跟着变。 */
function promise(a, about) {
  const names = (a.keys || about.keys).map((c) => c.replace(/(编号|代码|[_ ]?id)$/i, "") || c), one = names.length === 1 ? `“${names[0]}”` : "", who = names.length ? `每个${names.join("、")}` : "", step = about.step || "期", span = Number(a.span) || 1, lead = Number(a.lead) || 1;
  const when = about.time ? (span > 1 ? `接下来 ${span} ${step}里` : `${lead > 1 ? `${lead} ${step}以后` : `下${step === "天" ? "一天" : `一${step}`}`}`) : "";
  const each = about.time && span > 1 ? `每${step}` : "";
  if (a.kind === "rank") return about.yes ? `我会每次挑出 ${a.capacity} 个${one}，“${a.target}”最可能是“${about.yes}”的排在最前面。` : `我会每次挑出 ${a.capacity} 个${one}，让它们的“${a.target}”加起来最多。`;
  if (a.kind === "class") return `我会判断${when ? when + who : "每一条"}的“${a.target}”是哪一种，并告诉你把握有多大。`;
  if (a.kind === "stock") return `我会告诉你${when}${who}${each}该安排多少，按“${a.target}”来算，少一件的损失当作多一件的 ${a.under} 倍。`;
  return `我会提前算出${when || "每一条"}${who}${each}的“${a.target}”。`;
}
function form(asks, preview, about, onChange) {
  const answers = Object.fromEntries(asks.map((a) => [a.id, a.value])), touched = new Set();
  const sheet = h("div", { className: "sheet" });
  const said = h("p", { className: "promise" });
  const paint = () => {
    said.textContent = promise(answers, about);
    // 要算的那一列排最前，做决定时不知道的列排最后，一眼能核对
    const rank = (c) => (mark(c) === "want" ? 0 : mark(c) ? 2 : 1), order = preview.columns.map((c, i) => i).sort((a, b) => rank(preview.columns[a]) - rank(preview.columns[b]) || a - b);
    sheet.replaceChildren(h("table", {}, h("thead", {}, h("tr", {}, order.map((i) => h("th", { className: mark(preview.columns[i]) }, preview.columns[i])))),
      h("tbody", {}, preview.rows.map((r) => h("tr", {}, order.map((i) => h("td", { className: mark(preview.columns[i]) }, r[i])))))));
  };
  const mark = (c) => (c === answers.target ? "want" : (answers.late || []).includes(c) ? "hidden-col" : "");
  const items = asks.map((a) => {
    const id = "q-" + a.id, why = h("p", { className: "why", id: id + "-why" }, a.why);
    if (a.type === "many") return h("fieldset", { className: "question" }, h("legend", {}, a.ask), h("div", { className: "checks" }, a.options.map((o) =>
      h("label", {}, h("input", { type: "checkbox", checked: a.value.includes(o.value), onchange: (e) => {
        touched.add(a.id); answers[a.id] = e.target.checked ? [...answers[a.id], o.value] : answers[a.id].filter((v) => v !== o.value); paint(); } }), o.label))), why);
    const control = a.type === "choice"
      ? h("select", { id, "aria-describedby": id + "-why", onchange: (e) => { touched.add(a.id); answers[a.id] = e.target.value; paint(); if (["kind", "target"].includes(a.id)) onChange({ kind: answers.kind, target: answers.target }); } },
        a.options.map((o) => h("option", { value: o.value, selected: o.value === a.value }, o.label)))
      : h("input", { id, type: "number", min: a.id === "under" ? 0.01 : a.id === "wait" ? 0 : 1, step: a.id === "under" ? "any" : 1, value: a.value, "aria-describedby": id + "-why", onchange: (e) => { touched.add(a.id); answers[a.id] = e.target.value; paint(); } });
    return h("div", { className: "question" }, h("label", { for: id }, a.ask), control, why);
  });
  paint();
  // 只有这几个要用户亲自看一眼，其余的已经按常见情况填好，收在下面
  const must = { target: 1, keys: 1, late: 1, asis: 1, wait: answers.wait > 0, capacity: 1, under: answers.kind === "stock" };
  const pick = (want) => items.filter((_, i) => !!must[asks[i].id] === want);
  const rest = pick(false);
  return { answers, touched, sheet, said, items: [...pick(true), rest.length ? h("details", { className: "more", open: more, ontoggle: (e) => (more = e.target.open) },
    h("summary", {}, `其余 ${rest.length} 项已按常见情况填好，需要时再改`), rest) : ""] };
}

/** 和 Claude 的对话：它先说自己的理解，再问最要紧的几件事。答完它会改定义，下面的表跟着变。 */
function talking(data, send, go) {
  const said = data.talk.filter((t) => t.who === "claude"), last = said.at(-1);
  if (!last) return "";
  const replies = last.ask.map(() => ""), extra = h("textarea", { id: "tell", rows: 2, placeholder: "哪里不对、还有什么要告诉它的，直接写在这里" });
  const asks = last.ask.map((q, i) => {
    const own = h("input", { type: "text", "aria-label": q.ask, placeholder: q.options.length ? "都不是，我自己说" : "写在这里", oninput: (e) => { replies[i] = e.target.value; paint(); } });
    const buttons = q.options.map((o) => h("button", { type: "button", className: "choice", onclick: () => { replies[i] = replies[i] === o ? "" : o; own.value = ""; paint(); } }, o));
    const paint = () => buttons.forEach((b) => b.setAttribute("aria-pressed", b.textContent === replies[i]));
    paint();
    return h("li", {}, h("strong", {}, q.ask), q.why ? h("p", { className: "why" }, q.why) : "", h("div", { className: "choices" }, buttons, own));
  });
  const tell = h("button", { className: last.ask.length ? "button" : "button plain", onclick: () => {
    const mine = last.ask.map((q, i) => [q.ask, replies[i].trim()]).filter((x) => x[1]), word = extra.value.trim();
    if (!mine.length && !word) return warn("先选一个回答，或写一句话。");
    // 自己刚说的话留在眼前，等它改完再换成新的一页
    left.replaceChildren(h("p", { className: "says" }, last.said), h("div", { className: "mine" }, h("h2", {}, "你刚才说的"), mine.map(([q, a]) => h("p", {}, h("span", { className: "quiet small" }, q), h("br"), a)), word ? h("p", {}, word) : ""),
      thinking("Claude 正在按你说的改定义。", "通常一分钟左右。"));
    left.scrollIntoView({ block: "nearest" });
    send([...mine.map((x) => x.join(" ")), word].filter(Boolean).join("\n"));
  } }, "告诉 Claude");
  const card = Object.entries(data.card || {});
  const left = h("div", {}, h("p", { className: "says" }, last.said), last.ask.length ? [h("ol", { className: "asks" }, asks), extra, h("div", { className: "send" }, tell)]
      : [h("div", { className: "send ready" }, go("没问题，开始找办法"), h("span", { className: "quiet small" }, "它没有别的疑问了。")), h("p", { className: "small", style: "margin:1.25rem 0 .375rem" }, "哪里不对，写在这里告诉它："), extra, h("div", { className: "send" }, tell)],
      data.talk.length > 1 ? h("details", { className: "more" }, h("summary", {}, "之前说过的话"), data.talk.slice(0, -1).map((t) => h("p", { className: "small" }, h("strong", {}, t.who === "claude" ? "Claude：" : "你："), t.text))) : "");
  return h("section", { className: "talk" }, left,
    h("div", { className: "card" }, card.length ? [h("h2", {}, "问题说明书"), h("dl", {}, card.map(([k, v]) => [h("dt", {}, k), h("dd", {}, v)]).flat())] : "",
      (data.risk || []).length ? h("div", { className: "care" }, data.risk.map((x) => h("p", {}, x))) : ""));
}

async function confirmPage(id, base, resume, first) {
  if (!base) page.replaceChildren(h("h1", {}, "正在读懂你的问题"), first ? h("p", { className: "quiet", style: "margin-top:.5rem" }, `来自“${first.file}”，共 ${first.rows} 行、${first.preview.columns.length} 列。`) : "",
    thinking("正在看表里有什么，想你要解决的是什么。", "请 Claude 时通常一分钟以内。"), first ? h("section", { style: "margin-top:2rem" }, h("h3", { style: "margin-bottom:.5rem" }, "你的表，前几行"), h("div", { className: "sheet" }, plainTable(first.preview.columns, first.preview.rows))) : "");
  const data = base || (await call(`/api/project/${id}/asks`));
  where.textContent = data.sentence;
  if (resume && !base) more = true;
  const f = form(data.asks, data.preview, data.about, async (changed) => {
    const next = await call(`/api/project/${id}/asks`, { json: { answers: changed } });
    next.claude.chosen = help.checked;
    next.led = lead.checked;
    confirmPage(id, next, resume);
  });
  // 你亲手改过的回答，以你的为准；其余的由它按谈话更新
  const consult = async (reply) => {
    const mine = Object.fromEntries((resume ? data.asks.map((a) => a.id) : [...f.touched]).filter((k) => !resume || !reply || f.touched.has(k)).map((k) => [k, f.answers[k]]));
    page.querySelectorAll(".rest button, .rest input, .rest select").forEach((x) => (x.disabled = true));
    if (!reply) page.querySelector("h1").after(thinking("Claude 正在读你的问题。", "通常一分钟以内。"));
    const next = await call(`/api/project/${id}/asks`, { json: { answers: mine, claude: true, reply } });
    next.led = lead.checked;
    confirmPage(id, next, resume);
  };
  const [help, box] = helper(data.claude?.ready, !!data.claude?.chosen, () => { led.hidden = !help.checked; say(); if (help.checked && !data.talk.length) consult(""); });
  const [lead, led] = leading(!!data.led, !!(data.claude?.ready && data.claude.chosen), data.cap, () => say());
  const say = () => { const why = box.querySelector("#q-claude-why"); if (why) why.textContent = helping(help.checked && lead.checked); };
  say();
  const go = (text) => { const b = h("button", { className: "button", onclick: async () => {
    b.disabled = true;
    try {
      await call(`/api/project/${id}/${resume ? "back" : "start"}`, { json: { ...(resume ? { ref: resume, action: "redefine" } : {}), answers: f.answers, claude: help.checked, led: lead.checked } });
      picked = null; watch(id);
    } catch { b.disabled = false; }
  } }, resume ? "按新的定义重来" : text); return b; };
  // Claude 已经按谈话填好了每一项，要核对再展开；没有它的时候，用户得自己逐项看
  const filled = data.read && data.talk.length && !resume;
  const sheet = h("div", {}, h("p", { className: "small quiet", style: "margin-bottom:.5rem" }, h("span", { className: "want" }, "黄色"), "是要提前算出的结果，", h("span", { className: "hidden-col" }, "划掉的"), "是做决定时还不知道的。"), f.sheet);
  const send = h("div", { className: "send" }, go("没问题，开始找办法"), resume ? h("button", { className: "button plain", onclick: () => watch(id) }, "不改了") : "");
  page.replaceChildren(h("h1", {}, resume ? "哪里要改？" : "我的理解对吗？"),
    h("p", { className: "quiet", style: "margin-top:.5rem" }, `来自“${data.file}”，共 ${data.rows} 行。问题定义清楚了，后面才算得准。`),
    talking(data, consult, go), f.said, data.about.made ? h("p", { className: "small" }, `表里原来没有这一列，是这样算出来的：${data.about.made}。`) : "",
    data.about.warn ? h("div", { className: "care" }, h("p", {}, data.about.warn)) : "",
    filled ? h("div", { className: "rest" }, h("div", { style: "margin-top:1.25rem" }, sheet), h("details", { className: "more", style: "margin-top:1.5rem;max-width:34rem" }, h("summary", {}, "逐项核对或修改（已按你们的谈话填好）"), f.items, box, led, send))
      : h("div", { className: "confirm rest" }, h("div", {}, f.items, box, led, send), sheet));
  window.scrollTo(0, 0);
}

/* ---- 演化与结果 ---- */
/* 演化时页面一秒可能重画一次。手指正按着、正在选文字时先不画，不然这一下就白点了；画完把键盘焦点还给原来那个按钮 */
let pressing = false;
addEventListener("pointerdown", () => { pressing = true; });
for (const name of ["pointerup", "pointercancel", "blur"]) addEventListener(name, () => setTimeout(() => { pressing = false; }));
const held = () => pressing || (!getSelection().isCollapsed && page.contains(getSelection().anchorNode));
const named = (el) => el.dataset.id || el.tagName + (el.getAttribute("aria-label") || el.textContent);
function keepFocus(paint) {
  const was = page.contains(document.activeElement) ? named(document.activeElement) : null;
  paint();
  if (was && !page.contains(document.activeElement)) [...page.querySelectorAll("button, a, [tabindex]")].find((el) => named(el) === was)?.focus({ preventScroll: true });
}

/* 由 Claude 主持时，定稿以前不露出对照版的成绩：两边做到哪一步不一样，途中比不公平。没跑成的原因里没有成绩，照常写 */
const LATER = "做完以后才和别的版本比", NEVER = "没做到定稿，不和别的版本比";
function veiled(data) {
  const hidden = (n) => n.step === "版本" && n.data.line === "control" && data.branches[n.branch]?.status !== "完成" && !data.graph.nodes.some((x) => x.step === "定稿" && x.branch === n.branch);
  const nodes = data.graph.nodes.map((n) => {
    if (!hidden(n)) return n;
    const said = data.branches[n.branch]?.status === "进行中" ? LATER : NEVER, broke = /^(跑不起来：|用全部记录彩排时没跑成)/.test(n.verdict.reason || "");
    return { ...n, notes: undefined, found: n.found.length ? [{ text: said }] : [],
      verdict: { status: n.verdict.status, ...(n.verdict.reason ? { reason: broke ? n.verdict.reason : said } : {}), ...(n.verdict.text ? { text: said } : {}) } };
  });
  return { ...data, graph: { ...data.graph, nodes } };
}

async function watch(id) {
  clearTimeout(timer);
  const data = veiled(await call("/api/project/" + id));
  if (location.hash !== "#/" + id) return;
  where.textContent = data.sentence;
  if (!data.active) return confirmPage(id, null, null, data);
  const now = data.branches[data.active];
  const print = JSON.stringify([data.graph.nodes.length, data.active, now.status, now.stage, now.stopping, picked, now.log?.length && now.log.at(-1).at, now.cost?.all, now.early?.ref]);
  const late = print !== drawn && !!page.querySelector(".board") && held();
  if (!late && (print !== drawn || !page.querySelector(".board"))) { drawn = print; keepFocus(() => render(id, data, now)); }
  const clock = document.getElementById("waited");
  if (clock) clock.textContent = lasted(now.waited);
  if (late || now.status === "进行中") timer = setTimeout(() => watch(id).catch(() => {}), 1000);
}

function render(id, data, now) {
  const old = page.querySelector(".track"), scroll = old ? [old.scrollLeft, old.scrollTop, old.scrollLeft + old.clientWidth >= old.scrollWidth - 40] : [0, 0, true];
  // 刚跑完或刚打开做完的问题时，先给全图：一眼看清从哪里分叉、哪些停了、最后走的是哪条线
  if (now.status !== "进行中" && shown !== data.active + now.status) whole = true;
  const pick = (ref) => { picked = ref; keepFocus(() => render(id, data, now)); page.querySelector(".side")?.scrollTo(0, 0); };
  const track = h("div", { className: "track" }, drawMap(data.graph, { chosen: now.champion, selected: picked, seen, onPick: pick, busy: now.status === "进行中" ? data.active : "", room: whole ? Math.max(300, page.clientWidth - 2 * parseFloat(getComputedStyle(page).paddingLeft) - (innerWidth > 992 ? 310 : 4)) : 0 }));
  data.graph.nodes.forEach((n) => seen.add(n.id));
  const tries = Object.keys(data.branches), score = (t) => {
    const r = data.branches[t].result;
    return t + (r ? `（${r.short || "已完成"}）` : `（${data.branches[t].status}）`);
  };
  // 结果区只在内容变了才重画；用户刚算出来的名单一直留着，点图、更新都不会冲掉
  const summary = () => {
    const r = now.result, key = JSON.stringify([id, data.active, r.headline, r.lines, r.warnings, r.told, r.against && [r.against, now.status, now.control]]);
    if (shelf.key !== key) {
      const out = shelf.of === id + data.active ? shelf.out : h("div", { className: "answer" });
      shelf = { key, of: id + data.active, out, node: result(id, r, now.problem, out, now) };
    }
    const out = shelf.out;
    shelf.by = now.champion;
    outdated(out, "版本刚刚更新过，下面是更新前算的。");
    return shelf.node;
  };
  page.replaceChildren(
    now.status === "进行中" && now.result ? h("div", {}, updating(id, now), summary()) : now.status === "进行中" ? running(id, data, now) : now.status === "完成" ? summary() :
      h("section", { className: "running" }, h("h1", {}, now.status === "中断" ? "上次没有跑完" : "这次没有成功"), h("p", { style: "flex-basis:100%" }, now.message),
        h("button", { className: "button", onclick: () => redefine(id, data, now) }, "改问题定义"), now.status === "中断" && now.early ? early(id, data, now) : ""),
    tries.length > 1 ? h("div", { className: "tries" }, h("strong", {}, "现在看的是"), tries.map((t) => t === data.active ? h("span", {}, score(t)) : h("button", { className: "link", onclick: async () => {
      await call(`/api/project/${id}/switch`, { json: { branch: t } }); picked = null; watch(id); } }, `换到${score(t)}`))) : "",
    h("div", { className: "board" }, track, h("aside", { className: "side", "aria-live": "polite" }, side(id, data, now))),
    h("p", { className: "legend" }, key("合"), "几个版本合在一起", key("停"), "停掉的尝试", now.champion ? [key("路"), "最终采用的路线"] : "",
      data.graph.nodes.some((n) => n.data.line === "control") ? h("span", {}, key("对"), "虚线：Claude 自己做的，作对照") : "",
      h("button", { className: "link", "data-id": "全图", onclick: () => { whole = !whole; keepFocus(() => render(id, data, now)); } }, whole ? "放大看细节" : "缩小看全图")),
    now.result && ["完成", "进行中"].includes(now.status) ? details(now.result) : "");
  const fresh = page.querySelector(".track");
  // 还没有版本时从头看起；第一代长出来就跟过去，之后用户自己往回拖了就不再抢
  const born = data.graph.nodes.some((n) => n.step === "版本" && n.branch === data.active), follow = scroll[2] || (born && grew !== data.active);
  if (born) grew = data.active;
  fresh.scrollLeft = follow && now.status === "进行中" ? (born ? fresh.scrollWidth : 0) : scroll[0];
  fresh.scrollTop = scroll[1];
  const open = now.status !== "进行中" && shown !== data.active + now.status;
  shown = data.active + now.status;
  const box = fresh.getBoundingClientRect(), at = (ref) => fresh.querySelector(`[data-id="${ref}"]`)?.getBoundingClientRect();
  if (now.status === "进行中" && scroll[2]) {
    // 跟着最新一代往下看：这一代一个都不在画面里时，才上下移动
    const grown = data.graph.nodes.filter((n) => n.step === "版本" && n.branch === data.active), top = Math.max(...grown.map((n) => n.data.gen));
    const latest = grown.filter((n) => n.data.gen === top), seat = at((latest.findLast((n) => n.verdict.status !== "停") || latest.at(-1))?.id);
    if (seat && !latest.some((n) => { const r = at(n.id); return r && r.top > box.top + 40 && r.bottom < box.bottom; })) fresh.scrollTop += seat.top - box.top - box.height / 2;
  }
  if (open) {
    // 打开做完的图时，从分叉处看起，上下停在最终采用的路线
    const fork = at(data.graph.nodes.filter((n) => n.step === "候选方案" && n.data.plans).at(-1)?.id), end = at(now.champion);
    if (fork) fresh.scrollLeft = fork.left - box.left - 60;
    if (end) fresh.scrollTop = end.top - box.top - box.height / 2;
  }
}
function key(kind) {
  const s = el("svg", { width: 26, height: 18, "aria-hidden": "true" });
  if (kind === "合") s.append(el("circle", { cx: 13, cy: 9, r: 6.5, fill: "#fff", stroke: "#10233f", "stroke-width": 3.5 }));
  if (kind === "停") s.append(el("path", { d: "M3 9H20", stroke: "#b9c4d0", "stroke-width": 2 }), el("path", { d: "M20 4V14", stroke: "#8593a3", "stroke-width": 3 }));
  if (kind === "对") s.append(el("path", { d: "M2 9H24", stroke: LINE.control[1], "stroke-width": 4, "stroke-dasharray": "6 5" }));
  if (kind === "路") s.append(el("path", { d: "M2 9H24", stroke: "#10233f", "stroke-width": 6 }));
  return s;
}

function running(id, data, now) {
  const tried = data.graph.nodes.filter((n) => n.step === "版本" && n.branch === data.active);
  const words = { 正在定稿: "正在定稿", 准备: "正在准备", 定义问题: "正在弄清问题", 分析数据: "正在看数据", 检查评分: "正在确认评分靠得住", 最后验收: "正在用没见过的记录验收", 加入最新数据: "验收做完了，正在把最新的记录也用上" };
  return h("section", { className: "running" }, h("h1", { style: "flex-basis:100%" }, words[now.stage] || (now.stage?.startsWith("正在等") ? now.stage : "") || (tried.at(-1)?.data.line === "合并" ? "正在合并各路的长处" : `正在演化${columns(data.graph)[Math.max(1, ...tried.map((n) => n.data.gen))] || "第 1 代"}`)),
    h("p", {}, now.stage?.startsWith("正在等") && !tried.length ? "它先查清数据里的规律，再提出几种解法。" : tried.length ? now.stage?.startsWith("正在等") ? "它写好的办法会作为新的线路，和其他办法一起比。" : `已经试了 ${tried.length} 个版本，停掉 ${tried.filter((n) => n.verdict.status === "停").length} 个。点图上的任一站，看它为什么这样走。` : "几秒后，线路会从左往右长出来。"),
    now.led ? soFar(data, now) : "",
    now.stage?.startsWith("正在等") ? h("p", { className: "quiet small" }, "已经等了 ", h("span", { id: "waited" }, lasted(now.waited)), now.led ? "。" : "，每一步通常要一到五分钟。") : "",
    now.stopping ? h("p", { style: "flex-basis:100%" }, h("strong", {}, "正在收尾。"), now.led ? "手上这一步做完，就用目前最好的办法定稿、验收。" : "手上这一步做完，就用目前最好的办法去验收，通常要一两分钟。")
      : h("button", { className: "button plain", onclick: async (e) => { e.target.disabled = true; await call(`/api/project/${id}/stop`, { json: {} }); watch(id); } }, "就到这里，用目前最好的"),
    now.early && now.problem?.time && now.problem.keys?.length ? early(id, data, now) : "");
}

/* 由 Claude 主持时：眼下最好的办法和花了多少。定稿以后不再说“还没定稿”；拿不到花费就不写 */
function soFar(data, now) {
  const settled = data.graph.nodes.some((n) => n.step === "定稿" && n.branch === data.active);
  const best = now.early && !settled && now.mode !== "use" ? `目前最好的办法：练习里比照旧例推算少错 ${Math.round(now.early.gain * 100)}%（还没定稿）` : "";
  const paid = now.cost?.known && now.cost.all >= 0.05 ? `约花 $${now.cost.all.toFixed(1)}` : "";
  return best || paid ? h("p", { style: "flex-basis:100%" }, h("strong", {}, best), best && paid ? "　" : "", h("span", { className: "quiet" }, paid)) : "";
}

/* 不用干等：第一代跑出来就能先算一份，演化照常进行 */
function early(id, data, now) {
  const mine = id + data.active, out = shelf.of === mine ? shelf.out : h("div", { className: "answer" });
  shelf = { key: "early", of: mine, out, by: now.early.ref };
  outdated(out, "有了更准的版本，下面是之前算的。");
  return h("div", { className: "early" }, h("p", {}, h("strong", {}, "急用的话，现在就能先算一份。"), now.led && now.status === "进行中" ? "这一版还没有验收。" : `目前最好的办法，练习里比最简单的办法少错 ${Math.round(now.early.gain * 100)}%，还没有验收。`, now.status === "进行中" ? "算的时候演化照常进行。" : ""),
    h("button", { className: "button plain", onclick: () => compute(id, out, "ahead", { json: {} }) }, "先算下一期"), out);
}

/* 名单是旧版本算的，说一声，给个重算的按钮 */
function outdated(out, text) {
  if (!out.by || out.by === shelf.by || out.old) return;
  out.old = true;
  out.prepend(h("p", { className: "small care" }, text, h("button", { className: "link", onclick: () => out.again() }, "用新版本重算")));
}

/* 通过验收就能用了，不让用户干等后面的更新 */
function updating(id, now) {
  return h("section", { className: "running", style: "margin-bottom:1.5rem" }, h("p", { className: "thinking", style: "margin-top:0" }, h("i", {}), h("strong", {}, "结果已经通过验收，现在就能用。"), h("span", { className: "quiet small" }, now.stage?.includes("说明") ? "Claude 正在写说明。" : now.led ? "正在用全部记录把同一个办法重新学一遍。" : "正在把最新的记录也学进去，更准才会换。")),
    now.stopping ? h("p", { className: "quiet small" }, "正在收尾。") : h("button", { className: "button plain", onclick: async (e) => { e.target.disabled = true; await call(`/api/project/${id}/stop`, { json: {} }); watch(id); } }, "不用更新了"));
}

/* 算新的一期，或算用户传上来的新表，结果放进 out */
async function compute(id, out, what, more) {
  const save = (name, text, csv, plain) => h("a", { className: plain ? "link small" : "button", style: plain ? "margin-left:1rem" : "display:inline-block;text-decoration:none;margin-top:.75rem", download: name, href: URL.createObjectURL(new Blob(["\ufeff" + csv], { type: "text/csv" })) }, text);
  Object.assign(out, { by: shelf.by, old: false, again: () => compute(id, out, what, more) });
  out.replaceChildren(h("p", { className: "small thinking" }, h("i", {}), "正在计算，通常要几十秒…"));
  try {
    const got = await call(`/api/project/${id}/${what}`, more);
    const link = h("p", {}, save("结果.csv", "下载结果", got.csv), got.sheet ? save("下一期.csv", "下载列好的新表", got.sheet, true) : "");
    out.replaceChildren(h("div", { className: "sheet" }, h("table", {}, h("thead", {}, h("tr", {}, got.columns.map((c) => h("th", {}, c)))), h("tbody", {}, got.rows.map((x) => h("tr", {}, x.map((v) => h("td", {}, v))))))),
      h("p", { className: "small quiet" }, `${got.day ? got.day + "，" : ""}共 ${got.total} 行${got.total > got.rows.length ? `，这里显示${got.columns.includes("名次") ? "名次最靠前的" : "前"} ${got.rows.length} 行` : ""}。`), ...got.notes.map((n) => h("p", { className: "small" }, n)), link);
    out.scrollIntoView({ block: "nearest", behavior: "smooth" });
  } catch { out.replaceChildren(); out.by = null; }
}

function result(id, r, p, out, now) {
  const work = (what, more) => compute(id, out, what, more), box = picker("选一张新表", (file) => work("score", { body: file, headers: { "X-Filename": encodeURIComponent(file.name) } }));
  const ahead = p?.time && p.keys?.length ? h("div", { style: "margin:.75rem 0" }, h("button", { className: "button", onclick: () => work("ahead", { json: {} }) }, "直接算下一期"), h("p", { className: "small quiet", style: "margin-top:.5rem" }, "不用准备表，按你交来的记录往后接着算。")) : "";
  // 对照版确实更好、它那一版还在、这一次已经做完，三样都有才给换
  const control = now.status === "完成" && now.control;
  const swap = r.against?.switch && control ? h("button", { className: "button plain", style: "margin-top:.5rem", onclick: async (e) => {
    e.target.disabled = true;
    try { await call(`/api/project/${id}/back`, { json: { ref: control, action: "use" } }); picked = null; watch(id); } catch { e.target.disabled = false; }
  } }, "改用 Claude 自己做的那一版") : "";
  const near = swap && r.against.text.includes("看不出差别") ? h("span", { className: "small quiet", style: "margin-left:.75rem" }, "它那一版误差稍小，想用也可以。") : "";
  return h("section", { className: "result" },
    h("div", {}, h("h1", {}, r.headline), r.against ? h("p", { style: "margin-top:1rem;max-width:42em" }, h("strong", {}, r.against.text)) : "", swap, near, r.told?.why ? h("p", { className: "says", style: "margin-top:1rem" }, r.told.why) : "", h("ul", { className: "lines" }, r.lines.map((l) => h("li", {}, l))),
      r.warnings.length ? h("div", { className: "care" }, r.warnings.map((w) => h("p", {}, w))) : ""),
    h("div", { className: "use" }, h("h2", {}, "拿来用"), r.told?.use?.length ? h("ul", { className: "list small", style: "margin:.5rem 0" }, r.told.use.map((x) => h("li", {}, x))) : "", ahead, h("p", { className: "small" }, ahead ? "有了新的记录，就把新表传上来，可以连同最近几天的一起。" : "把想知道结果的那些行放进一张新表，结果那一列留空。"), box), out);
}

function details(r) {
  const top = r.drivers[0]?.share || 1;
  return h("section", { className: "detail" },
    h("div", {}, h("h2", {}, "为什么是这个办法"), r.ideas?.length ? h("ul", { className: "list" }, r.ideas.map((d) => h("li", {}, h("strong", {}, d.title + (d.share ? `，占 ${Math.round(d.share * 100)}%` : "")), h("p", { className: "small" }, d.text)))) : h("p", { className: "small", style: "margin-bottom:.75rem" }, r.how + "。"), h("h3", { style: "margin:1rem 0 .5rem" }, "怎么一步步走到这里"), h("ol", { className: "steps" }, r.path.filter((p) => p.status !== "停" || r.path.length < 4).slice(-9).map((p) =>
      h("li", {}, h("strong", {}, p.title), h("p", { className: "small quiet" }, p.result || p.why))))),
    r.drivers.length ? h("div", {}, h("h2", {}, "它主要看什么"), h("ul", { className: "bars" }, r.drivers.map((d) => h("li", {}, h("span", {}, d.name), h("i", { style: `width:${Math.max(2, (100 * d.share) / top)}%` }))))) : "",
    r.dropped.length ? h("div", {}, h("h2", {}, "放弃了什么"), h("ul", { className: "list" }, r.dropped.map((d) => h("li", {}, d.title, h("p", { className: "small quiet" }, d.reason))))) : "",
    r.checked?.length ? h("div", {}, h("h2", {}, "分情况的验收成绩"), h("p", { className: "small quiet" }, "看哪几种情况，是打开验收数据之前就定好的。"), h("ul", { className: "list" }, r.checked.map((c) => h("li", {}, c.where, h("p", { className: "small quiet" }, `${c.rows} 条，比最简单的办法${c.gain >= 0 ? "少" : "多"}错 ${Math.abs(c.gain * 100).toFixed(0)}%`))))) : "",
    r.told?.next?.length ? h("div", {}, h("h2", {}, "想更准，下一步做什么"), h("ul", { className: "list" }, r.told.next.map((x) => h("li", {}, x)))) : "",
    h("div", {}, h("h2", {}, "什么时候要小心"), r.weak.length || r.told?.careful?.length ? h("ul", { className: "list" }, [...(r.told?.careful || []), ...r.weak].map((w) => h("li", {}, w))) : h("p", {}, "没有发现特别容易出错的情况。"),
      h("p", { className: "small quiet", style: "margin-top:.75rem" }, `一共试了 ${r.effort.versions} 个版本。不满意的话，点图上任一站，可以从那里重来，现在的结果会保留。`)));
}

async function redefine(id, data, now) {
  const p = now.problem, base = {};
  for (const k of ["kind", "target", "span", "late", "capacity", "pool", "current", "soldout", "asis"]) if (p[k] != null) base[k] = p[k];
  base.under = p.under / p.over; base.wait = p.wait || 0; base.lead = p.lead - base.wait;
  const node = data.graph.nodes.find((n) => n.step === "定义问题" && n.branch === data.active) || data.graph.nodes.filter((n) => n.step === "定义问题").at(-1) || data.graph.nodes[0];
  confirmPage(id, await call(`/api/project/${id}/asks`, { json: { answers: base } }), node.id);
}

function side(id, data, now) {
  const n = data.graph.nodes.find((x) => x.id === picked), idle = now.status !== "进行中";
  if (!n && idle) return [h("h3", {}, "点一站，看看为什么"), h("p", { className: "small quiet" }, "每一站都能看到依据，也都能从那里重来。")];
  if (!n) {
    // 跑的时候旁边滚动播报：刚试了什么，留还是停，为什么
    const news = data.graph.nodes.filter((x) => x.step === "版本" && x.branch === data.active && x.verdict?.reason).slice(-7).reverse();
    const log = (now.log || []).slice(news.length ? -4 : -12).reverse();
    const doing = log.length ? [h("h3", {}, "Claude 在做什么"), h("ul", { className: "news" }, log.map((x) => h("li", { className: "small" }, x.text)))] : [];
    return [...doing, h("h3", {}, news.length ? "刚刚试了什么" : log.length ? "" : "点一站，看看为什么"), news.length ? h("ul", { className: "news" }, news.map((x) => h("li", {}, h("button", { className: "link", onclick: () => { picked = x.id; render(id, data, now); } }, lineOf(x, [])[0] === x.title ? x.title : `${lineOf(x, [])[0]}：${x.title}`),
      h("p", { className: "small" }, h("strong", {}, x.verdict.status === "停" ? "停。" : x.verdict.status === "让位" ? "让位。" : "留。"), x.verdict.reason)))) : "",
      h("p", { className: "small quiet" }, "跑完以后，还可以从任一站重来。")];
  }
  const back = async (extra) => { await call(`/api/project/${id}/back`, { json: { ref: n.id, ...extra } }); picked = null; watch(id); };
  const whose = n.data.line === "control" ? `${LINE.control[0]}，` : "";
  const out = [h("p", { className: "small quiet" }, n.step === "版本" ? (n.data.line === "合并" ? "合并" : `${whose}${columns(data.graph)[n.data.gen]}，${n.data.name}`) : n.step), h("h2", {}, n.title), n.step === "定稿" ? "" : h("p", { style: "margin-top:.5rem" }, n.why)];
  const row = (t, ...d) => out.push(h("dl", {}, h("dt", {}, t), h("dd", {}, ...d)));
  if (n.step === "定稿") {
    // 三个候选各一行，选中的加粗（字里也写着“选中”），下面是理由
    out.push(h("ul", { className: "list", style: "margin:.75rem 0" }, n.data.lines.map((l) => h("li", {}, l.endsWith("（选中）") ? h("strong", {}, l) : l))), h("p", {}, n.why));
  } else if (n.step === "版本") {
    const way = { 改错: "看它错在哪里，在它的代码上想出几处改动，这是其中一处，单独试过才算数", 交叉: "把另一个办法的长处搬过来几处，这是其中一处，单独试过才算数", 合成: "各自有用的改动叠在一起，再考一次", 换结构: "留着它学到的规律，换一种算法结构", 新血: "看过前面的得失，换一个思路重写" }[n.data.move];
    if (way) {
      const from = data.graph.edges.filter((e) => e.to === n.id).map((e) => data.graph.nodes.find((x) => x.id === e.from)).filter((x) => x?.step === "版本");
      row(n.data.move === "合成" ? "怎么来的" : "Claude 怎么改出来的", `${n.data.move}：${way}。`, from.length ? h("p", { className: "small" }, "父代：", ...from.flatMap((x, i) => [i ? "、" : "", h("button", { className: "link", onclick: () => { picked = x.id; render(id, data, now); } }, x.title)])) : "");
    }
    if (n.verdict.reason) row("结果", n.verdict.reason);
    if (n.verdict.text) row("成绩", n.verdict.text);
    row("怎么做的", n.data.how);
    if (n.notes) row("研究笔记", ["查实的规律", "试过的改动和结果", "否掉的猜想", "还没弄清的事"].filter((k) => n.notes[k]).map((k) => h("p", { className: "small notes" }, h("strong", {}, k + "："), n.notes[k])));
    if (n.found.length) row("它错在哪里", h("ul", {}, n.found.map((f) => h("li", {}, f.text))));
    if (idle) out.push(h("div", { className: "do" }, h("button", { className: "button", onclick: () => back({ action: "continue" }) }, "从这里继续改进"), h("button", { className: "button plain", onclick: () => back({ action: "use" }) }, "就用这个版本")));
  } else if (n.step === "定义问题") {
    Object.entries(n.data.card || {}).forEach(([k, v]) => row(k, v));
    if (n.data.talk?.length) row("怎么问清楚的", h("ul", { className: "list" }, n.data.talk.map((t) => h("li", { className: "small" }, h("strong", {}, t.who === "claude" ? "Claude：" : "你："), t.text))));
  } else if (n.step === "分析数据") {
    if (n.data.found?.length) row("Claude 查到的规律", h("ul", { className: "list" }, n.data.found.map((t) => h("li", {}, t))));
    n.data.facts.slice(1).forEach((f) => row(f.title, f.text));
  } else if (n.step === "测试办法") {
    row("开始前先检查评分", h("ul", {}, n.data.checks.map((c) => h("li", {}, (c.ok ? "通过：" : "没通过：") + c.name))));
  } else if (n.step === "候选方案" && n.data.plans) {
    const keys = new Set(n.data.plans.filter((p) => !p.skip && p.key !== "rule").map((p) => p.key));
    out.push(h("ul", { className: "list", style: "margin-top:1rem" }, n.data.plans.map((p) => h("li", {}, h("label", {}, idle && p.key !== "rule" && !/太多|超过|用不上/.test(p.skip || "") ? h("input", { type: "checkbox", checked: keys.has(p.key), style: "margin-right:.4rem", onchange: (e) => (e.target.checked ? keys.add(p.key) : keys.delete(p.key)) }) : "", h("strong", {}, p.name)),
      h("p", { className: "small" }, p.idea), h("p", { className: "small quiet" }, p.skip || p.why || `适合：${p.suits}`)))));
    if (idle) out.push(h("div", { className: "do" }, h("button", { className: "button", onclick: () => back({ action: "plans", keys: [...keys] }) }, "只用勾选的方案重来")));
  } else if (n.step === "候选方案" && n.data.source) {
    row("代码", h("pre", { className: "small", style: "white-space:pre-wrap" }, n.data.source));
  } else if (["验收", "可用的结果"].includes(n.step)) {
    out.push(h("ul", { className: "list", style: "margin-top:.75rem" }, n.data.lines.filter((l) => l !== n.why).map((l) => h("li", {}, l))));
    if (n.data.checked?.length) row("分情况的成绩", h("ul", {}, n.data.checked.map((c) => h("li", {}, `${c.where}：比最简单的办法${c.gain >= 0 ? "少" : "多"}错 ${Math.abs(c.gain * 100).toFixed(0)}%`))));
  }
  if (idle && ["描述问题", "定义问题", "分析数据", "测试办法"].includes(n.step)) out.push(h("div", { className: "do" }, h("button", { className: "button", onclick: () => redefine(id, data, now) }, "改问题定义")));
  return out;
}

function route() {
  clearTimeout(timer); picked = null; drawn = shown = grew = ""; seen = new Set();
  const id = location.hash.match(/^#\/([0-9a-z-]+)$/)?.[1];
  (id ? watch(id) : home()).catch(() => {});
}
window.addEventListener("hashchange", route);
route();
