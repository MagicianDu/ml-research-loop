"use strict";
/* 把演进图画成线路图：每种解法一条线，每个版本一站，停掉的是短支线，合成与合并是换乘站。 */
const LINE = {
  rule: ["旧例推算", "#6b7788"], linear: ["线索加减法", "#1769b5"], boost: ["层层提问", "#0b8a5a"], direct: ["直接算该备多少", "#d97400"],
  forest: ["多个专家投票", "#8a3fa0"], curve: ["带弯的加减法", "#0a8f9c"], near: ["找相似的旧例子", "#9a5b2a"], kernel: ["平滑拟合", "#c9386d"], smooth: ["平滑拼合", "#b3541e"], rhythm: ["规律加水平", "#2f7d32"], program: ["专用办法", "#1f2a44"], program2: ["另一个专用办法", "#6a4c93"], program3: ["按误差改进的办法", "#2f6f4f"], program4: ["第二次改进的办法", "#a8562c"], program5: ["第三次改进的办法", "#3b5ba5"], program6: ["第四次改进的办法", "#7a6a1f"],
  control: ["Claude 自己做", "#5b6472"],
};
const SPARE = ["#1769b5", "#0b8a5a", "#8a3fa0", "#d97400", "#0a8f9c", "#c9386d"];
const NS = "http://www.w3.org/2000/svg";
const PRE = ["描述问题", "定义问题", "分析数据", "测试办法", "候选方案"];
const LIVE = new Set(["留", "让位", "对照", "采用", "合成", undefined, "测试中"]);
const OWN = ["#1f2a44", "#a4500a", "#6a3fb0", "#0b7a53", "#b3261e", "#1769b5", "#7a6a00", "#c9386d"];

function el(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}
const clip = (s, n) => (s.length > n ? s.slice(0, n - 1) + "…" : s);

function lineOf(node, order) {
  const key = node.data.line;
  if (/^program\d*$/.test(key)) { const n = Number(key.slice(7)) || 1; return [`Claude 的办法 ${n}`, OWN[(n - 1) % OWN.length]]; }
  if (LINE[key]) return LINE[key];
  if (key === "合并") return ["合并", "#10233f"];
  return [node.title, SPARE[order.indexOf(key) % SPARE.length]];
}

/* 位置：横向是先后，纵向是不同的线。每次尝试占一条横带。
   同一代里被合成的几个改动上下排开，再汇到右边的换乘站。 */
const COL = 128, LEFT = 70, LANE = 62, JOIN = 122, ROW = 50, STUB = 16;
function layout(graph) {
  const at = new Map(), bands = [], versions = graph.nodes.filter((n) => n.step === "版本");
  const joins = (n) => n.data.move === "合成" || (n.data.move.startsWith("合并") && n.data.line !== "合并");
  const wide = new Set(versions.filter(joins).map((n) => n.data.gen));
  const checks = graph.nodes.filter((n) => n.step === "验收" && n.data.gen), settles = graph.nodes.filter((n) => n.step === "定稿");
  const last = Math.max(1, ...[...versions, ...checks, ...settles].map((n) => n.data.gen)), genX = [0, LEFT + 5 * COL];
  for (let g = 2; g <= last + 1; g++) genX[g] = genX[g - 1] + COL + 20 + (wide.has(g - 1) ? JOIN : 0);
  const names = [...new Set(graph.nodes.filter((n) => n.step !== "描述问题").map((n) => n.branch))];
  if (!names.length) names.push("第一次");
  let top = 58, width = genX[1] + COL;
  for (const name of names) {
    const own = graph.nodes.filter((n) => n.branch === name && n.step !== "描述问题"), mine = own.filter((n) => n.step === "版本");
    let y = top + 30;
    const first = y;
    // 对照线排在最上面一条
    for (const line of [...new Set(mine.map((n) => n.data.line))].sort((a, b) => (b === "control") - (a === "control"))) {
      let deepest = 0;
      for (const g of new Set(mine.map((n) => n.data.gen))) {
        const here = mine.filter((n) => n.data.line === line && n.data.gen === g);
        const stubs = here.filter((n) => !LIVE.has(n.verdict.status)), main = here.filter((n) => LIVE.has(n.verdict.status));
        const out = main.filter(joins), into = main.filter((n) => !joins(n));
        out.forEach((n, i) => at.set(n.id, { x: genX[g] + JOIN, y: y + i * ROW, main: true }));
        into.forEach((n, i) => at.set(n.id, { x: genX[g], y: y + i * ROW, main: true, lower: i > 0 }));
        const under = main.length ? Math.max(0, Math.max(into.length, out.length) - 1) * ROW + 24 : g === 1 ? 0 : 24;
        stubs.forEach((n, i) => at.set(n.id, { x: genX[g] + 6, y: y + under + STUB * i, main: false }));
        deepest = Math.max(deepest, Math.max(0, under - 24) + (stubs.length ? 12 + STUB * stubs.length : 0));
        for (const n of here) width = Math.max(width, at.get(n.id).x + COL);
      }
      const alive = mine.some((n) => n.data.line === line && at.get(n.id).main);
      y += alive ? LANE + deepest : 46 + STUB * (mine.filter((n) => n.data.line === line).length - 1);
    }
    const bottom = Math.max(y, top + 100), mid = mine.length ? (first + y - LANE) / 2 : top + 44;
    const end = Math.max(0, ...mine.map((n) => at.get(n.id).x), ...own.filter((n) => n.step === "验收" && n.data.gen).map((n) => genX[n.data.gen])) + COL * 0.9;
    for (const n of own) {
      if (n.step === "可用的结果" || (n.step === "验收" && !n.data.gen)) at.set(n.id, { x: end, y: mid, main: true, end: true });
      else if (n.step === "验收") {
        // 验收夹在两段演化中间，放在被验收的那个版本右边
        const from = at.get(graph.edges.find((e) => e.to === n.id)?.from);
        at.set(n.id, { x: genX[n.data.gen], y: from ? from.y : mid, main: true });
        width = Math.max(width, genX[n.data.gen] + COL);
      }
      else if (n.step === "定稿") {
        // 放在选中那一版的高度（lines 和 refs 次序一样）
        const picked = at.get(n.data.refs?.[n.data.lines?.findIndex((l) => l.endsWith("（选中）"))]);
        at.set(n.id, { x: genX[n.data.gen], y: picked ? picked.y : mid, main: true });
        width = Math.max(width, genX[n.data.gen] + COL);
      }
      else if (PRE.includes(n.step)) at.set(n.id, { x: LEFT + PRE.indexOf(n.step) * COL, y: mid + (n.title.startsWith("新线索") ? 34 : 0), main: true });
    }
    if (own.some((n) => ["验收", "可用的结果"].includes(n.step))) width = Math.max(width, end + COL * 0.6);
    bands.push({ name, top, bottom, mid });
    top = bottom + 34;
  }
  for (const n of graph.nodes) if (n.step === "描述问题") at.set(n.id, { x: LEFT, y: bands[0].mid, main: true });
  return { at, bands, width, height: top - 10, genX };
}

/* 线路图的走法：先平走，再斜着换到另一条线，最后平走进站。 */
function rail(a, b, slant = Infinity) {
  if (Math.abs(a.y - b.y) < 1) return `M${a.x} ${a.y}H${b.x}`;
  const room = Math.max(12, b.x - a.x), drop = Math.min(Math.abs(b.y - a.y), room * 0.5, slant), turn = b.x - Math.min(18, room * 0.25);
  if (b.x <= a.x) return `M${a.x} ${a.y}C${a.x + 50} ${a.y} ${b.x - 70} ${b.y} ${b.x} ${b.y}`;
  return `M${a.x} ${a.y}H${Math.max(a.x, turn - drop)}L${turn} ${b.y}H${b.x}`;
}

/* 每一列叫什么。合并、验收、加入最新数据各占一列，不算一代，所以代数接着往下数。 */
function columns(graph) {
  const made = graph.nodes.filter((n) => n.step === "版本"), checks = graph.nodes.filter((n) => n.step === "验收" && n.data.gen);
  const settles = graph.nodes.filter((n) => n.step === "定稿");
  const names = [""];
  let count = 0;
  for (let g = 1; g <= Math.max(0, ...[...made, ...checks, ...settles].map((n) => n.data.gen || 0)); g++) {
    const here = made.filter((n) => n.data.gen === g);
    // 研究阶段的第几版不算一代
    const study = g > 1 && here.length && here.every((n) => n.data.move === "研究" || n.data.move === "自己做");
    names.push(checks.some((n) => n.data.gen === g) ? "验收" : !here.length && settles.some((n) => n.data.gen === g) ? "定稿" : here.some((n) => n.data.move === "加入最新数据") ? "加入最新数据" : here.length && here.every((n) => n.data.line === "合并") ? "合并" : study ? `第 ${g} 版` : `第 ${++count} 代`);
  }
  return names;
}

function drawMap(graph, { chosen, selected, seen, onPick, room, busy }) {
  const { at, bands, width, height, genX } = layout(graph);
  const scale = room ? Math.min(1, room / width) : 1;
  const svg = el("svg", { width: width * scale, height: height * scale, viewBox: `0 0 ${width} ${height}`, role: "group", "aria-label": "演进图" });
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const order = [...new Set(graph.nodes.filter((n) => n.step === "版本").map((n) => n.data.line))];
  const route = new Set();
  const walk = (id) => { if (route.has(id)) return; route.add(id); graph.edges.filter((e) => e.to === id).forEach((e) => walk(e.from)); };
  if (chosen) {
    walk(chosen);
    // 验收和终点排在版本后面，从已经走过的路接着往后连
    ["定稿", "验收", "可用的结果"].forEach((step) => graph.nodes.filter((n) => n.step === step && graph.edges.some((e) => e.to === n.id && route.has(e.from))).forEach((n) => route.add(n.id)));
  }

  PRE.forEach((name, i) => svg.append(el("text", { x: LEFT + i * COL, y: 24, "text-anchor": "middle", class: "head" }, name)));
  const heads = columns(graph);
  heads.forEach((name, g) => g && svg.append(el("text", { x: genX[g], y: 24, "text-anchor": "middle", class: "head" }, name)));
  bands.forEach((b, i) => {
    if (bands.length > 1) {
      if (i) svg.append(el("line", { x1: 0, x2: width, y1: b.top - 16, y2: b.top - 16, stroke: "#c9d4e0", "stroke-dasharray": "2 5" }));
      svg.append(el("text", { x: 14, y: b.top + 4, class: "faint" }, b.name));
    }
  });

  const paint = (id) => { const n = byId.get(id); return n.step === "版本" ? lineOf(n, order)[1] : "#10233f"; };
  const rank = (e) => (route.has(e.from) && route.has(e.to) ? 2 : at.get(e.to)?.main ? 1 : 0);
  for (const e of [...graph.edges].sort((a, b) => rank(a) - rank(b))) {
    const a = at.get(e.from), b = at.get(e.to), from = byId.get(e.from), to = byId.get(e.to);
    if (!a || !b) continue;
    /* 停掉的尝试只连自己那条线，借鉴的来源在选中时才显示，免得图上乱。Claude 改出来的版本例外：父代是谁一定要看得见 */
    if (!b.main && !/^program/.test(to.data.line) && from.step === "版本" && from.data.line !== to.data.line && selected !== e.to && !(to.data.line === "合并" && graph.edges.find((x) => x.to === e.to) === e)) continue;
    const back = from.branch !== to.branch && from.step !== "描述问题";
    const strong = rank(e) === 2, main = b.main, lone = from.data.line === "control" || to.data.line === "control";  // 对照线：虚线
    svg.append(el("path", {
      // 从别处汇进定稿、从对照线汇出去的，到跟前才拐：长斜线会穿过一大片字
      // “各出一半”和演化版同一列：从左边绕过去，不在它的名字上打圈
      d: to.data.move === "各出一半" && Math.abs(a.x - b.x) < 1 ? `M${a.x} ${a.y}C${a.x - 40} ${a.y} ${b.x - 40} ${b.y} ${b.x} ${b.y}`
        : rail(a, b, to.step === "定稿" || lone && from.step === "版本" && from.data.line !== to.data.line ? 40 : undefined), fill: "none", stroke: main ? (lone ? LINE.control[1] : paint(e.to)) : "#b9c4d0", "stroke-width": main ? (strong ? 6 : 4) : 1.75, "stroke-linejoin": "round",
      opacity: chosen && main && !strong ? 0.32 : 1, ...(lone ? { "stroke-dasharray": "6 5" } : back ? { "stroke-dasharray": "3 6" } : {}),
    }));
  }
  // 还没有版本时，标出正在做的那一站，免得看起来像停住了
  const lane = busy && !graph.nodes.some((n) => n.step === "版本" && n.branch === busy) && bands.find((b) => b.name === busy);
  const done = Math.max(...graph.nodes.filter((n) => n.branch === busy || n.step === "描述问题").map((n) => PRE.indexOf(n.step)));
  if (lane && done >= 0 && done < PRE.length - 1) {
    const x = LEFT + done * COL;
    svg.append(el("path", { d: `M${x} ${lane.mid}H${x + COL}`, stroke: "#8593a3", "stroke-width": 3, "stroke-dasharray": "2 7", "stroke-linecap": "round" }),
      el("circle", { cx: x + COL, cy: lane.mid, r: 7.5, fill: "#ffd54a", stroke: "#10233f", "stroke-width": 2, class: "beating" }),
      el("text", { x: x + COL, y: lane.mid + 28, "text-anchor": "middle", class: "faint" }, "正在做"));
  }
  const inbound = {};
  graph.edges.forEach((e) => (inbound[e.to] = (inbound[e.to] || 0) + 1));
  for (const n of graph.nodes) {
    const p = at.get(n.id);
    if (!p) continue;
    const status = n.verdict?.status, faded = chosen && !route.has(n.id);
    const label = n.step === "版本" ? `${n.title}。${n.verdict?.reason || "正在测试"}` : `${n.step}：${n.title}`;
    const g = el("g", { class: `station${selected === n.id ? " on" : ""}${seen.has(n.id) ? "" : " new"}`, tabindex: 0, role: "button", "aria-label": label, "data-id": n.id, transform: `translate(${p.x} ${p.y})` });
    g.append(el("title", {}, label), el("circle", { r: p.main ? 15 : 9, class: "halo" }), el("circle", { r: 14, fill: "transparent" }));
    if (!p.main) {
      g.append(el("line", { x1: 0, x2: 0, y1: -5, y2: 5, stroke: "#8593a3", "stroke-width": 3 }), el("text", { x: 8, y: 4, class: "faint", style: "font-size:11px" }, clip(n.title, 8)));
    } else {
      const joint = (inbound[n.id] || 0) > 1, color = paint(n.id);
      g.append(el("circle", { r: joint ? 10 : 7.5, fill: "#fff", stroke: joint || n.step !== "版本" ? "#10233f" : color, "stroke-width": joint ? 4.5 : 4, opacity: faded ? 0.55 : 1 }));
      if (p.end) g.append(el("circle", { r: 3.5, fill: "#10233f" }));
      // 别的尝试在这一列还有版本时，列头写的不是“定稿”，站上自己写
      if (n.step === "定稿" && heads[n.data.gen] !== "定稿") g.append(el("text", { y: -15, "text-anchor": "middle" }, "定稿"));
      if (n.step === "版本" && !["测试中", undefined].includes(status)) {
        const gain = n.verdict.gain, text = n.data.gen === 1 && !n.data.line.startsWith("program") ? lineOf(n, order)[0] : clip(n.title, p.lower ? 7 : 9), side = n.data.gen === 1 ? -4 : p.lower ? -14 : 0;
        const better = n.data.gen > 1 && gain >= 5e-4;
        g.append(el("text", { y: better ? -27 : -15, x: side, "text-anchor": side ? "start" : "middle", ...(faded ? { class: "faint" } : {}) }, text));
        if (better) g.append(el("text", { y: -14, x: side, "text-anchor": side ? "start" : "middle", class: "faint", style: "font-size:11px" }, `错误少 ${(gain * 100).toFixed(1)}%`));
      }
    }
    g.addEventListener("click", () => onPick(n.id));
    g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onPick(n.id); } });
    svg.append(g);
  }
  return svg;
}
