"use strict";
const $ = (selector, root = document) => root.querySelector(selector);
const esc = (value) => String(value).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const bags = (n) => `${n} ${n === 1 ? "bag" : "bags"}`;
const page = $("#page"), sheet = $("#sheet");

let state = null;      // newest answer from /api/state
let current = "home";
let day = null;        // chosen day on Orders and Sales, null = today
let drawn = "";        // last HTML, so an unchanged page is left alone
let turn = 0;          // ignores answers that arrive after moving to another page
const openOrders = new Set();

// --- talking to the shop computer ---

async function api(path, body) {
  let answer;
  try {
    answer = await fetch(`/api/${path}`, body === undefined ? {} : {
      method: "POST", headers: { "Content-Type": "application/json", "X-Shop": "1" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("Cannot reach the shop computer. Check that it is on and has internet.");
  }
  if (answer.status === 401 && path !== "login") showLogin();
  const data = await answer.json().catch(() => null);
  if (!answer.ok) throw new Error(typeof data?.detail === "string" ? data.detail : "Please check what you entered.");
  return data;
}

let toastTimer;
function toast(text) {
  $("#toast").textContent = text;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { $("#toast").textContent = ""; }, 3500);
}

// --- words ---

const at = (stamp) => new Date(stamp.replace(" ", "T"));
const clock = (stamp, seconds) => at(stamp).toLocaleTimeString("en-IN",
  { hour: "numeric", minute: "2-digit", second: seconds ? "2-digit" : undefined, hour12: true });
const dateText = (iso) => at(`${iso} 00:00:00`).toLocaleDateString("en-IN", { weekday: "long", day: "numeric", month: "long" });
const span = (load) => clock(load.start) === clock(load.end) ? clock(load.start) : `${clock(load.start)} to ${clock(load.end)}`;
const lineText = (lines) => Object.entries(lines).map(([brand, n]) => `${brand} ${n}`).join(", ");
const seen = (load) => load.times.length - load.back.length;

// --- pieces ---

/** A pile of bags. Every pile uses the same scale, so a taller pile really has more. */
function pileArt(n, unit, low) {
  const drawnBags = Math.ceil(n / unit), rows = Math.ceil(drawnBags / 2), h = 11, height = rows * h + 2;
  let art = "";
  for (let i = 0; i < drawnBags; i++) {
    const row = Math.floor(i / 2), shift = row % 2 ? 3 : 0;
    art += `<rect x="${1 + shift + (i % 2) * 41}" y="${height - 1 - (row + 1) * h}" width="40" height="${h - 1}" rx="4.5"/>`;
  }
  return n > 0 ? `<svg viewBox="0 0 86 ${height}" fill="${low ? "#D98A86" : "var(--bag)"}" stroke="${low ? "var(--red)" : "var(--bag-edge)"}" aria-hidden="true">${art}</svg>` : "";
}

function piles() {
  const most = Math.max(...state.brands.map((b) => b.bags), 1);
  const unit = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((u) => most / u <= 24) || Math.ceil(most / 24);
  return `<div class="piles">${state.brands.map((b) => `
    <button class="pile ${b.low ? "low" : ""}" data-do="brand" data-brand="${esc(b.name)}">
      <span class="number">${b.bags}</span>${pileArt(b.bags, unit, b.low)}
      <span class="name">${esc(b.name)}<br><span class="note">${b.low ? "Order soon" : b.sold ? `${b.sold} sold today` : "&nbsp;"}</span></span>
    </button>`).join("")}</div>
    <p class="hint">${unit > 1 ? `One drawn bag is ${unit} bags. ` : ""}Tap a brand to correct it.</p>`;
}

function loadingBox() {
  const o = state.open;
  if (!o) return "";
  const extra = o.seen - o.billed;
  return `<section class="loading ${extra > 0 ? "over" : ""}">
    <div><h3>${o.kind === "SALE" ? "Loading for" : "Unloading from"} ${esc(o.party)}</h3><p>${esc(lineText(o.lines))}</p></div>
    <p class="number">${o.seen} <small>of ${bags(o.billed)}</small></p>
    <div class="bar"><i style="width:${Math.max(0, Math.min(100, 100 * o.seen / o.billed))}%"></i></div>
    ${extra > 0 ? `<p class="warn">${bags(extra)} more than the bill. Stop and check.</p>` : ""}
    <div class="row"><button class="main" data-do="finish" data-id="${o.id}">Finish order</button>
    <button class="quiet" data-do="cancel" data-id="${o.id}">Cancel order</button></div></section>`;
}

function orderRow(load) {
  const out = load.direction === "OUT", n = seen(load), key = `${load.direction}${load.start}${load.status}${load.party}`;
  const extra = n - load.billed;
  const status = {
    UNNAMED: '<span class="wait">Name not added</span>', COUNTED: "Before the last full count", MISTAKE: "Camera mistake",
    OPEN: `<span class="wait">Loading now, bill is ${load.billed}</span>`, CANCELLED: "Cancelled",
    DONE: extra === 0 ? '<span class="good">Matches the bill</span>'
      : `<span class="bad">Bill is ${load.billed}, camera saw ${n}</span>`,
  }[load.status];
  const names = Object.keys(load.lines);
  const brand = names.length === 1 ? names[0] : names.length ? names.join(" or ") : "Not known yet";
  const moves = [...load.times.map((t) => [t, out ? "Out" : "In"]), ...load.back.map((t) => [t, "Came back"])].sort();
  return `<details data-key="${esc(key)}" ${openOrders.has(key) ? "open" : ""}>
    <summary><span class="count ${out ? "" : "in"}"><span class="number">${n}</span>${out ? "went out" : "came in"}</span>
      <span><span class="who">${esc(load.party || (out ? "Customer not named" : "Supplier not named"))}</span><br>
      <span class="time">${span(load)}</span><br>${status}</span></summary>
    <div class="inside">
      ${names.length ? `<p>On the bill: ${esc(lineText(load.lines))}</p>` : ""}
      ${load.status === "UNNAMED" ? `<button class="main" data-do="name" data-ids="${load.ids.join()}">Add name and brand</button>` : ""}
      ${moves.length ? `<table><thead><tr><th>Bag</th><th>Time</th><th>Moved</th><th>Brand</th></tr></thead><tbody>
        ${moves.map(([t, move], i) => `<tr><td>${i + 1}</td><td>${clock(t, true)}</td><td>${move}</td><td>${esc(brand)}</td></tr>`).join("")}
        </tbody></table>` : "<p>The camera saw no bags for this order.</p>"}
    </div></details>`;
}

const newButton = '<button class="main new" data-do="new">New order</button>';
const dayPicker = () => `<input type="date" id="day" aria-label="Day" value="${day || state.today}" max="${state.today}">`;

// --- pages ---

const pages = {
  home() {
    if (!state.brands.length) return `<section><h2>Add your first brand</h2>
      <p>Enter each cement brand and how many bags are in the shop now.</p><br><button class="main" data-do="add">Add a brand</button></section>`;
    const todo = state.loads.filter((l) => l.status === "UNNAMED").map((l) =>
      `<li><div>${bags(l.times.length)} ${l.direction === "OUT" ? "went out" : "came in"} with no name<span>${span(l)}</span></div>
       <button class="plain" data-do="name" data-ids="${l.ids.join()}">Add name</button></li>`);
    const older = state.unnamed.out + state.unnamed.in - state.loads.reduce((n, l) => n + (l.status === "UNNAMED" ? l.times.length : 0), 0);
    if (older > 0) todo.push(`<li><div>${bags(older)} from earlier days with no name<span>Pick the day under Orders</span></div>
      <button class="plain" data-page="orders">Open</button></li>`);
    for (const b of state.brands.filter((b) => b.low))
      todo.push(`<li class="red"><div>${esc(b.name)} is low, ${bags(b.bags)} left<span>Your limit is ${b.limit}</span></div></li>`);
    if (state.difference > 0) todo.push(`<li class="red"><div>${state.difference} more ${state.difference === 1 ? "bag" : "bags"} went out than the bills say
      <span>Check the red orders, then count the stock</span></div><button class="plain" data-page="orders">Check</button></li>`);
    if (state.difference < 0) todo.push(`<li><div>${-state.difference} fewer ${state.difference === -1 ? "bag" : "bags"} went out than the bills say
      <span>The camera may have missed some</span></div></li>`);
    return `${loadingBox()}
      <section class="total"><div><p class="number">${state.total}</p><p>${state.total === 1 ? "bag" : "bags"} in the shop now</p></div>
        <div class="moves"><div><p class="number">${state.sold}</p><p>sold today</p></div><div><p class="number">${state.came}</p><p>came today</p></div></div>
        ${state.open ? "" : newButton}</section>
      ${todo.length ? `<section><h2>Needs your attention</h2><ul class="todo">${todo.join("")}</ul></section>` : ""}
      <section><h2>Stock by brand</h2>${piles()}</section>`;
  },

  async orders() {
    const loads = day ? await api(`loads?day=${day}`) : state.loads;
    return `${day ? "" : loadingBox()}<section><div class="top"><h2>${day ? dateText(day) : "Today's orders"}</h2><div class="tools">${dayPicker()}${state.open || !state.brands.length ? "" : newButton}</div></div><br>
      ${loads.length ? `<div class="orders">${loads.map(orderRow).join("")}</div>` : "<p>No bags moved on this day.</p>"}</section>`;
  },

  async sales() {
    const chosen = day || state.today, data = await api(`sales?day=${chosen}`);
    const sum = (key) => data.brands.reduce((n, row) => n + row[key], 0);
    const top = Math.max(...data.week.map((d) => d.sold), 1);
    const row = (name, r) => `<tr><td>${name}</td><td class="n">${r("sold")}</td><td class="n">${r("came")}</td>
      <td class="n">${r("closing")}</td></tr>`;
    return `<section class="top"><h2>${day ? dateText(day) : "Today's total sale"}</h2>${dayPicker()}</section>
      <section class="total"><div><p class="number">${sum("sold")}</p><p>${sum("sold") === 1 ? "bag" : "bags"} sold</p></div></section>
      ${data.unnamed ? `<ul class="todo"><li><div>${bags(data.unnamed)} have no name yet<span>They are not in this total</span></div>
        <button class="plain" data-page="orders">Open orders</button></li></ul>` : ""}
      ${data.brands.length ? `<section><h2>By brand</h2><table><thead><tr><th>Brand</th><th class="n">Sold</th><th class="n">Came</th><th class="n">Left</th></tr></thead>
        <tbody>${data.brands.map((b) => row(esc(b.brand), (key) => b[key])).join("")}</tbody>
        <tfoot>${row("Total", sum)}</tfoot></table></section>` : "<p>Nothing was saved for this day.</p>"}
      <section><h2>Last 7 days</h2><div class="week">${data.week.map((d) => `<button data-do="day" data-day="${d.day}" ${d.day === chosen ? "aria-current=true" : ""}
        aria-label="${dateText(d.day)}, ${bags(d.sold)} sold">${d.sold}<i style="height:${Math.round(125 * d.sold / top)}px"></i>
        ${at(`${d.day} 00:00:00`).toLocaleDateString("en-IN", { weekday: "short" })}</button>`).join("")}</div></section>
      <p><a href="/api/orders.csv" download>Download all orders for Excel</a></p>`;
  },

  async stock() {
    const changes = await api("corrections");
    return `<section><div class="top"><h2>Stock</h2><button class="plain" data-do="add">Add a brand</button></div>
      ${state.brands.length ? piles() : "<br><p>No brands yet.</p>"}</section>
      ${state.brands.length ? `<section><h2>Count the whole shop</h2><p>Do this once a week. It shows which brand is short.</p><br>
      <button class="plain" data-do="count">Start counting</button></section>` : ""}
      ${changes.length ? `<section><h2>Corrections</h2><div class="scroll"><table><thead><tr><th>When</th><th>Brand</th><th class="n">Bags</th><th>Why</th></tr></thead>
        <tbody>${changes.map((c) => `<tr><td>${at(c.time).toLocaleDateString("en-IN", { day: "numeric", month: "short" })}, ${clock(c.time)}</td><td>${esc(c.brand)}</td>
        <td class="n">${c.change > 0 ? "+" : ""}${c.change}</td><td>${esc(c.why)}</td></tr>`).join("")}</tbody></table></div></section>` : ""}`;
  },

  camera() {
    const c = state.camera;
    const choice = (mode, title, text) => `<button data-do="mode" data-mode="${mode}" aria-pressed="${c.mode === mode}"><b>${title}</b><span>${text}</span></button>`;
    return `<section><h2>Camera</h2><p class="${cameraText().bad ? "bad" : ""}">${cameraText().long}</p>
      ${c.slow ? '<p class="wait">This computer is slow for the video, so some bags may be missed.</p>' : ""}</section>
      ${c.running ? '<section><img class="picture" id="picture" alt="Live picture from the shop camera"><br><div class="top"><p>'
        + (c.line_drawn ? "Bags are counted when they cross the red line." : '<span class="wait">Check that the red line goes across the doorway.</span>')
        + '</p><button class="plain" data-do="line">Move the red line</button></div></section>' : ""}
      <section><h3>When should it count?</h3><br><div class="choices">
        ${choice("always", "Always", "Best. It rests by itself when nothing moves.")}
        ${c.hours ? choice("hours", "Shop hours only", `${clock(`2000-01-01 ${c.hours[0]}:00`)} to ${clock(`2000-01-01 ${c.hours[1]}:00`)}. Night is not watched.`) : ""}
        ${choice("off", "Off", "No bags are counted.")}</div></section>
      ${state.alerts.length ? `<section><h2>Recent alerts</h2><table><tbody>${state.alerts.map((a) =>
        `<tr><td class="time">${at(a.time).toLocaleDateString("en-IN", { day: "numeric", month: "short" })}, ${clock(a.time)}</td><td>${esc(a.text)}</td></tr>`).join("")}</tbody></table></section>` : ""}
      <section><button class="plain" data-do="logout">Sign out</button></section>`;
  },
};

function cameraText() {
  const c = state.camera;
  if (c.mode === "off") return { short: "Camera off", long: "The camera is off. Bags are not being counted.", bad: true };
  if (c.error) return { short: "Camera problem", long: "The camera has a problem. It is trying again by itself.", bad: true };
  if (!c.running) return c.mode === "hours" ? { short: "Shop closed", long: "The camera is resting until the shop opens.", bad: false }
    : { short: "Starting", long: "The camera is starting.", bad: false };
  if (!c.connected) return { short: "No video", long: "No video from the camera. Bags are not being counted.", bad: true };
  return { short: "Camera on", long: c.resting ? "The camera is on. Nothing is moving." : "The camera is on and counting.", bad: false };
}

async function draw() {
  const mine = ++turn;
  let html;
  try { html = await pages[current](); } catch (e) { if (mine === turn && state) toast(e.message); return; }
  if (mine !== turn || !state) return;
  const c = cameraText();
  $("#light").textContent = c.short;
  $("#light").classList.toggle("bad", c.bad);
  document.querySelectorAll("nav button").forEach((b) => b.dataset.page === current ? b.setAttribute("aria-current", "page") : b.removeAttribute("aria-current"));
  if (html === drawn || document.activeElement?.id === "day" && drawn) return;
  drawn = html;
  page.innerHTML = html;
  showPicture();
}

function go(name) {
  current = name; day = null; drawn = "";
  page.innerHTML = "";
  document.activeElement?.blur();
  scrollTo(0, 0);
  draw();
}

let picture = false;
async function showPicture() {
  if (picture) return;
  picture = true;
  while (current === "camera" && state && !document.hidden && $("#picture")) {
    try {
      const answer = await fetch("/api/camera.jpg");
      if (answer.status === 200) {
        const url = URL.createObjectURL(await answer.blob()), img = $("#picture");
        if (img) { img.onload = () => URL.revokeObjectURL(url); img.src = url; }
      }
    } catch { /* the next refresh shows the problem */ }
    await new Promise((done) => setTimeout(done, 400));
  }
  picture = false;
}

async function refresh() {
  try {
    state = await api("state");
    $("#login").hidden = true; $("#shop").hidden = $("#light").hidden = false;
    await draw();
  } catch (e) {
    if ($("#login").hidden && state) toast(e.message);
  }
}

function showLogin() {
  state = null; drawn = ""; page.innerHTML = "";
  if (sheet.open) sheet.close();
  $("#shop").hidden = $("#light").hidden = true;
  $("#login").hidden = false;
}

// --- forms, in a sheet over the page ---

const step = (brand, value, note = "") => `<div class="step"><span id="s-${esc(brand)}">${esc(brand)}<small>${note}</small></span>
  <button type="button" data-step="-1" aria-label="One less ${esc(brand)}">&minus;</button>
  <input type="number" inputmode="numeric" min="0" step="1" data-brand="${esc(brand)}" value="${value}" aria-labelledby="s-${esc(brand)}">
  <button type="button" data-step="1" aria-label="One more ${esc(brand)}">+</button></div>`;
const brandSteps = (value = 0) => `<div class="lines">${state.brands.map((b) => step(b.name, value, `${b.bags} in stock`)).join("")}</div>`;
const readLines = (form) => Object.fromEntries([...form.querySelectorAll("[data-brand]")].map((i) => [i.dataset.brand, Number(i.value || 0)]));

/** save(form) sends the form. watch(form) runs on every change. */
function openSheet(html, save, watch) {
  sheet.classList.remove("wide");
  sheet.innerHTML = `<form novalidate>${html}<p class="error" role="alert"></p>
    <div class="row"><button class="main">Save</button><button type="button" class="quiet" data-close>Close</button></div></form>`;
  const form = $("form", sheet), button = $(".main", form);
  if (form.dataset.save = $("[data-save]", form)?.dataset.save || "") button.textContent = form.dataset.save;
  form.addEventListener("click", (e) => {
    if (e.target.closest("[data-close]")) sheet.close();
    const plus = e.target.closest("[data-step]");
    if (plus) {
      const input = $("input", plus.parentElement);
      input.value = Math.max(0, Number(input.value || 0) + Number(plus.dataset.step));
      watch?.(form);
    }
  });
  form.addEventListener("input", () => watch?.(form));
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if ([...form.querySelectorAll("input[type=number]")].some((i) => i.validity.badInput || !/^\d*$/.test(i.value)))
      return void ($(".error", form).textContent = "Use whole numbers only.");
    button.disabled = true;
    try { const done = await save(form); sheet.close(); toast(done || "Saved"); await refresh(); }
    catch (error) { $(".error", form).textContent = error.message; }
    finally { button.disabled = false; }
  });
  watch?.(form);
  sheet.showModal();
}

const total = (form) => Object.values(readLines(form)).reduce((a, b) => a + b, 0);
const needName = (form) => { const name = form.party.value.trim(); if (!name) throw new Error("Enter the name."); return name; };

const actions = {
  new() {
    openSheet(`<h2 data-save="Start loading">New order</h2>
      <div class="two"><button type="button" data-kind="SALE" aria-pressed="true">Going out</button><button type="button" data-kind="DELIVERY" aria-pressed="false">Coming in</button></div>
      <label><span id="party">Customer name</span><input name="party" autocomplete="off" maxlength="100"></label>${brandSteps()}<p class="sum"></p>`,
      async (form) => {
        await api("orders", { kind: $("[aria-pressed=true]", form).dataset.kind, party: needName(form), lines: readLines(form) });
        return "Start loading now. The camera is counting.";
      }, (form) => { $(".sum", form).textContent = `${bags(total(form))} on the bill`; });
    sheet.querySelectorAll("[data-kind]").forEach((b) => b.addEventListener("click", () => {
      sheet.querySelectorAll("[data-kind]").forEach((x) => x.setAttribute("aria-pressed", x === b));
      $("#party").textContent = b.dataset.kind === "SALE" ? "Customer name" : "Supplier name";
    }));
  },

  async name(button) {
    const ids = button.dataset.ids.split(",").map(Number);
    const load = (day ? await api(`loads?day=${day}`) : state.loads).find((l) => l.ids.includes(ids[0]));
    if (!load) return toast("This order was already named.");
    const n = load.times.length, out = load.direction === "OUT";
    openSheet(`<div><h2>${bags(n)} ${out ? "went out" : "came in"}</h2><p>${span(load)}</p></div>
      <label>${out ? "Customer name" : "Supplier name"}<input name="party" autocomplete="off" maxlength="100"></label>
      ${brandSteps(state.brands.length === 1 ? n : 0)}<p class="sum"></p>
      <button type="button" class="quiet" id="mistake">Camera mistake, no bags moved</button>`,
      async (form) => { await api("loads/name", { ids: load.ids, party: needName(form), lines: readLines(form) }); },
      (form) => {
        const t = total(form);
        $(".sum", form).innerHTML = t === n ? `<span class="good">${t} of ${n} bags entered</span>`
          : `${t} of ${n} bags entered${t > n ? ". The camera saw fewer." : ""}`;
      });
    $("#mistake").addEventListener("click", () => confirmSheet("Remove this from the count?",
      `The camera counted ${bags(n)}, but nothing really moved. It stays in the list as a camera mistake.`, "Yes, remove",
      () => api("loads/mistake", { ids: load.ids })));
  },

  brand(button) {
    const b = state.brands.find((x) => x.name === button.dataset.brand);
    openSheet(`<h2>${esc(b.name)}</h2>${state.unnamed.out + state.unnamed.in ? '<p class="wait">Some bags have no name yet. Add those names first, or they will be taken off twice.</p>' : ""}
      <div class="lines">${step("Bags in the shop", b.bags)}${step("Tell me when it falls to", b.limit, "0 means never")}</div>
      <label id="why" hidden>Why are you changing the number?<select name="reason"><option>Counted again</option><option>Wrong number was typed</option><option>Damaged bags</option><option>Other</option></select></label>`,
      async (form) => {
        const [now, limit] = Object.values(readLines(form));
        await api("brands/edit", { brand: b.name, bags: now, limit, expected: b.bags, reason: form.reason.value });
      }, (form) => { $("#why", form).hidden = Object.values(readLines(form))[0] === b.bags; });
  },

  add() {
    openSheet(`<h2>Add a brand</h2><label>Brand name<input name="brand" autocomplete="off" maxlength="100" placeholder="UltraTech"></label>
      <div class="lines">${step("Bags in the shop now", 0)}</div>`,
      async (form) => { await api("brands", { brand: form.brand.value, bags: Object.values(readLines(form))[0] }); });
  },

  count() {
    openSheet(`<div><h2>Count the whole shop</h2><p>Count every brand and enter the real number.</p></div>
      <div class="lines">${state.brands.map((b) => step(b.name, "")).join("")}</div>`,
      async (form) => {
        if ([...form.querySelectorAll("[data-brand]")].some((i) => i.value === "")) throw new Error("Enter a number for every brand. Use 0 if there are none.");
        const wrong = Object.entries(await api("count", { lines: readLines(form) }));
        return wrong.length ? `Saved. Different from the list: ${wrong.map(([b, n]) => `${b} ${n > 0 ? "+" : ""}${n}`).join(", ")}` : "Saved. Everything matches.";
      });
  },

  finish(button) {
    const o = state.open, extra = o.seen - o.billed;
    confirmSheet("Finish this order?", `The bill is ${bags(o.billed)} and the camera saw ${o.seen}.${extra ? " These are different, so check first." : ""}`,
      "Finish order", () => api(`orders/${button.dataset.id}/finish`, {}));
  },

  cancel(button) {
    confirmSheet("Cancel this order?", state.open.seen ? `${bags(state.open.seen)} already moved. You will be asked for their name.` : "No bags have moved yet.",
      "Yes, cancel it", () => api(`orders/${button.dataset.id}/cancel`, {}));
  },

  async line() {
    const [start, answer] = await Promise.all([api("line"), fetch("/api/camera.jpg?plain=true")]);
    if (answer.status !== 200) return toast("There is no picture yet. Turn the camera on and wait a few seconds.");
    const photo = new Image();
    photo.alt = "Still picture from the camera";
    photo.src = URL.createObjectURL(await answer.blob());
    await photo.decode();
    let editor;
    openSheet(`<div data-save="Save line"><h2>Set the red line</h2><p>Drag the two red circles so the line goes across the doorway. Every bag must cross it to leave.</p></div>
      <div class="draw"><div></div></div><button type="button" class="plain" id="swap">Swap inside and outside</button>`,
      async () => { await api("line", editor.value()); return "Line saved. Carry one bag out and check that it is counted once."; });
    sheet.classList.add("wide");
    $(".draw", sheet).prepend(photo);
    editor = lineEditor($(".draw div", sheet), start, photo.naturalWidth, photo.naturalHeight);
    $("#swap").addEventListener("click", editor.swap);
  },

  async mode(button) {
    const mode = button.dataset.mode;
    if (mode === state.camera.mode) return;
    if (mode === "off") return confirmSheet("Turn the camera off?", "Bags will not be counted until you turn it on again.", "Turn off", () => api("camera", { mode }));
    await api("camera", { mode });
    await refresh();
  },

  day(button) { day = button.dataset.day === state.today ? null : button.dataset.day; draw(); },
  async logout() { await api("logout", {}); showLogin(); },
};

function confirmSheet(title, text, yes, run) {
  if (sheet.open) sheet.close();
  openSheet(`<h2 data-save="${yes}">${title}</h2><p>${text}</p>`, async () => { await run(); });
}

// --- events ---

document.addEventListener("click", async (e) => {
  const link = e.target.closest("[data-page]");
  if (link) return go(link.dataset.page);
  const button = e.target.closest("[data-do]");
  if (button) try { await actions[button.dataset.do](button); } catch (error) { toast(error.message); }
});
$("#light").addEventListener("click", () => go("camera"));
page.addEventListener("change", (e) => {
  if (e.target.id !== "day" || !e.target.value) return;
  day = e.target.value >= state.today ? null : e.target.value;
  e.target.blur();
  draw();
});
page.addEventListener("toggle", (e) => {
  const key = e.target.dataset?.key;
  if (key) e.target.open ? openOrders.add(key) : openOrders.delete(key);
}, true);
sheet.addEventListener("click", (e) => { if (e.target === sheet) sheet.close(); });
$("#show").addEventListener("change", (e) => { $("#login").password.type = e.target.checked ? "text" : "password"; });
$("#login").addEventListener("submit", async (e) => {
  e.preventDefault();
  const form = e.target, button = $(".main", form);
  button.disabled = true;
  $(".error", form).textContent = "";
  try {
    await api("login", { email: form.email.value, password: form.password.value });
    form.reset(); form.password.type = "password";
    await refresh();
  } catch (error) { $(".error", form).textContent = error.message; }
  finally { button.disabled = false; }
});

setInterval(() => { if (state && !document.hidden) refresh(); }, 2500);
document.addEventListener("visibilitychange", () => { if (state && !document.hidden) refresh(); });
refresh();
