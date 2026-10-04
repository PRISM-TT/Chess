"use strict";
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
let credential = "", state = null, selectedTournament = "", selectedGame = "", page = "arena", refreshing = false, fetchedAt = 0, reasonAction = null;
const startingFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const pieces = {k:"♚",q:"♛",r:"♜",b:"♝",n:"♞",p:"♟",K:"♔",Q:"♕",R:"♖",B:"♗",N:"♘",P:"♙"};
function error(message) { $("error").textContent = message; $("error").classList.remove("hidden"); clearTimeout(error.timer); error.timer = setTimeout(() => $("error").classList.add("hidden"), 10000); }
async function api(path, method="GET", body) {
  const response = await fetch(path, {method, headers:{Authorization:`Bearer ${credential}`, ...(body ? {"Content-Type":"application/json"} : {})}, ...(body ? {body:JSON.stringify(body)} : {})});
  if (!response.ok) { let detail = `Request failed (${response.status})`; try { const data = await response.json(); detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail); } catch {} throw new Error(detail); }
  return response.headers.get("content-type")?.includes("json") ? response.json() : response.text();
}
function teamName(entryId) { const entry = state?.entries.find(e => e.id === entryId); return state?.teams.find(t => t.id === entry?.team_id)?.name || entryId || "Waiting for predecessor"; }
function tournament() { return state?.tournaments.find(t => t.id === selectedTournament); }
function currentGame() { return state?.games.find(g => g.id === selectedGame); }
function short(id) { return id ? id.slice(-8) : "—"; }
function timeText(seconds) { seconds = Math.max(0, Math.ceil(seconds)); return `${String(Math.floor(seconds/60)).padStart(2,"0")}:${String(seconds%60).padStart(2,"0")}`; }
function board(fen=startingFen) {
  const cells = [];
  fen.split(" ")[0].split("/").forEach((row,r) => { let c=0; for (const char of row) { const expanded = /[1-8]/.test(char) ? Array(Number(char)).fill("") : [char]; for (const piece of expanded) {
    cells.push(`<div class="square ${(r+c)%2 ? "dark" : ""}">${c===0 ? `<small class="coordinate">${8-r}</small>` : ""}${r===7 ? `<small class="coordinate file-label">${"abcdefgh"[c]}</small>` : ""}${piece ? `<span class="${piece===piece.toUpperCase() ? "light-piece" : ""}">${pieces[piece] || ""}</span>` : ""}</div>`); c++;
  } } });
  $("board").innerHTML = cells.join("");
  $("board").setAttribute("aria-label", `Chess position: ${fen}`);
}
function clocks() {
  const g = currentGame();
  if (!g) { $("white-clock").textContent = $("black-clock").textContent = "—:—"; return; }
  const elapsed = g.status === "running" ? (Date.now()-fetchedAt)/1000 : 0;
  for (const colour of ["white","black"]) {
    $(`${colour}-clock`).textContent = timeText(g.clock[colour] - (g.side_to_move===colour ? elapsed : 0));
    document.querySelector(`.player.${colour}`).classList.toggle("to-move", g.status==="running" && g.side_to_move===colour);
  }
}
function renderGame() {
  const g = currentGame(); board(g?.fen); clocks();
  $("white-name").textContent = g ? teamName(g.white) : "White";
  $("black-name").textContent = g ? teamName(g.black) : "Black";
  $("game-heading").textContent = g ? `${g.phase==="armageddon" ? "Armageddon" : "Main game"} · ${short(g.id)}` : "Waiting for a game";
  $("game-status").textContent = g ? `${g.status.replaceAll("_"," ")} · ${g.result || `${g.side_to_move} to move`}${g.reason ? ` · ${g.reason.replaceAll("_"," ")}` : ""}` : "Select or create a tournament to begin.";
  $("suspend-game").disabled = !g || g.status!=="running";
  $("suspend-game").classList.toggle("hidden", g?.status==="suspended");
  $("resume-game").classList.toggle("hidden", g?.status!=="suspended");
  $("download-pgn").disabled = !g;
  $("move-list").innerHTML = g?.moves.length ? g.moves.map((m,i) => `<span>${Math.floor(i/2)+1}${i%2 ? "…" : "."} ${esc(m)}</span>`).join("") : '<p class="hint">Moves appear after the authoritative controller accepts them.</p>';
}
function renderArena() {
  const trees = state.tournaments;
  if (!trees.some(t => t.id===selectedTournament)) selectedTournament = trees.at(-1)?.id || "";
  $("tournament-select").innerHTML = trees.length ? trees.map(t => `<option value="${esc(t.id)}">${t.kind==="practice" ? "Hosted practice" : "Final evaluation"} · ${short(t.id)} · seed ${t.seed}</option>`).join("") : '<option>No tournaments yet</option>';
  $("tournament-select").value = selectedTournament;
  const t = tournament();
  $("run-tournament").disabled = !t || t.status==="completed";
  const games = state.games.filter(g => g.tournament_id===selectedTournament);
  if (!games.some(g => g.id===selectedGame)) selectedGame = games.find(g => ["running","suspended"].includes(g.status))?.id || games.at(-1)?.id || "";
  $("game-select").innerHTML = games.length ? games.map(g => `<option value="${esc(g.id)}">${short(g.id)} · ${esc(g.status)}</option>`).join("") : '<option>No games yet</option>';
  $("game-select").value = selectedGame;
  const decisive = t?.matches.filter(m => m.status!=="bye") || [];
  const complete = decisive.filter(m => m.status==="completed").length;
  $("match-progress").textContent = `${complete} / ${t ? 2*t.entries.length-2 : 0}`;
  if (t) {
    $("match-list").innerHTML = t.matches.filter(m => m.status!=="bye").map(m => {
      const stage = {W:"WINNERS",L:"LOSERS",F:"GRAND FINAL"}[m.stage];
      const names = m.entrants.length ? m.entrants : [null,null];
      return `<article class="match ${m.game_id===selectedGame ? "selected" : ""}"><div class="match-header"><span>${stage} / R${m.round}</span><span class="match-state ${esc(m.status)}">${esc(m.status.toUpperCase())}</span></div>${names.map(e => `<div class="match-team ${e && m.winner===e ? "winner" : ""}"><span>${esc(teamName(e))}</span><span>${e && m.winner===e ? "↗" : e ? t.losses[e] : ""}</span></div>`).join("")}<div class="match-header"><span>${m.phase==="armageddon" ? "ARMAGEDDON" : esc(m.id)}</span>${m.status==="held" ? `<button data-retry="${esc(m.id)}">Retry held match</button>` : m.game_id ? `<button data-game="${esc(m.game_id)}">View game</button>` : ""}</div></article>`;
    }).join("");
    if (t.status==="completed") $("match-list").insertAdjacentHTML("afterbegin", `<article class="match selected"><span class="eyebrow">CHAMPION</span><h2>${esc(teamName(t.champion))}</h2><p class="hint">Runner-up: ${esc(teamName(t.runner_up))}</p></article>`);
  }
  $("queued").textContent=state.inference.queued; $("running").textContent=state.inference.running; $("completed").textContent=state.inference.completed;
  $("capacity").textContent=`Admission limit: ${state.capacity.matches} concurrent matches / ${state.capacity.sequences} active sequences. Ordinary queueing counts on the mover's clock.`;
  renderGame();
}
function renderEntries() {
  $("entry-count").textContent=state.entries.length;
  $("entries-list").innerHTML=state.teams.length ? `<div class="entries-grid">${state.teams.map(t => {const entries=state.entries.filter(e=>e.team_id===t.id); return `<article class="entry-card panel"><h3>${esc(t.name)}</h3><span class="utility">${esc(t.id)}</span>${entries.map(e=>`<p>${esc(e.model_id)}<span class="utility">${esc(e.id)}<br>Image: ${esc(e.image_digest)}<br>Adapter: ${esc(e.adapter?.digest || "None")}</span><span class="badge">${esc(e.status)}${e.development ? " / rehearsal" : ""}</span></p>`).join("") || '<p class="hint">No validated entry. Capture and validate a submission with the intake worker.</p>'}</article>`;}).join("")}</div>` : '<div class="panel empty"><span>♙</span><h3>No teams registered.</h3><p>Add a team to begin intake or a local rehearsal.</p></div>';
  $("submissions-list").innerHTML=state.submissions.length ? state.submissions.map(s=>`<div class="submission-row"><span>${esc(s.id)}</span><span>${esc(s.state)}</span><span>${esc(s.source_commit)}</span></div>`).join("") : '<p class="hint">Captured source versions and build/validation outcomes appear here.</p>';
}
function renderRelease() {
  $("release-heading").textContent=state.release.ready ? "Official release checks passed." : "Development is open. Official release is gated.";
  $("release-list").innerHTML=state.release.errors.length ? state.release.errors.map(e=>`<div class="check-row"><span class="check-symbol">○</span><span>${esc(e)}</span></div>`).join("") : '<div class="check-row"><span class="check-symbol">✓</span>Approved configuration and rehearsal attestations are present.</div>';
  $("model-list").innerHTML=Object.entries(state.models).map(([id,m])=>`<div class="model-row"><div><b>${esc(id)}</b><p class="hint">${esc(m.checkpoint)}<br>${esc(m.revision)}</p></div><div>${esc(m.backend)}<p class="hint">${esc(m.quantization)} · ${m.weight_bits} bits<br>${m.context_tokens} context tokens</p></div><div>${m.compatibility_verified ? "Compatibility verified" : "Compatibility pending"}<p class="hint">${m.resident_verified ? "Residency verified" : "Residency pending"}</p></div></div>`).join("");
}
async function refresh() {
  if (!credential || refreshing) return;
  refreshing=true;
  try { state=await api("/v1/operator/state"); fetchedAt=Date.now(); $("connection").textContent="Control plane connected"; $("mode").textContent=state.release.mode==="official" ? "Official" : "Development"; renderArena(); renderEntries(); renderRelease(); }
  catch(e) { $("connection").textContent="Connection interrupted"; error(e.message); }
  finally { refreshing=false; }
}
async function audit() { try {const events=await api("/v1/operator/audit"); $("audit-list").innerHTML=events.reverse().map(e=>`<article class="audit-row"><time>${esc(new Date(e.body.at*1000).toLocaleString())}</time><div><b>${esc(e.kind.replaceAll("_"," "))}</b><p class="utility">${esc(e.target)} · ${esc(e.body.actor)}</p><p>${esc(JSON.stringify(e.body.detail))}</p></div></article>`).join("") || '<div class="empty">No audit events yet.</div>';}catch(e){error(e.message);} }
function switchPage(next) {page=next; document.querySelectorAll(".page").forEach(e=>e.classList.toggle("hidden",e.id!==`page-${next}`)); document.querySelectorAll(".nav").forEach(e=>e.classList.toggle("active",e.dataset.page===next)); if(next==="audit" && credential) audit();}
function reason(title, label, action) {$("reason-heading").textContent=title; $("reason-submit").textContent=label; $("reason").value=""; reasonAction=action; $("reason-dialog").showModal();}
async function download(path,name) {const text=await api(path); const url=URL.createObjectURL(new Blob([text],{type:"application/x-chess-pgn"})); const a=document.createElement("a"); a.href=url;a.download=name;a.click();URL.revokeObjectURL(url);}
$("login-form").addEventListener("submit",async event=>{event.preventDefault();credential=$("credential").value.trim();try{state=await api("/v1/operator/state"); $("login").classList.add("hidden");$("workspace").classList.remove("hidden");$("sign-out").classList.remove("hidden");$("credential").value="";await refresh();}catch(e){credential="";error(e.message);}});
$("sign-out").addEventListener("click",()=>{credential="";state=null;$("workspace").classList.add("hidden");$("login").classList.remove("hidden");$("sign-out").classList.add("hidden");$("connection").textContent="Disconnected";});
document.querySelectorAll(".nav").forEach(e=>e.addEventListener("click",()=>switchPage(e.dataset.page)));
document.querySelectorAll("[data-close]").forEach(e=>e.addEventListener("click",()=>e.closest("dialog").close()));
$("tournament-select").addEventListener("change",e=>{selectedTournament=e.target.value;selectedGame="";renderArena();});
$("game-select").addEventListener("change",e=>{selectedGame=e.target.value;renderArena();});
$("new-tournament").addEventListener("click",()=>{if(!state)return;$("seed").value=crypto.getRandomValues(new Uint32Array(1))[0];$("entry-options").innerHTML=state.entries.filter(e=>e.status==="valid").map(e=>`<label class="check-label"><input type="checkbox" name="entry" value="${esc(e.id)}">${esc(teamName(e.id))} · ${esc(e.model_id)} · ${short(e.id)}</label>`).join("") || '<p class="hint">Add at least two validated entries first.</p>';$("official").checked=state.release.mode==="official";$("tournament-dialog").showModal();});
$("tournament-form").addEventListener("submit",async event=>{event.preventDefault();try{const t=await api("/v1/operator/tournaments","POST",{entries:[...document.querySelectorAll('[name="entry"]:checked')].map(e=>e.value),seed:Number($("seed").value),kind:$("tournament-kind").value,official:$("official").checked});selectedTournament=t.id;selectedGame="";$("tournament-dialog").close();await refresh();}catch(e){error(e.message);}});
$("run-tournament").addEventListener("click",async()=>{try{await api(`/v1/operator/tournaments/${selectedTournament}/run`,"POST");await refresh();}catch(e){error(e.message);}});
$("new-team").addEventListener("click",()=>{$("demo-options").classList.toggle("hidden",state.release.mode==="official");$("demo-model").innerHTML=Object.keys(state.models).map(id=>`<option>${esc(id)}</option>`).join("");$("team-dialog").showModal();});
$("team-form").addEventListener("submit",async event=>{event.preventDefault();try{const t=await api("/v1/operator/teams","POST",{name:$("team-name").value});$("team-dialog").close();$("team-name").value="";$("team-token").value=t.token;$("token-dialog").showModal();if(state.release.mode==="development" && $("demo-entry").checked)await api("/v1/operator/demo-entries","POST",{team_id:t.id,model_id:$("demo-model").value});await refresh();}catch(e){error(e.message);}});
$("token-dialog").addEventListener("close",()=>{$("team-token").value="";});
$("suspend-game").addEventListener("click",()=>reason("Suspend both agents & clocks","Suspend",text=>api(`/v1/operator/games/${selectedGame}/suspend`,"POST",{reason:text})));
$("resume-game").addEventListener("click",async()=>{try{await api(`/v1/operator/games/${selectedGame}/resume`,"POST");await refresh();}catch(e){error(e.message);}});
$("download-pgn").addEventListener("click",()=>download(`/v1/operator/games/${selectedGame}/pgn`,`${selectedGame}.pgn`).catch(e=>error(e.message)));
$("match-list").addEventListener("click",e=>{const gameButton=e.target.closest("[data-game]");const retryButton=e.target.closest("[data-retry]");if(gameButton){selectedGame=gameButton.dataset.game;renderArena();}if(retryButton){const match=retryButton.dataset.retry;reason("Replay the held game","Authorize replay",text=>api(`/v1/operator/tournaments/${selectedTournament}/matches/${match}/retry`,"POST",{reason:text}));}});
$("reason-form").addEventListener("submit",async event=>{event.preventDefault();try{await reasonAction($("reason").value);$("reason-dialog").close();await refresh();}catch(e){error(e.message);}});
$("refresh-audit").addEventListener("click",audit);
$("change-capacity").addEventListener("click",()=>{if(!state)return;$("match-limit").max=state.capacity.maximum_matches;$("match-limit").value=state.capacity.matches;$("capacity-reason").value="";$("capacity-dialog").showModal();});
$("capacity-form").addEventListener("submit",async event=>{event.preventDefault();try{await api("/v1/operator/capacity","POST",{active_matches:Number($("match-limit").value),reason:$("capacity-reason").value});$("capacity-dialog").close();await refresh();}catch(e){error(e.message);}});
board(); setInterval(refresh,1000);setInterval(clocks,100);
fetch("/health").then(r=>r.json()).then(h=>{$("connection").textContent="Control plane available";$("mode").textContent=h.mode==="official" ? "Official" : "Development";}).catch(()=>{$("connection").textContent="Control plane unavailable";});
