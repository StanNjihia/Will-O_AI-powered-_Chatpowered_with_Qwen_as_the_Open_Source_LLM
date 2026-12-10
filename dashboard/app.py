"""Will-O operations dashboard.

    streamlit run dashboard/app.py        (or double-click RUN-DASHBOARD.cmd)

Reads only what Will-O already writes to logs/:

    events-*.jsonl   one line per question, per turned-away reader, per visit
    uptime-*.jsonl   one line per monitor probe (scripts/monitor.py)
    alerts.jsonl     every down / recovered / degraded transition
    last-run.txt     the nightly article update

Nothing here talks to the model or changes anything. It is safe to leave open.

COLOURS were computed, not chosen by eye: the Willow house hues stepped into
the dark-mode lightness band and checked for colour-blind separation, normal
vision and contrast against the card surface. Status colours (up, degraded,
down) are reserved for state, never reused for a data series, and always sit
beside a word.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import births_panel
import ewene_panel

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
DB = ROOT / "index" / "willo.db"

# --- validated palette (see module docstring) -------------------------------
BG, CARD, CARD2 = "#0a1628", "#0f2035", "#152a45"
T1, T2, T3 = "#e8edf4", "#8fa3be", "#5a7190"
ACCENT = "#06add0"                        # UI chrome only, never a data mark
SERIES = {"fast": "#08a2c3", "reasoned": "#a89203"}
BAR = "#08a2c3"                           # single-hue magnitude
STATUS = {"up": "#51a67c", "degraded": "#c38301", "down": "#c73e2d"}
GRID = "rgba(143,163,190,0.12)"

st.set_page_config(page_title="Will-O operations", page_icon="◆", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lato:wght@300;400;700;900&display=swap');
html, body, [class*="css"], .stMarkdown, .stMetric {{ font-family: 'Lato', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 600px at 20% -10%, #10294a 0%, {BG} 55%, #040a14 100%); }}
.block-container {{ max-width: 1200px; padding-top: 1.6rem; }}
.eyebrow {{ color:{ACCENT}; font-weight:900; letter-spacing:.14em; font-size:.72rem; text-transform:uppercase; }}
h1.hero {{ font-weight:900; font-size:2.1rem; margin:.15rem 0 .2rem; color:{T1}; }}
h1.hero span {{ color:{ACCENT}; }}
.stand {{ color:{T2}; font-size:.95rem; margin-bottom:.4rem; }}
.tile {{ background:{CARD}; border:1px solid rgba(6,173,208,.15); border-radius:14px;
        padding:14px 16px 12px; border-left:3px solid var(--acc,{ACCENT}); height:100%; }}
.tile .k {{ color:{T2}; font-size:.74rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; }}
.tile .v {{ color:{T1}; font-size:1.75rem; font-weight:900; line-height:1.15; margin-top:4px; }}
.tile .s {{ color:{T3}; font-size:.78rem; margin-top:2px; }}
.pill {{ display:inline-block; padding:2px 10px; border-radius:999px; font-weight:900; font-size:.8rem; }}
.sechead {{ color:{T1}; font-weight:900; font-size:1.05rem; margin:1.1rem 0 .35rem;
           border-bottom:1px solid rgba(6,173,208,.15); padding-bottom:.3rem; }}
.note {{ color:{T3}; font-size:.78rem; }}
</style>""", unsafe_allow_html=True)


# --- loading -----------------------------------------------------------------
def _read_jsonl(paths) -> list[dict]:
    rows = []
    for path in paths:
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue          # a half-written last line costs one row
        except OSError:
            continue
    return rows


def _frame(rows: list[dict], since: datetime) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty or "ts" not in df:
        return pd.DataFrame()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    return df[df["ts"] >= since].sort_values("ts")


@st.cache_data(ttl=20)
def load(days: int):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    def recent(prefix):
        cutoff = (since - timedelta(days=1)).date().isoformat()
        return [p for p in sorted(LOGS.glob(f"{prefix}-*.jsonl"))
                if p.stem.split("-", 1)[1] >= cutoff]
    events = _frame(_read_jsonl(recent("events")), since)
    uptime = _frame(_read_jsonl(recent("uptime")), since)
    alerts = _frame(_read_jsonl([LOGS / "alerts.jsonl"]), since - timedelta(days=30))
    return events, uptime, alerts


@st.cache_data(ttl=60)
def nightly() -> dict:
    out = {}
    try:
        for line in (LOGS / "last-run.txt").read_text(encoding="utf-8-sig").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


@st.cache_data(ttl=30)
def cache_stats() -> dict:
    """Read straight from the cache file, read-only: the dashboard changes nothing."""
    path = ROOT / "cache" / "answers.db"
    if not path.exists():
        return {"entries": 0, "hits": 0, "saved": 0}
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            n, hits, saved_ms = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(hits),0), COALESCE(SUM(hits*gen_ms),0) FROM answers"
            ).fetchone()
        finally:
            conn.close()
        return {"entries": n, "hits": hits, "saved": saved_ms / 1000}
    except sqlite3.Error:
        return {"entries": 0, "hits": 0, "saved": 0}


@st.cache_data(ttl=300)
def index_stats() -> dict:
    try:
        conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        try:
            docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            newest = conn.execute("SELECT MAX(published) FROM documents").fetchone()[0]
        finally:
            conn.close()
        return {"docs": docs, "newest": (newest or "")[:10]}
    except sqlite3.Error:
        return {}


# --- small pieces -------------------------------------------------------------
def tile(label: str, value, sub: str = "", accent: str = ACCENT) -> str:
    return (f'<div class="tile" style="--acc:{accent}"><div class="k">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


def tiles(items: list[tuple]) -> None:
    for col, item in zip(st.columns(len(items)), items):
        col.markdown(tile(*item), unsafe_allow_html=True)


def pill(state: str) -> str:
    words = {"up": "● UP", "degraded": "▲ DEGRADED", "down": "✕ DOWN", "unknown": "? NO DATA"}
    colour = STATUS.get(state, T3)
    return (f'<span class="pill" style="background:{colour}22;color:{colour};'
            f'border:1px solid {colour}">{words.get(state, state)}</span>')


def style(fig: go.Figure, height: int = 300, legend: bool = False) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor=CARD, plot_bgcolor=CARD,
        font=dict(family="Lato, sans-serif", color=T2, size=12),
        showlegend=legend, bargap=0.25,
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=T1)),
        hoverlabel=dict(bgcolor=CARD2, font=dict(color=T1, family="Lato")),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=T2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=T2))
    return fig


def data_view(df: pd.DataFrame, label: str = "Show the numbers") -> None:
    """Every chart has its table: identity is never colour alone."""
    with st.expander(label):
        st.dataframe(df, use_container_width=True, hide_index=True)


def fmt_secs(s: float) -> str:
    s = int(s or 0)
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60} min"
    return f"{s // 60} min {s % 60} s" if s >= 60 else f"{s} s"


# --- page ---------------------------------------------------------------------
st.markdown('<div class="eyebrow">Willow Health Media · internal</div>'
            '<h1 class="hero">Will-O <span>operations</span></h1>'
            '<div class="stand">Is it up, is it keeping up, and is it useful. '
            'Built from the logs Will-O writes; reader questions appear only where '
            'they found no coverage, and never for a crisis.</div>', unsafe_allow_html=True)

RANGES = {"Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30}
left, right = st.columns([3, 1])
choice = left.segmented_control("Period", list(RANGES), default="Last 7 days",
                                label_visibility="collapsed") or "Last 7 days"
days = RANGES[choice]
if right.button("Refresh now", use_container_width=True):
    st.cache_data.clear()

events, uptime, alerts = load(days)


# --- EWENE watcher banner -----------------------------------------------------
# The EWENE live dashboard is a separate project kept fresh by an hourly watcher on this PC.
# Its alerts surface here, above the tabs, so they are seen whichever tab is open. Quiet when
# healthy: the detail lives in the EWENE tab.
@st.fragment(run_every="60s")
def ewene_banner():
    e = ewene_panel.read()
    if e["state"] == "down":
        st.error(f"**{e['headline']}** · {e['detail']}", icon="🚨")
    elif e["state"] == "degraded":
        st.warning(f"**{e['headline']}** · {e['detail']}", icon="⚠️")


ewene_banner()


# --- Live births tracker banner ----------------------------------------------
# The births tracker is another project kept fresh by its own hourly watcher. Like the EWENE
# banner this sits above the tabs, shows only when something is wrong, and is quiet when healthy.
@st.fragment(run_every="60s")
def births_banner():
    b = births_panel.read()
    if b["state"] == "down":
        st.error(f"**{b['headline']}** · {b['detail']}", icon="🚨")
    elif b["state"] == "degraded":
        st.warning(f"**{b['headline']}** · {b['detail']}", icon="⚠️")


births_banner()

questions = events[~events["kind"].isin(["visit", "turned_away"])] if not events.empty else events
turned = events[events["kind"] == "turned_away"] if not events.empty else events
visits = events[events["kind"] == "visit"] if not events.empty else events

(tab_health, tab_traffic, tab_speed, tab_readers, tab_editorial, tab_feedback,
 tab_conversations, tab_ewene, tab_births) = st.tabs(
    ["Health", "Traffic", "Speed & quality", "Readers", "Editorial", "Feedback", "Conversations",
     "EWENE watcher", "Live births tracker"])


# ============================== HEALTH ======================================
with tab_health:

    @st.fragment(run_every="30s")
    def live_status():
        """Re-reads the newest monitor probe every 30 s, without reloading the page."""
        _, fresh, fresh_alerts = load(1)
        services = [("api", "Answering service"), ("ollama", "Model (Qwen)"), ("widget", "Widget page")]
        if fresh.empty:
            st.warning("No monitor data yet. Start scripts/monitor.py "
                       "(RUN-DASHBOARD.cmd does) and this fills within 30 seconds.")
            return
        last = fresh.iloc[-1]
        age = (datetime.now(timezone.utc) - last["ts"]).total_seconds()
        stale = age > 120
        cols = st.columns(4)
        previous = fresh.iloc[-2] if len(fresh) > 1 else last
        for col, (key, label) in zip(cols, services):
            note = f"{int(last.get(key + '_ms') or 0)} ms to respond"
            if stale:
                state = "unknown"
            elif not last.get(key) and not previous.get(key):
                # Two misses in a row: the same rule the monitor alerts on.
                state = "down"
            elif not last.get(key):
                # One miss. The monitor does not alert on a single blip -- a
                # restart or one slow reply -- and this tile must not flash
                # DOWN at whoever is watching while the alert stays quiet.
                state, note = "degraded", "missed one probe; checking again"
            elif key == "api" and last.get("api_status") not in (None, "ok"):
                state = "degraded"
            else:
                state = "up"
            col.markdown(tile(label, pill(state), note, STATUS.get(state, T3)),
                         unsafe_allow_html=True)
        mem, tot = last.get("gpu_mem_mb"), last.get("gpu_mem_total_mb")
        util = last.get("gpu_util")
        cols[3].markdown(tile("GPU", f"{int(util)}%" if pd.notna(util) else "—",
                              f"{int(mem):,} of {int(tot):,} MB in use" if pd.notna(mem) and pd.notna(tot) else "no NVIDIA GPU found"),
                         unsafe_allow_html=True)
        st.markdown(f'<div class="note">Last probe {int(age)} s ago'
                    + (" — <b>the monitor may have stopped</b>" if stale else "") + "</div>",
                    unsafe_allow_html=True)

        # Open incidents: a "down" or "degraded" alert with no recovery after
        # it -- AND the latest probe agreeing it is still so. The monitor only
        # writes "recovered"/"healthy" for a recovery it witnesses, so after a
        # restart a week-old "degraded" stayed on screen as though current
        # (2026-10-21: the traffic simulation's 14 October alert).
        if not fresh_alerts.empty:
            for service, grp in fresh_alerts.groupby("service"):
                last_event = grp.iloc[-1]
                up_now = last.get(service) if service in last.index else None
                still_down = up_now is not None and pd.notna(up_now) and not bool(up_now)
                status_now = last.get("api_status")
                still_degraded = (service == "api" and isinstance(status_now, str)
                                  and status_now != "ok")
                if last_event["event"] == "down" and still_down:
                    st.error(f"**{service} is DOWN** since {last_event['ts']:%d %b %H:%M} UTC — "
                             f"{last_event.get('detail', '')}", icon="🚨")
                elif last_event["event"] == "degraded" and still_degraded:
                    st.warning(f"**{service} is degraded** — {last.get('problems') or last_event.get('detail', '')}",
                               icon="⚠️")

    live_status()

    st.markdown('<div class="sechead">Uptime</div>', unsafe_allow_html=True)
    if uptime.empty:
        st.info("No uptime history for this period yet.")
    else:
        items = []
        # Planned maintenance is not downtime. Those probes are kept in the
        # strip below, marked, but left out of the percentage.
        planned = uptime["maintenance"].notna() if "maintenance" in uptime else pd.Series(False, index=uptime.index)
        scored = uptime[~planned]
        for key, label in [("api", "Answering service"), ("ollama", "Model"), ("widget", "Widget page")]:
            if key in scored and len(scored):
                pct = 100 * scored[key].astype(bool).mean()
                state = "up" if pct >= 99.5 else "degraded" if pct >= 95 else "down"
                items.append((f"{label} uptime", f"{pct:.2f}%",
                              f"{len(scored):,} probes" + (f", {int(planned.sum())} in maintenance" if planned.any() else ""),
                              STATUS[state]))
        tiles(items)

        # Status strip: one row per service, one mark per probe.
        strip = uptime.melt(id_vars="ts", value_vars=[c for c in ("api", "ollama", "widget") if c in uptime],
                            var_name="service", value_name="up")
        strip["state"] = strip["up"].map({True: "up", False: "down"})
        fig = go.Figure()
        for state in ("up", "down"):
            sub = strip[strip["state"] == state]
            fig.add_trace(go.Scatter(
                x=sub["ts"], y=sub["service"].map({"api": "Answering", "ollama": "Model", "widget": "Widget"}),
                mode="markers", name=state.upper(),
                marker=dict(symbol="line-ns", size=14, line=dict(width=3, color=STATUS[state])),
                hovertemplate="%{y}: " + state.upper() + "<br>%{x|%d %b %H:%M}<extra></extra>"))
        st.plotly_chart(style(fig, 190, legend=True), use_container_width=True)

    st.markdown('<div class="sechead">Incidents</div>', unsafe_allow_html=True)
    if alerts.empty:
        st.success("No downtime or degradation recorded.", icon="✅")
    else:
        rows, open_down = [], {}
        for _, a in alerts.iterrows():
            if a["event"] == "down":
                open_down[a["service"]] = a
            elif a["event"] == "recovered" and a["service"] in open_down:
                d = open_down.pop(a["service"])
                rows.append({"service": a["service"], "went down": d["ts"], "back": a["ts"],
                             "lasted": fmt_secs(a.get("downtime_seconds")), "cause": d.get("detail", "")})
        for svc, d in open_down.items():
            rows.append({"service": svc, "went down": d["ts"], "back": "STILL DOWN",
                         "lasted": "ongoing", "cause": d.get("detail", "")})
        if rows:
            inc = pd.DataFrame(rows).sort_values("went down", ascending=False)
            st.dataframe(inc, use_container_width=True, hide_index=True)
            total_down = sum(r.get("downtime_seconds", 0) or 0 for _, r in alerts.iterrows()
                             if r["event"] == "recovered")
            st.markdown(f'<div class="note">{len(rows)} incident(s), {fmt_secs(total_down)} '
                        f'of downtime in total.</div>', unsafe_allow_html=True)
        else:
            st.success("No downtime recorded in this period.", icon="✅")
        with st.expander("Every alert raised"):
            st.dataframe(alerts[["ts", "service", "event", "detail"]].sort_values("ts", ascending=False),
                         use_container_width=True, hide_index=True)

    st.markdown('<div class="sechead">Content freshness</div>', unsafe_allow_html=True)
    run, idx = nightly(), index_stats()
    last_run = run.get("last run", "never")
    try:
        run_age = (datetime.now() - datetime.fromisoformat(last_run)).days
    except ValueError:
        run_age = None
    run_ok = run.get("exit code") == "0"
    run_state = "up" if run_ok and run_age is not None and run_age <= 2 else "degraded" if run_ok else "down"
    tiles([
        ("Nightly update", pill(run_state),
         f"last ran {last_run}" + (f" ({run_age} days ago)" if run_age is not None else ""), STATUS[run_state]),
        ("Articles indexed", f"{idx.get('docs', 0):,}", f"newest published {idx.get('newest', '—')}"),
        ("Update took", run.get("elapsed", "—"), run.get("index after", "")),
    ])
    if run_age is not None and run_age > 2:
        st.warning(f"The nightly update has not run for {run_age} days. Readers are being "
                   "answered from an index that is missing everything published since.", icon="⚠️")


# ============================== TRAFFIC =====================================
with tab_traffic:
    busy = int((turned["reason"] == "busy").sum()) if not turned.empty else 0
    limited = int((turned["reason"] == "rate_limited").sum()) if not turned.empty else 0
    capped = int((turned["reason"] == "daily_cap").sum()) if not turned.empty else 0
    asked = len(questions) + busy + limited + capped
    # Answered past capacity with the model held back (willo/load.py). Since
    # 2026-10-14 this replaces "asked to try again": the reader gets the
    # reporting as links instead of an error.
    reasons = (questions["shed_reason"].dropna().value_counts()
               if not questions.empty and "shed_reason" in questions else pd.Series(dtype=int))
    shed_busy = int(reasons.get("busy", 0))
    shed_limit = int(reasons.get("session_limit", 0) + reasons.get("address_limit", 0)
                     + reasons.get("in_flight", 0))
    shed_cap = int(reasons.get("daily_cap", 0))
    # Turned away entirely -- only possible before 2026-10-14, when limits and
    # a busy GPU ended in an error instead of a quick answer.
    refused = busy + limited + capped
    tiles([
        ("Questions asked", f"{asked:,}", f"over {choice.lower()}"),
        ("Answered", f"{len(questions):,}", f"{100 * len(questions) / asked:.0f}% of asked" if asked else ""),
        ("Quick: GPU busy", f"{shed_busy:,}", "links, model held back",
         STATUS["degraded"] if shed_busy else ACCENT),
        ("Quick: reader limits", f"{shed_limit:,}", "per conversation / address"),
        ("Quick: daily cap", f"{shed_cap:,}", "model answers spent for today",
         STATUS["down"] if shed_cap else ACCENT),
        ("Turned away", f"{refused:,}", "errors (before quick answers)"),
    ])
    st.markdown('<div class="note">"Quick answers" is the clearest sign the GPU is too small for '
                'the audience: every answer slot was taken, so the reader was given Willow\'s '
                'reporting as links straight away instead of a written answer. A few in a '
                'spike is the system working; many every day means it is time for a bigger '
                'GPU or a second one.</div>', unsafe_allow_html=True)

    if questions.empty:
        st.info("No questions in this period yet.")
    else:
        st.markdown('<div class="sechead">Questions over time</div>', unsafe_allow_html=True)
        freq = "h" if days <= 1 else "D"
        per = questions.set_index("ts").resample(freq).size().rename("questions").reset_index()
        fmt = "%H:%M" if freq == "h" else "%d %b"
        fig = go.Figure(go.Bar(x=per["ts"], y=per["questions"], marker_color=BAR,
                               marker_cornerradius=4,
                               hovertemplate="%{x|" + fmt + "}<br>%{y} questions<extra></extra>"))
        # Day-sized bars labelled in hours read as hourly data. Match the axis
        # to the bin.
        fig.update_xaxes(tickformat=fmt, dtick=None if freq == "h" else 86400000)
        st.plotly_chart(style(fig, 260), use_container_width=True)
        data_view(per)

        if not turned.empty:
            st.markdown('<div class="sechead">Readers turned away, by reason</div>', unsafe_allow_html=True)
            tw = (turned.set_index("ts").groupby("reason").resample(freq).size()
                  .rename("count").reset_index())
            names = {"busy": "Asked to try again", "rate_limited": "Rate limited", "daily_cap": "Daily cap"}
            tw["reason"] = tw["reason"].map(names)
            fig = go.Figure()
            for i, (reason, grp) in enumerate(tw.groupby("reason")):
                fig.add_trace(go.Bar(x=grp["ts"], y=grp["count"], name=reason,
                                     marker_color=[BAR, SERIES["reasoned"], STATUS["down"]][i % 3],
                                     marker_cornerradius=4))
            fig.update_layout(barmode="stack")
            st.plotly_chart(style(fig, 240, legend=True), use_container_width=True)
            data_view(tw)

        st.markdown('<div class="sechead">What came back</div>', unsafe_allow_html=True)
        labels = {"generated": "Answered from reporting", "not_covered": "Not covered by Willow",
                  "refusal": "Refused (medical advice)", "crisis": "Crisis response",
                  "withheld": "Withheld by the checks", "courtesy": "Greeting or thanks",
                  "recent": "Latest articles", "topic": "Topic reading list",
                  "quick": "Quick answer (busy)"}
        mix = questions["kind"].map(lambda k: labels.get(k, k)).value_counts().sort_values()
        fig = go.Figure(go.Bar(x=mix.values, y=mix.index, orientation="h", marker_color=BAR,
                               marker_cornerradius=4, text=mix.values, textposition="outside",
                               textfont=dict(color=T1),
                               hovertemplate="%{y}: %{x}<extra></extra>"))
        st.plotly_chart(style(fig, 40 + 38 * len(mix)), use_container_width=True)


# ============================== SPEED & QUALITY =============================
with tab_speed:
    answered = questions[questions["kind"].isin(["generated", "not_covered", "withheld"])] \
        if not questions.empty else questions
    if answered.empty or "ms" not in answered:
        st.info("No answers in this period yet.")
    else:
        secs = answered["ms"].dropna() / 1000
        # Only answers that RECORDED whether they reasoned. Events from before
        # the field existed have no value, and counting them as "did not
        # reason" understated the share (it read 9% when it was not).
        recorded = answered["reasoned"].dropna() if "reasoned" in answered else pd.Series(dtype=bool)
        reasoned = answered.get("reasoned", pd.Series(dtype=bool)).fillna(False).astype(bool)
        withheld = (answered["kind"] == "withheld").mean() * 100
        regen = answered.get("regenerated", pd.Series(dtype=bool)).fillna(False).astype(bool).mean() * 100
        tiles([
            ("Median answer", f"{secs.median():.0f} s", "half of readers waited less"),
            ("Slowest 10%", f"{secs.quantile(.9):.0f} s+", "the wait a reader notices"),
            ("Reasoned", f"{100 * recorded.astype(bool).mean():.0f}%" if len(recorded) else "—",
             f"of {len(recorded)} answers that recorded it" if len(recorded) else "not recorded yet"),
            ("Withheld", f"{withheld:.1f}%", "failed the checks twice",
             STATUS["degraded"] if withheld > 10 else ACCENT),
            ("Retried", f"{regen:.0f}%", "failed once, then passed"),
        ])

        st.markdown('<div class="sechead">Answer cache</div>', unsafe_allow_html=True)
        cache = cache_stats()
        hits_seen = answered["cached"].dropna().astype(bool) if "cached" in answered else pd.Series(dtype=bool)
        tiles([
            ("Served from cache", f"{100 * hits_seen.mean():.0f}%" if len(hits_seen) else "—",
             f"of {len(hits_seen)} answers that recorded it" if len(hits_seen) else "not recorded yet"),
            ("GPU time saved", fmt_secs(cache["saved"]), "answers not written twice"),
            ("Answers held", f"{cache['entries']:,}", f"reused {cache['hits']:,} times"),
        ])
        st.markdown('<div class="note">A cached answer is reused only when the question and '
                    'the evidence retrieved for it are identical, and never skips the crisis '
                    'check, the refusals or a reader\'s quote budget.</div>', unsafe_allow_html=True)

        st.markdown('<div class="sechead">How long readers waited</div>', unsafe_allow_html=True)
        sp = answered.assign(secs=answered["ms"] / 1000,
                             mode=reasoned.map({True: "Reasoned", False: "Fast"}))
        fig = go.Figure()
        for mode, colour in (("Fast", SERIES["fast"]), ("Reasoned", SERIES["reasoned"])):
            sub = sp[sp["mode"] == mode]
            if not sub.empty:
                fig.add_trace(go.Box(y=sub["secs"], name=f"{mode} ({len(sub)})", marker_color=colour,
                                     line=dict(width=2), boxpoints="all", jitter=.35, pointpos=0,
                                     marker=dict(size=8, line=dict(width=2, color=CARD)),
                                     hovertemplate="%{y:.0f} s<extra></extra>"))
        fig.update_yaxes(title=dict(text="seconds", font=dict(color=T2)))
        st.plotly_chart(style(fig, 300, legend=True), use_container_width=True)
        st.markdown('<div class="note">Each dot is one answer. Reasoning is switched on for '
                    'questions with figures to compare, and on any retry.</div>', unsafe_allow_html=True)

        if "violations" in answered and answered["violations"].notna().any():
            st.markdown('<div class="sechead">Why answers were withheld</div>', unsafe_allow_html=True)
            reasons = answered["violations"].dropna().explode().value_counts().sort_values()
            fig = go.Figure(go.Bar(x=reasons.values, y=reasons.index, orientation="h",
                                   marker_color=BAR, marker_cornerradius=4,
                                   text=reasons.values, textposition="outside", textfont=dict(color=T1)))
            st.plotly_chart(style(fig, 40 + 38 * len(reasons)), use_container_width=True)


# ============================== READERS =====================================
with tab_readers:
    st.markdown('<div class="note">A visit is recorded once, anonymously, when it ends: how '
                'long it lasted and how many questions were asked. Nothing links it to the '
                'questions themselves, so no reader\'s session can be reassembled.</div>',
                unsafe_allow_html=True)
    crises = int((questions["kind"] == "crisis").sum()) if not questions.empty else 0
    if visits.empty:
        tiles([("Visits", "0", "none ended in this period yet"),
               ("Crisis responses", f"{crises}", "count only; never the words", STATUS["down"] if crises else ACCENT)])
        st.info("Visits are recorded when a reader has been idle long enough for the session "
                "to close, so the first ones appear a while after traffic starts.")
    else:
        tiles([
            ("Visits", f"{len(visits):,}", "with at least one question"),
            ("Time per visit", fmt_secs(visits["seconds"].median()), "median"),
            ("Questions per visit", f"{visits['turns'].mean():.1f}", "average"),
            ("Came back with a follow-up", f"{100 * (visits['turns'] > 1).mean():.0f}%", "asked 2 or more"),
            ("Crisis responses", f"{crises}", "count only; never the words",
             STATUS["down"] if crises else ACCENT),
        ])
        st.markdown('<div class="sechead">How long visits last</div>', unsafe_allow_html=True)
        fig = go.Figure(go.Histogram(x=visits["seconds"] / 60, nbinsx=20, marker_color=BAR,
                                     marker_line=dict(width=2, color=CARD),
                                     hovertemplate="%{x:.0f} min: %{y} visits<extra></extra>"))
        fig.update_xaxes(title=dict(text="minutes", font=dict(color=T2)))
        st.plotly_chart(style(fig, 260), use_container_width=True)

        # One row per reader visit: the time an individual reader spent with
        # Will-O in one sitting. Anonymous by construction -- the row holds
        # when the visit ended, how long it lasted and how many questions it
        # had, and nothing else, so it cannot be tied to a person or to what
        # they asked. A reader who comes back later is a new row.
        st.markdown('<div class="sechead">Each reader\'s visit</div>', unsafe_allow_html=True)
        per = visits.sort_values("ts", ascending=False).copy()
        per["Ended"] = pd.to_datetime(per["ts"]).dt.tz_convert("Africa/Nairobi").dt.strftime("%d %b, %H:%M")
        per["Time spent"] = per["seconds"].map(fmt_secs)
        per["Questions"] = per["turns"].astype(int)
        per["Per question"] = (per["seconds"] / per["turns"].clip(lower=1)).map(fmt_secs)
        tiles([("Longest visit", fmt_secs(per["seconds"].max()), "one reader, one sitting"),
               ("Total time with Will-O", fmt_secs(per["seconds"].sum()), "all visits in period"),
               ("Visits over 5 minutes", f"{int((per['seconds'] > 300).sum()):,}",
                f"of {len(per):,}")])
        st.dataframe(per[["Ended", "Time spent", "Questions", "Per question"]],
                     hide_index=True, use_container_width=True,
                     height=min(420, 38 + 35 * len(per)))
        st.caption("Time spent runs from a reader's first question to their last, so a "
                   "one-question visit shows 0 s and time reading the final answer is not "
                   "counted. Times are Nairobi time. A visit closes after 30 minutes without "
                   "a question; a reader who returns after that starts a new visit.")


# ============================== EDITORIAL ===================================
with tab_editorial:
    st.markdown('<div class="sechead">What readers wanted that Willow has not published</div>',
                unsafe_allow_html=True)
    st.markdown('<div class="note">Not faults: the audience naming what the newsroom has not '
                'commissioned. Questions asked more than once are the strongest signal.</div>',
                unsafe_allow_html=True)
    gaps = questions[(questions["kind"] == "not_covered")] if not questions.empty else questions
    if gaps.empty or "q" not in gaps:
        st.info("No uncovered questions in this period.")
    else:
        g = (gaps["q"].dropna().value_counts().rename_axis("question").reset_index(name="times asked"))
        st.dataframe(g, use_container_width=True, hide_index=True)

    st.markdown('<div class="sechead">The reporting Will-O points readers to most</div>',
                unsafe_allow_html=True)
    if questions.empty or "cited" not in questions:
        st.info("No citations in this period.")
    else:
        cited = questions["cited"].dropna().explode().dropna()
        top = cited.value_counts().head(12).sort_values()
        names = top.index.map(lambda u: u.rstrip("/").rsplit("/", 1)[-1].replace("-", " ")[:60])
        fig = go.Figure(go.Bar(x=top.values, y=names, orientation="h", marker_color=BAR,
                               marker_cornerradius=4, text=top.values, textposition="outside",
                               textfont=dict(color=T1), customdata=top.index,
                               hovertemplate="%{customdata}<br>cited %{x} times<extra></extra>"))
        st.plotly_chart(style(fig, 40 + 34 * len(top)), use_container_width=True)
        data_view(top.rename_axis("article").reset_index(name="times cited"))

# ============================== CONVERSATIONS ===============================
# The anonymous transcripts (service/conversations.py): for checking that
# Will-O answered properly -- above all, that personal medical questions were
# declined well. No reader identity is stored; crisis messages never are.
with tab_conversations:
    conv_dir = LOGS / "conversations"
    turns = _read_jsonl(sorted(conv_dir.glob("*.jsonl"))) if conv_dir.exists() else []
    if not turns:
        st.info("No conversations logged yet. They appear here as readers use Will-O.")
    else:
        cv = pd.DataFrame(turns)
        for col in ("question", "answer", "kind", "intent", "violations", "conv", "turn", "ts"):
            if col not in cv:
                cv[col] = ""
        convs = cv["conv"].nunique()
        refusals = cv[(cv["kind"] == "refusal") & (cv["intent"] == "medical_advice")]
        tiles([
            ("Conversations", f"{convs:,}", f"{len(cv):,} questions"),
            ("Medical refusals", f"{len(refusals):,}", "the answers to check first", STATUS["degraded"]),
            ("Withheld", f"{(cv['kind'] == 'withheld').sum():,}", "checks stopped the written answer"),
            ("Not covered", f"{(cv['kind'] == 'not_covered').sum():,}", "subjects readers wanted"),
        ])
        kinds = sorted(k for k in cv["kind"].dropna().unique() if k)
        left, right = st.columns([2, 3])
        chosen = left.multiselect("Kind of answer", kinds,
                                  default=[k for k in ("refusal", "withheld") if k in kinds])
        search = right.text_input("Search questions and answers", "")
        shown = cv[cv["kind"].isin(chosen)] if chosen else cv
        if search.strip():
            s = search.strip().lower()
            shown = shown[shown["question"].str.lower().str.contains(s, regex=False)
                          | shown["answer"].str.lower().str.contains(s, regex=False)]
        st.markdown(f'<div class="note">{len(shown):,} questions match. Newest first. '
                    'Pick a conversation below to read it in order.</div>', unsafe_allow_html=True)
        st.dataframe(shown.sort_values("ts", ascending=False)[["ts", "kind", "intent", "question", "answer", "conv"]],
                     use_container_width=True, hide_index=True)
        ids = list(dict.fromkeys(shown.sort_values("ts", ascending=False)["conv"]))
        if ids:
            pick = st.selectbox("Read a whole conversation", ids)
            whole = cv[cv["conv"] == pick].sort_values(["ts", "turn"])
            for _, r in whole.iterrows():
                st.markdown(f"**Reader** · {r['ts']}")
                st.text(r["question"])
                st.markdown(f"**Will-O** · {r['kind']}" + (f" · {r['intent']}" if r["intent"] else ""))
                st.text(r["answer"])

# ============================== FEEDBACK ====================================
# The newsroom test (RUN-NEWSROOM-TEST.cmd): one line per thumbs press, and a
# second line with the same id when a comment follows. The last line wins.
with tab_feedback:
    rows = _read_jsonl([LOGS / "feedback.jsonl"]) if (LOGS / "feedback.jsonl").exists() else []
    if not rows:
        st.info("No newsroom feedback yet. It appears here once colleagues test Will-O "
                "through RUN-NEWSROOM-TEST.cmd and press thumbs up or down.")
    else:
        allfb = pd.DataFrame(rows).drop_duplicates("id", keep="last")
        for col in ("question", "answer", "kind", "comment", "tester"):
            if col not in allfb:
                allfb[col] = ""
        notes = allfb[allfb["rating"] == "note"]
        fb = allfb[allfb["rating"] != "note"]
        down = fb[fb["rating"] == "down"]
        commented = fb[fb["comment"].fillna("").str.strip() != ""]
        testers = allfb["tester"].replace("", pd.NA).nunique()
        tiles([
            ("Answers rated", f"{len(fb):,}", f"by {testers} tester{'' if testers == 1 else 's'}"),
            ("Needs work", f"{len(down):,}",
             f"{len(down) / len(fb):.0%} of rated" if len(fb) else "", STATUS["degraded"]),
            ("With a comment", f"{len(commented):,}", "the notes worth reading first"),
            ("General notes", f"{len(notes):,}", "from the box on the test page"),
        ])
        st.markdown('<div class="sechead">General notes</div>', unsafe_allow_html=True)
        if notes.empty:
            st.info("No general notes yet.")
        else:
            st.dataframe(notes.sort_values("ts", ascending=False)[["ts", "tester", "comment"]],
                         use_container_width=True, hide_index=True)
        st.markdown('<div class="sechead">Answers the newsroom said need work</div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="note">Newest first. The comment is what the tester says '
                    'Will-O should have done.</div>', unsafe_allow_html=True)
        cols = ["ts", "tester", "question", "comment", "answer", "kind"]
        if down.empty:
            st.info("Nothing rated down yet.")
        else:
            st.dataframe(down.sort_values("ts", ascending=False)[cols],
                         use_container_width=True, hide_index=True)
        st.markdown('<div class="sechead">Everything rated</div>', unsafe_allow_html=True)
        st.dataframe(fb.sort_values("ts", ascending=False)[["ts", "rating"] + cols[1:]],
                     use_container_width=True, hide_index=True)
        st.download_button("Download all feedback (CSV)",
                           allfb.to_csv(index=False).encode("utf-8"),
                           file_name="willo-newsroom-feedback.csv", mime="text/csv")

# ============================== EWENE WATCHER ================================
with tab_ewene:

    @st.fragment(run_every="60s")
    def ewene_status():
        """Re-reads the EWENE watcher's status every minute, from this PC or from the website."""
        e = ewene_panel.read()
        if not e["found"] or e.get("age") is None:
            st.warning(e["headline"])
            if e["detail"]:
                st.caption(e["detail"])
            return
        build, push = e["build"], e["push"]
        fails = int(build.get("fails") or 0)
        if not e["push_configured"]:
            upload, upload_note, upload_state = "Not set up", "wp_config.json has not been filled in", "unknown"
        elif int(push.get("fails") or 0):
            upload, upload_note, upload_state = pill("down"), f"{push['fails']} failed in a row", "down"
        else:
            upload, upload_note, upload_state = pill("up"), "last upload worked", "up"
        tiles([
            ("EWENE dashboard", pill(e["state"]), e["headline"], STATUS.get(e["state"], T3)),
            ("Last good update", ewene_panel.age_words(e["age"]) + " ago",
             f"feed written {e['generated'][:16].replace('T', ' ')}",
             STATUS["up"] if e["age"] < ewene_panel.STALE_WARN else STATUS["down"]),
            ("Failed runs in a row", fails,
             f"since {build.get('since')}" if fails else "alerts at 3", STATUS["down"] if fails else STATUS["up"]),
            ("Website upload", upload, upload_note, STATUS.get(upload_state, T3)),
        ] + ([("Last word from server", ewene_panel.age_words(e["beat_age"]) + " ago", "sent after every run",
               STATUS["up"] if (e["beat_age"] or 0) < ewene_panel.STALE_WARN else STATUS["down"])]
             if e["remote"] and e["beat_age"] is not None else []))
        if e["state"] in ("down", "degraded") and e["detail"]:
            (st.error if e["state"] == "down" else st.warning)(e["detail"])

        st.markdown('<div class="sechead">What the feed holds</div>', unsafe_allow_html=True)
        td, tot = e["today"], e["totals"]
        names = [("maternal", "Maternal deaths"), ("neonatal", "Newborn deaths"), ("perinatal", "Perinatal deaths")]
        tiles([(label, f"{tot.get(k) or 0:,}",
                f"{td.get(k, {}).get('n', 0)} notified on {e['today_date']} · {td.get(k, {}).get('y', 0)} the day before")
               for k, label in names]
              + [("Facilities reporting", e["today_fac"], f"on {e['today_date']}")])

        st.markdown('<div class="sechead">Recent runs</div>', unsafe_allow_html=True)
        if e["remote"]:
            for kind, label in (("build", "Pull and build"), ("push", "Website upload")):
                s = e[kind]
                st.markdown(f"**{label}:** last run {str(s.get('last_run') or 'not reported')[:16].replace('T', ' ')}, "
                            f"last good run {str(s.get('last_ok') or 'not reported')[:16].replace('T', ' ')}"
                            + (f". Last error: {s['why']}" if s.get("why") else ""))
            st.markdown(f'<div class="note">Reads the health address on {e["source"]} every five minutes and changes '
                        f'nothing. The watcher runs on the server and reports there after every run; its full log '
                        f'stays on the server.</div>', unsafe_allow_html=True)
        else:
            if e["log"]:
                st.code("\n".join(reversed(e["log"])), language=None)
            else:
                st.info("watch.log is empty.")
            st.markdown(f'<div class="note">Reads {e["source"]} every minute and changes nothing. The watcher '
                        f'runs hourly from the Windows task "EWENE Dashboard Watcher"; open the dashboard itself at '
                        f'http://localhost:8778 when its preview server is running.</div>', unsafe_allow_html=True)

    ewene_status()

# ============================ LIVE BIRTHS TRACKER ============================
with tab_births:

    @st.fragment(run_every="60s")
    def births_status():
        """Re-reads the births tracker watcher's files every minute."""
        b = births_panel.read()
        if not b["found"] or b.get("age") is None:
            st.warning(b["headline"])
            return
        build, tk = b["build"], b["tk"]
        fails = int(build.get("fails") or 0)
        band_live = b["band_age"] is not None and b["band_age"] < 180
        tiles([
            ("Live births tracker", pill(b["state"]), b["headline"], STATUS.get(b["state"], T3)),
            ("Last good update", ewene_panel.age_words(b["age"]) + " ago",
             f"feed written {str(b['generated'])[:16].replace('T', ' ')}",
             STATUS["up"] if b["age"] < ewene_panel.STALE_WARN else STATUS["down"]),
            ("Failed runs in a row", fails,
             f"since {build.get('since')}" if fails else "alerts at 3", STATUS["down"] if fails else STATUS["up"]),
            ("Red live band", "LIVE" if band_live else ("LATEST" if tk else "Hidden"),
             (f"tracker figures {ewene_panel.age_words(b['band_age'])} old" if tk else "no tracker figures in the feed"),
             STATUS["up"] if band_live else STATUS["down"]),
            (("Website upload", "Not set up", "wp_config.json has not been filled in", T3) if not b["push_configured"]
             else ("Website upload", pill("down"), f"{b['push']['fails']} failed in a row", STATUS["down"])
             if int(b["push"].get("fails") or 0)
             else ("Website upload", pill("up"), "last upload worked", STATUS["up"])),
        ] + ([("Last word from server", ewene_panel.age_words(b["beat_age"]) + " ago", "sent after every run",
               STATUS["up"] if (b["beat_age"] or 0) < ewene_panel.STALE_WARN else STATUS["down"])]
             if b["remote"] and b["beat_age"] is not None else []))
        if b["state"] in ("down", "degraded") and b["detail"]:
            (st.error if b["state"] == "down" else st.warning)(b["detail"])

        st.markdown('<div class="sechead">What the feed holds</div>', unsafe_allow_html=True)
        tiles([
            ("Births today", f"{tk.get('today') or 0:,}", f"EWENE tracker, {tk.get('date', 'n/a')}"),
            ("This week", f"{tk.get('week') or 0:,}", f"{tk.get('lastweek') or 0:,} last week"),
            ("This month", f"{tk.get('month') or 0:,}", f"tracker covers about {tk.get('cover', 'n/a')}% of facility births"),
            ("Latest complete month", f"{b['latest_births'] or 0:,}", f"live births, MOH 711, {b['latest']}"),
            ("Months held", b["months"], f"{b['first']} to {b['latest']} · collecting {b['collecting']}"),
        ])

        st.markdown('<div class="sechead">Recent runs</div>', unsafe_allow_html=True)
        if b["remote"]:
            for kind, label in (("build", "Pull and build"), ("push", "Website upload")):
                s = b[kind]
                st.markdown(f"**{label}:** last run {str(s.get('last_run') or 'not reported')[:16].replace('T', ' ')}, "
                            f"last good run {str(s.get('last_ok') or 'not reported')[:16].replace('T', ' ')}"
                            + (f". Last error: {s['why']}" if s.get("why") else ""))
            st.markdown(f'<div class="note">Reads the health address on {b["source"]} every five minutes and changes '
                        f'nothing. The watcher runs on the server and reports there after every run; its full log '
                        f'stays on the server.</div>', unsafe_allow_html=True)
        else:
            if b["log"]:
                st.code("\n".join(reversed(b["log"])), language=None)
            else:
                st.info("watch.log is empty.")
            st.markdown(f'<div class="note">Reads {b["source"]} every minute and changes nothing. The watcher runs '
                        f'hourly, at half past, from the scheduled task "Births Tracker Watcher".</div>',
                        unsafe_allow_html=True)

    births_status()

st.markdown(f'<div class="note" style="margin-top:2rem;border-top:1px solid rgba(6,173,208,.15);'
            f'padding-top:.6rem">Will-O operations · reads logs/ in {ROOT.name} · '
            f'© 2026 Willow Health Media. All rights reserved.</div>', unsafe_allow_html=True)
