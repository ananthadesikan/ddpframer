
import io, math, re, json
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    from duckduckgo_search import DDGS
    HAS_DDG = True
except Exception:
    HAS_DDG = False

st.set_page_config(page_title="DDP Framing Statement Generator", layout="wide")

# ------------------------ helpers ------------------------

def fmt_money(x: Optional[float]) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "—"
    try:
        if abs(x) >= 1e9:
            return f"${{x/1e9:.2f}}B"
        if abs(x) >= 1e6:
            return f"${{x/1e6:.2f}}M"
        if abs(x) >= 1e3:
            return f"${{x/1e3:.1f}}k"
        return f"${{x:,.0f}}"
    except Exception:
        return str(x)

def parse_dollars(s: str) -> Optional[float]:
    if not s:
        return None
    s = s.replace(",", "").strip().lower()
    mult = 1.0
    if s.endswith("b"):
        mult = 1e9; s = s[:-1]
    elif s.endswith("m"):
        mult = 1e6; s = s[:-1]
    elif s.endswith("k"):
        mult = 1e3; s = s[:-1]
    s = s.replace("$","").strip()
    try:
        return float(s) * mult
    except Exception:
        return None

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def safe_float(x, default=None):
    try:
        return float(x)
    except Exception:
        return default

def reverse_income_statement(tam_usd: float, share_pct: float, asp: float):
    # Compute revenue target and units required.
    share = clamp01(share_pct / 100.0)
    revenue = (tam_usd or 0.0) * share if tam_usd is not None else None
    units = (revenue / asp) if (revenue is not None and asp and asp > 0) else None
    per_day = (units / 365.0) if units is not None else None
    return dict(revenue=revenue, units=units, units_per_day=per_day, share=share)

def quick_market_scan(topic: str, max_results: int = 5):
    if not HAS_DDG:
        return []
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(topic, max_results=max_results, safesearch="moderate"))
        cleaned = [{{"title": r.get("title"), "href": r.get("href"), "snippet": r.get("body")}} for r in results]
        return cleaned
    except Exception as e:
        return []

def gen_checkpoints(high_impact_low_certainty: List[str]) -> List[str]:
    cps = []
    for a in high_impact_low_certainty:
        low = a.lower()
        if any(k in low for k in ["price","asp","arpu"]):
            cps.append("Run a price-elasticity A/B test with 2–3 price points over 2–4 weeks to estimate demand curve.")
        elif any(k in low for k in ["cac","acquisition","marketing"]):
            cps.append("Spend a fixed test budget on paid channels to validate CAC and conversion funnel benchmarks.")
        elif any(k in low for k in ["retention","churn","engagement"]):
            cps.append("Cohort test: measure 30/60/90-day retention on MVP users; target benchmark vs. comps.")
        elif any(k in low for k in ["units","demand","adoption","usage","rides","orders","installs"]):
            cps.append("Geofenced MVP pilot to validate daily usage/throughput and operational bottlenecks.")
        elif any(k in low for k in ["cogs","cost","margin","gm"]):
            cps.append("Supplier quotes + small-batch production run to validate COGS and gross margin at pilot scale.")
        else:
            cps.append("Design a lean experiment to validate this assumption with minimal time and spend.")
    return cps

def make_framing_statement(idea, ris, key_assumptions, tam_usd, share_pct, asp, cogs=None, cac=None, growth=None):
    lines = []
    if tam_usd:
        lines.append(f"If we capture {share_pct:.2f}% of an estimated TAM of {fmt_money(tam_usd)},")
    else:
        lines.append(f"Based on the target share {share_pct:.2f}%,")
    if ris.get("revenue") is not None:
        lines.append(f"we target ~{fmt_money(ris['revenue'])} annual revenue,")
    if asp:
        if ris.get("units"):
            lines.append(f"requiring about {int(ris['units']):,} units/year at ~{fmt_money(asp)} average price")
        else:
            lines.append(f"at an average price of {fmt_money(asp)}.")
    if ris.get("units_per_day") is not None:
        lines.append(f"(~{int(ris['units_per_day']):,} per day).")
    if growth:
        lines.append(f"The market is assumed to grow around {growth}% CAGR.")
    if cogs and asp:
        gm = max(0.0, (1 - cogs/asp)*100)
        lines.append(f"At an estimated COGS of {fmt_money(cogs)} per unit, implied gross margin is ~{int(gm)}%.")
    if cac:
        lines.append(f"Acquisition model assumes CAC ≈ {fmt_money(cac)}; payback depends on retention and ARPU.")
    if key_assumptions:
        lines.append("Critical uncertainties: " + "; ".join(key_assumptions) + ".")
    return " ".join([s for s in lines if s])

# ------------------------ UI ------------------------

st.title("🧭 DDP Framing Statement Generator")
st.caption("Turn an idea + assumptions into a Discovery‑Driven Planning snapshot.")

with st.form("inputs"):
    idea = st.text_area("Idea Description", placeholder="Describe the product/service and target user briefly...", height=120)
    colA, colB, colC = st.columns(3)
    with colA:
        tam_input = st.text_input("Estimated TAM (e.g., 500M, 2.5B, or leave blank)", value="")
    with colB:
        share_pct = st.number_input("Target Market Share (%)", min_value=0.0, max_value=100.0, value=2.0, step=0.1)
    with colC:
        asp_input = st.text_input("Avg Selling Price / ARPU (e.g., 30, 199, 1.5k)", value="30")
    row2 = st.columns(3)
    with row2[0]:
        cogs_input = st.text_input("COGS per unit (optional)", value="")
    with row2[1]:
        cac_input = st.text_input("CAC per customer (optional)", value="")
    with row2[2]:
        growth_input = st.text_input("Market growth (CAGR %, optional)", value="")
    do_scan = st.checkbox("Run Quick Market Scan (DuckDuckGo)", value=False, help="No API key needed; returns short snippets.")
    scan_topic = st.text_input("Scan Topic (e.g., 'global [your market] market size 2025 CAGR')", value="")
    submitted = st.form_submit_button("Generate")
    
if not submitted:
    st.stop()

def _parse(x):
    if not x: return None
    return parse_dollars(x)

tam = _parse(tam_input) if tam_input else None
asp = _parse(asp_input) if asp_input else None
cogs = _parse(cogs_input) if cogs_input else None
cac = _parse(cac_input) if cac_input else None

growth = None
if growth_input.strip():
    try:
        growth = float(growth_input.strip().replace('%',''))
    except Exception:
        growth = None

# Reverse Income Statement
ris = reverse_income_statement(tam_usd=tam, share_pct=share_pct, asp=asp if asp else None)

left, right = st.columns([2,1])
with left:
    st.subheader("Reverse Income Statement")
    df = pd.DataFrame({
        "Metric": ["TAM", "Target Share", "Revenue Target", "Units/Year", "Units/Day", "ASP/ARPU", "COGS (opt)"],
        "Value": [fmt_money(tam) if tam else "—",
                  f"{share_pct:.2f}%",
                  fmt_money(ris["revenue"]) if ris.get("revenue") is not None else "—",
                  f"{int(ris['units']):,}" if ris.get("units") is not None else "—",
                  f"{int(ris['units_per_day']):,}" if ris.get("units_per_day") is not None else "—",
                  fmt_money(asp) if asp else "—",
                  fmt_money(cogs) if cogs else "—"]
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

with right:
    st.subheader("Quick Market Scan")
    if do_scan and scan_topic:
        if HAS_DDG:
            results = quick_market_scan(scan_topic, max_results=6)
            if results:
                for r in results:
                    title = r.get("title","(no title)")
                    snippet = r.get("snippet","")
                    href = r.get("href","#")
                    st.markdown(f"**{title}**  \n{snippet}  \n[Open]({href})")
            else:
                st.info("No results or search blocked. Try a different query or disable scan.")
        else:
            st.warning("duckduckgo-search not available on this host. Disable scan or run locally.")
    else:
        st.caption("Enable scan to fetch directional snippets for market size and competitors.")

st.subheader("Assumptions")
default_assumptions = [
    "TAM estimate is accurate within ±25%",
    "Can achieve target share within 24 months",
    "ASP/ARPU sustained at entered value",
    "COGS at small-scale matches estimate",
    "CAC stays within budgeted range",
    "Retention / repeat usage at industry benchmark"
]
user_assumptions = st.text_area("List assumptions (one per line). Edit as needed:", value="\n".join(default_assumptions), height=150)
assumptions_list = [a.strip() for a in user_assumptions.splitlines() if a.strip()]

st.markdown("**Prioritize assumptions by Uncertainty and Impact**")
rows = []
for a in assumptions_list:
    c1, c2, c3 = st.columns([6,2,2])
    with c1:
        st.write(a)
    with c2:
        cert = st.select_slider(f"Certainty: {a}", options=["Low","Medium","High"], value="Medium", key=f"cert_{a}")
    with c3:
        imp = st.select_slider(f"Impact: {a}", options=["Low","Medium","High"], value="High", key=f"imp_{a}")
    rows.append({"Assumption": a, "Certainty": cert, "Impact": imp})

assump_df = pd.DataFrame(rows)
st.dataframe(assump_df, use_container_width=True, hide_index=True)

hilc = [r["Assumption"] for r in rows if r["Impact"]=="High" and r["Certainty"]=="Low"]
def gen_checkpoints_for_list(lst):
    return gen_checkpoints(lst)

cps = gen_checkpoints_for_list(hilc)

st.subheader("Validation Checkpoints")
if cps:
    for i, c in enumerate(cps, start=1):
        st.markdown(f"**{i}.** {c}")
else:
    st.caption("Mark at least one assumption as High impact & Low certainty to get suggested checkpoints.")

st.subheader("Framing Statement")
key_assumptions_short = [f"{r['Assumption']} ({r['Certainty']}/{r['Impact']})" for r in rows if r["Impact"]=="High"]
framing = make_framing_statement(
    idea=idea, ris=ris, key_assumptions=key_assumptions_short,
    tam_usd=tam, share_pct=share_pct, asp=asp, cogs=cogs, cac=cac, growth=growth
)

framing_block = (
    (idea.strip() + "\n\n") if idea.strip() else ""
    + "**Opportunity Snapshot**  \n"
    + framing + "\n\n"
    + "**Top Assumptions (prioritized):**  \n- "
    + "\n- ".join([f"{r['Assumption']} — {r['Certainty']}/{r['Impact']}" for r in rows]) + "\n\n"
    + "**Validation Checkpoints:**  \n"
    + "\n".join([f"- {c}" for c in cps]) + "\n"
)

st.markdown(framing_block)

buf = io.StringIO()
buf.write("# DDP Framing Statement\n\n")
buf.write(framing_block)
st.download_button("Download as Markdown", data=buf.getvalue(), file_name="ddp_framing_statement.md", mime="text/markdown")
