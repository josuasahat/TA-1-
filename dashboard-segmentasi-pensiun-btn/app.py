"""Dashboard analitis: Analisis Segmentasi dan Klasifikasi Profil Nasabah Pensiun
Bank BTN KC Pematang Siantar (K-Means, Random Forest, SAW).

Konsep visual: "buku tabungan pensiun". Kotak bulanan, garis buku, dan cap prioritas
dipakai sebagai bahasa visual yang sama di semua halaman."""
import os, json, html
import numpy as np, pandas as pd, joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

st.set_page_config(page_title="Analisis Profil Nasabah Pensiun", page_icon=":material/savings:", layout="wide")
A = os.environ.get("FOLDER_ARTEFAK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artefak"))

# Nama segmen yang ditampilkan (ditetapkan peneliti setelah profiling). Kosongkan {} untuk memakai nama dari train.py.
# Nomor segmen mengikuti urutan ukuran (Segmen 1 = terbesar). Jika model dilatih ulang dengan data lain, periksa lagi kecocokannya.
NAMA_SEGMEN = {1: "Lansia setia", 2: "Pensiunan muda", 3: "Saldo besar", 4: "Dana masuk besar"}
BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember"]
WAJIB = ["data_segmen.csv", "k_eval.csv", "ari.csv", "profil.csv", "centroid.csv", "kriteria_saw.csv", "mdi.csv",
         "permutation.csv", "confusion.csv", "class_report.csv", "model_rf.joblib", "meta.json"]
_hilang = [f for f in WAJIB if not os.path.exists(os.path.join(A, f))]
if _hilang:
    st.error("Artefak model belum tersedia, sehingga dashboard belum bisa ditampilkan.", icon=":material/error:")
    st.markdown("File yang belum ada di folder `artefak/`: " + ", ".join(f"`{f}`" for f in _hilang) +
                "\n\nJalankan `python train.py DATASET_RAW_CORE_BANKING.xlsx` (atau notebook `notebooks/latih_model_colab.ipynb`), "
                "lalu *commit* dan *push* isi folder `artefak/` ke GitHub. Lihat README untuk langkah lengkapnya.")
    st.stop()

# ======================================================================
# Token desain
# ======================================================================
INK, BLUE, SKY, PAPER, LINE, GOLD, MUTED = "#0F2744", "#1452CC", "#E7EEFA", "#F2F5F9", "#D8E0EA", "#F5A524", "#5B6B80"
WARNA_PRI = {"Prioritas 1": "#E0483E", "Prioritas 2": "#F5A524", "Prioritas 3": "#1452CC", "Prioritas 4": "#94A3B8"}
TEKS_PRI = {"Prioritas 1": "#fff", "Prioritas 2": INK, "Prioritas 3": "#fff", "Prioritas 4": INK}
PAL_SEG = ["#0F9D8A", "#6457D9", "#C2417A", "#2E86DE", "#8A6D1E", "#3F4C63", "#D9682B", "#4C9A2A", "#9B4DCA", "#1F6F8B"]
FONT = "'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', sans-serif"
DISPLAY = "'Bricolage Grotesque', 'Plus Jakarta Sans', system-ui, sans-serif"

pio.templates["btn"] = go.layout.Template(layout=dict(
    font=dict(family=FONT, color=INK, size=13), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    title=dict(font=dict(family=DISPLAY, size=17, color=INK, weight=600), x=0.0, xanchor="left", y=0.97, yanchor="top"),
    colorway=PAL_SEG,
    xaxis=dict(gridcolor="#E9EEF5", linecolor=LINE, zerolinecolor=LINE, automargin=True, tickfont=dict(color=MUTED)),
    yaxis=dict(gridcolor="#E9EEF5", linecolor=LINE, zerolinecolor=LINE, automargin=True, tickfont=dict(color=MUTED)),
    legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", yanchor="bottom", y=1.0, x=0, title_text="", font=dict(size=12)),
    margin=dict(l=6, r=6, t=64, b=6), hoverlabel=dict(font_family=FONT, bgcolor=INK, bordercolor=INK, font_color="#fff"),
    hovermode="closest"))
pio.templates.default = "btn"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,600;12..96,700;12..96,800&family=Plus+Jakarta+Sans:ital,wght@0,400;0,500;0,600;0,700;1,500&display=swap');
:root {{ --ink:{INK}; --blue:{BLUE}; --sky:{SKY}; --paper:{PAPER}; --line:{LINE}; --gold:{GOLD}; --muted:{MUTED}; }}
html, body, .stApp, .stMarkdown, button, input, textarea, select, [data-testid="stWidgetLabel"] {{ font-family: {FONT}; }}
.stApp {{ background: var(--paper); color: var(--ink); }}
.block-container {{ padding-top: 4.6rem; padding-bottom: 4rem; max-width: 1320px; }}
h1, h2, h3, h4 {{ font-family: {DISPLAY}; color: var(--ink); letter-spacing: -0.025em; }}
.num, b, .big {{ font-variant-numeric: tabular-nums; }}
:focus-visible {{ outline: 3px solid var(--gold) !important; outline-offset: 2px; }}

/* ---------- navigasi atas ---------- */
header[data-testid="stHeader"] {{ background: rgba(242,245,249,.86); backdrop-filter: blur(10px); border-bottom: 1px solid var(--line); }}
header[data-testid="stHeader"] a {{ border-radius: 999px !important; }}

/* ---------- kepala halaman ---------- */
.ph {{ margin: .2rem 0 1.5rem; padding-left: 1rem; border-left: 6px solid var(--gold); }}
.ph h1 {{ font-size: clamp(1.8rem, 3.2vw, 2.6rem); font-weight: 750; margin: 0 0 .35rem; padding: 0; line-height: 1.05; }}
.ph p {{ color: var(--muted); margin: 0; max-width: 70ch; line-height: 1.5; }}

/* ---------- hero ---------- */
.hero {{ position: relative; display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.02fr); gap: 2.2rem; background: var(--ink);
         border-radius: 30px; padding: 2.4rem; margin: .1rem 0 2rem; overflow: hidden; color: #fff;
         box-shadow: 0 30px 60px -30px rgba(15,39,68,.55); }}
.hero::before {{ content: ""; position: absolute; inset: auto -8rem -12rem auto; width: 30rem; height: 30rem; border-radius: 50%;
                 border: 70px solid rgba(245,165,36,.09); pointer-events: none; }}
.hero-copy {{ position: relative; display: flex; flex-direction: column; }}
.hero .org {{ display: inline-flex; gap: .55rem; align-items: center; color: #A9BDD9; font-weight: 600; font-size: .86rem; }}
.hero .org i {{ width: .7rem; height: .7rem; border-radius: 3px; background: var(--gold); display: inline-block; }}
.hero h1 {{ color: #fff; font-size: clamp(1.9rem, 3.4vw, 3.05rem); font-weight: 750; line-height: 1.02; letter-spacing: -0.035em;
            margin: 1.1rem 0 1rem; padding: 0; max-width: 17ch; font-variation-settings: "opsz" 96; }}
.hero p.lead {{ color: #C8D6EA; line-height: 1.6; max-width: 50ch; margin: 0; font-size: 1.02rem; }}
.hero p.lead b {{ color: #fff; }}
.stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-top: auto; padding-top: 2rem; }}
.stats div {{ color: #A9BDD9; font-size: .8rem; line-height: 1.3; padding: .2rem .9rem 0; border-left: 1px solid rgba(255,255,255,.14); }}
.stats div:first-child {{ border-left: 0; padding-left: 0; }}
.stats b {{ display: block; color: #fff; font-family: {DISPLAY}; font-size: clamp(1.5rem, 2.4vw, 2.1rem); font-weight: 700; letter-spacing: -0.03em; margin-bottom: .15rem; }}

/* ---------- buku saldo (elemen khas) ---------- */
.ledger {{ position: relative; background: #FBFCFE; color: var(--ink); border-radius: 18px; padding: 1.5rem 1.5rem 1.2rem 2.2rem;
           display: flex; flex-direction: column; }}
.lrows {{ flex: 1; display: flex; flex-direction: column; justify-content: center; }}
.ledger::before {{ content: ""; position: absolute; left: .75rem; top: 1rem; bottom: 1rem; width: 8px;
                   background: radial-gradient(circle, var(--ink) 3px, transparent 3.5px) 0 0 / 8px 16px repeat-y; opacity: .9; }}
.ledger h3 {{ font-size: 1.22rem; font-weight: 700; margin: 0; padding: 0; line-height: 1.2; }}
.ledger .sub {{ color: var(--muted); font-size: .84rem; margin: .35rem 0 1rem; max-width: 54ch; line-height: 1.45; }}
.lrow {{ display: grid; grid-template-columns: 7.2rem 1fr 4.4rem; align-items: center; gap: .9rem; padding: .62rem 0; border-top: 1px dashed var(--line); }}
.lrow:first-of-type {{ border-top: 0; }}
.lrow:hover .months .m {{ transform: translateY(-1px); }}
.lname {{ font-weight: 700; font-size: .92rem; line-height: 1.2; display: flex; gap: .5rem; align-items: flex-start; }}
.lname .sw {{ flex: none; width: .7rem; height: .7rem; border-radius: 3px; background: var(--c); margin-top: .25rem; }}
.lname small {{ display: block; color: var(--muted); font-weight: 500; font-size: .74rem; margin-top: .1rem; }}
.months {{ display: grid; grid-template-columns: repeat(12, 1fr); gap: 4px; }}
.m {{ height: 24px; border-radius: 5px; background: #E9EEF5; position: relative; overflow: hidden; transition: transform .2s; }}
.m i {{ position: absolute; inset: 0 auto 0 0; width: 0; background: var(--c); animation: fill .5s cubic-bezier(.3,.7,.3,1) forwards;
        animation-delay: calc(var(--r) * 140ms + var(--k) * 45ms); }}
@keyframes fill {{ to {{ width: var(--w); }} }}
.lval {{ text-align: right; font-family: {DISPLAY}; font-weight: 700; font-size: 1.3rem; letter-spacing: -0.02em; line-height: 1; }}
.lval small {{ display: block; font-family: {FONT}; font-weight: 500; color: var(--muted); font-size: .7rem; letter-spacing: 0; margin-top: .2rem; }}
.lval .more {{ color: var(--c); font-size: .72rem; font-family: {FONT}; font-weight: 700; display: block; }}
.lscale {{ display: grid; grid-template-columns: 7.2rem 1fr 4.4rem; gap: .9rem; margin-top: .25rem; font-size: .7rem; color: var(--muted); }}
.lscale span {{ display: flex; justify-content: space-between; }}

/* ---------- kepala bagian ---------- */
.sec {{ display: flex; flex-direction: column; gap: .3rem; margin: 2.4rem 0 1rem; }}
.sec h2 {{ font-size: clamp(1.3rem, 2vw, 1.6rem); font-weight: 700; margin: 0; padding: 0; }}
.sec p {{ color: var(--muted); margin: 0; font-size: .9rem; max-width: 60ch; }}

/* ---------- kartu segmen ---------- */
.seg {{ position: relative; background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 1.15rem 1.2rem 1rem; overflow: hidden; }}
.seg::before {{ content: ""; position: absolute; inset: 0 0 auto 0; height: 5px; background: var(--c); }}
.seg .top {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem; }}
.seg .nm {{ font-family: {DISPLAY}; font-weight: 700; font-size: 1.18rem; letter-spacing: -0.02em; line-height: 1.15; }}
.seg .size {{ display: flex; align-items: baseline; gap: .4rem; margin: .7rem 0 .45rem; color: var(--muted); font-size: .82rem; }}
.seg .size b {{ font-family: {DISPLAY}; color: var(--ink); font-size: 1.9rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1; }}
.seg .bar {{ height: 6px; border-radius: 99px; background: #EDF1F7; overflow: hidden; }}
.seg .bar i {{ display: block; height: 100%; background: var(--c); border-radius: 99px; }}
.seg .traits {{ display: flex; flex-wrap: wrap; gap: .3rem; margin-top: .8rem; min-height: 5.6rem; align-content: flex-start; }}
.seg .traits span {{ font-size: .74rem; background: color-mix(in srgb, var(--c) 10%, #fff); color: var(--ink); border-radius: 8px; padding: .2rem .5rem; }}
.stamp {{ flex: none; display: inline-flex; align-items: center; gap: .3rem; font-size: .72rem; font-weight: 700; border-radius: 999px;
          padding: .2rem .6rem; background: var(--p); color: var(--pt, #fff); white-space: nowrap; }}

/* ---------- temuan ---------- */
.finds {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0; background: #fff; border: 1px solid var(--line); border-radius: 22px; overflow: hidden; }}
.fd {{ display: grid; grid-template-columns: minmax(6.5rem, auto) 1fr; gap: 1.1rem; align-items: center; padding: 1.2rem 1.4rem; border-top: 1px solid var(--line); }}
.fd:nth-child(-n+2) {{ border-top: 0; }}
.fd:nth-child(even) {{ border-left: 1px solid var(--line); }}
.fd .k {{ font-family: {DISPLAY}; font-size: 2rem; font-weight: 750; color: var(--c); letter-spacing: -0.035em; line-height: 1; }}
.fd .k.word {{ font-size: 1.2rem; line-height: 1.15; letter-spacing: -0.02em; }}
.fd p {{ margin: 0; font-size: .9rem; line-height: 1.5; color: var(--ink); }}

/* ---------- matriks prioritas ---------- */
.matrix {{ display: grid; grid-template-columns: 1.4rem 1fr 1fr; grid-template-rows: auto auto 1.5rem; gap: .6rem; }}
.axis-y {{ grid-row: 1 / 3; writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; font-size: .76rem; color: var(--muted); font-weight: 600; }}
.axis-x {{ grid-column: 2 / 4; text-align: center; font-size: .76rem; color: var(--muted); font-weight: 600; }}
.tile {{ border-radius: 18px; padding: 1rem 1.05rem; background: #fff; border: 1px dashed var(--line); min-height: 9.5rem; display: flex; flex-direction: column; }}
.tile.on {{ background: color-mix(in srgb, var(--c) 9%, #fff); border: 1px solid color-mix(in srgb, var(--c) 45%, #fff); }}
.tile .hd {{ display: flex; justify-content: space-between; align-items: center; gap: .4rem; }}
.tile .pr {{ font-family: {DISPLAY}; font-weight: 700; font-size: 1.05rem; }}
.tile .q {{ font-size: .72rem; color: var(--muted); }}
.tile .chips {{ margin: .7rem 0 .5rem; display: flex; flex-wrap: wrap; gap: .3rem; }}
.chip {{ display: inline-flex; align-items: center; gap: .35rem; background: #fff; color: var(--ink); border: 1px solid var(--line); border-radius: 999px;
         padding: .18rem .6rem .18rem .4rem; font-size: .8rem; font-weight: 700; }}
.chip::before {{ content: ""; width: .6rem; height: .6rem; border-radius: 3px; background: var(--s); }}
.chip.sel {{ border-color: var(--ink); box-shadow: 0 0 0 2px var(--ink) inset; }}
.chip span {{ color: var(--muted); font-weight: 500; }}
.tile .act {{ font-size: .8rem; line-height: 1.4; margin-top: auto; color: var(--ink); }}
.tile .empty {{ font-size: .8rem; color: #9AA7B8; margin: .7rem 0; }}

/* ---------- wafel 100 kotak ---------- */
.waffle-card {{ background: #fff; border: 1px solid var(--line); border-radius: 22px; padding: 1.2rem 1.3rem; height: 100%; }}
.waffle-card h3 {{ font-size: 1.1rem; margin: 0 0 .2rem; padding: 0; font-weight: 700; }}
.waffle-card .sub {{ color: var(--muted); font-size: .82rem; margin-bottom: 1rem; }}
.waffle {{ display: grid; grid-template-columns: repeat(10, 1fr); gap: 4px; max-width: 330px; }}
.waffle i {{ aspect-ratio: 1; border-radius: 4px; background: var(--c); }}
.waffle i.alt {{ background: repeating-linear-gradient(135deg, var(--c) 0 3px, color-mix(in srgb, var(--c) 55%, #fff) 3px 6px); }}
.wlegend {{ display: grid; gap: .55rem; font-size: .82rem; }}
.wlegend > div {{ display: grid; grid-template-columns: .8rem 1fr; gap: .1rem .55rem; align-items: center; padding-bottom: .5rem; border-bottom: 1px dashed var(--line); }}
.wlegend > div > div:last-child {{ grid-column: 2; }}
.wlegend > div > i {{ width: .8rem; height: .8rem; border-radius: 3px; background: var(--c); }}
.wlegend span {{ color: var(--muted); font-size: .76rem; }}
.wlegend b {{ font-weight: 700; }}
.wrap-waffle {{ display: grid; grid-template-columns: minmax(0, 250px) minmax(11rem, 1fr); gap: 1.4rem; align-items: start; }}

/* ---------- persona ---------- */
.persona {{ position: relative; border-radius: 24px; background: #fff; border: 1px solid var(--line); overflow: hidden; height: 100%;
            animation: swap .35s ease-out; }}
@keyframes swap {{ from {{ opacity: .3; transform: translateY(6px); }} to {{ opacity: 1; transform: none; }} }}
.persona .band {{ background: var(--c); color: #fff; padding: 1.2rem 1.4rem 1.1rem; position: relative; }}
.persona .band::after {{ content: ""; position: absolute; right: 1.2rem; top: 1rem; width: 4.5rem; height: 4.5rem; border-radius: 50%;
                         border: 2px dashed rgba(255,255,255,.45); }}
.persona h2 {{ color: #fff; font-size: clamp(1.7rem, 2.8vw, 2.3rem); font-weight: 750; margin: .55rem 0 .15rem; padding: 0; line-height: 1.05; }}
.persona .size {{ color: rgba(255,255,255,.85); font-size: .9rem; }}
.persona .body {{ padding: 1.1rem 1.4rem 1.3rem; }}
.persona .lbl {{ font-weight: 700; font-size: .86rem; margin-bottom: .45rem; }}
.persona .tags {{ display: flex; flex-wrap: wrap; gap: .35rem; }}
.persona .tags span {{ background: color-mix(in srgb, var(--c) 11%, #fff); border-radius: 8px; padding: .25rem .6rem; font-size: .82rem; }}
.persona .act {{ margin-top: 1rem; padding: .85rem 1rem; border-radius: 14px; background: var(--paper); font-size: .9rem; line-height: 1.55; border-left: 4px solid var(--p); }}
.facts {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .55rem; margin-top: 1rem; }}
.facts div {{ border: 1px solid var(--line); border-radius: 14px; padding: .6rem .75rem; font-size: .76rem; color: var(--muted); line-height: 1.3; }}
.facts b {{ display: block; color: var(--ink); font-family: {DISPLAY}; font-size: 1.15rem; font-weight: 700; letter-spacing: -0.02em; margin: .1rem 0; }}
.facts em {{ font-style: normal; font-weight: 700; font-size: .72rem; }}
.up, .down {{ color: var(--ink); }} .flat {{ color: var(--muted); }}

/* ---------- rapor model (cincin) ---------- */
.rings {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .8rem; margin: .2rem 0 1.6rem; }}
.rings.dua {{ grid-template-columns: repeat(2, minmax(0, 1fr)); max-width: 760px; }}
.rings.tiga {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
.ring {{ background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 1rem; display: grid; grid-template-columns: 4.4rem 1fr; gap: .85rem; align-items: center; }}
.ring .dial {{ width: 4.4rem; height: 4.4rem; border-radius: 50%; display: grid; place-items: center;
               background: conic-gradient(var(--c) calc(var(--v) * 1%), #E9EEF5 0); position: relative; }}
.ring .dial::before {{ content: ""; position: absolute; inset: 7px; border-radius: 50%; background: #fff; }}
.ring .dial b {{ position: relative; font-family: {DISPLAY}; font-size: .95rem; font-weight: 700; }}
.ring .t {{ font-size: .82rem; color: var(--muted); line-height: 1.35; }}
.ring .t strong {{ display: block; color: var(--ink); font-size: .92rem; }}

/* ---------- hasil simulasi ---------- */
.result {{ border-radius: 24px; padding: 1.4rem 1.5rem; background: var(--c); color: var(--t); position: relative; overflow: hidden; animation: swap .35s ease-out; }}
.result .top {{ display: flex; justify-content: space-between; gap: 1rem; align-items: flex-start; }}
.result .lb {{ font-size: .84rem; opacity: .85; }}
.result .big {{ font-family: {DISPLAY}; font-size: clamp(1.9rem, 3vw, 2.6rem); font-weight: 750; line-height: 1.02; letter-spacing: -0.03em; margin: .25rem 0 .3rem; }}
.result .pr {{ font-weight: 700; }}
.result p {{ margin: .9rem 0 0; line-height: 1.55; color: inherit; max-width: 60ch; }}
.result .conf {{ flex: none; width: 5.2rem; height: 5.2rem; border-radius: 50%; display: grid; place-items: center; text-align: center;
                 background: conic-gradient(currentColor calc(var(--v) * 1%), rgba(255,255,255,.25) 0); position: relative; }}
.result .conf::before {{ content: ""; position: absolute; inset: 7px; border-radius: 50%; background: var(--c); }}
.result .conf b {{ position: relative; font-family: {DISPLAY}; font-size: 1.2rem; line-height: 1; }}
.result .conf small {{ display: block; font-size: .62rem; font-weight: 600; opacity: .85; }}

.badge {{ display: inline-flex; align-items: center; gap: .4rem; border-radius: 999px; padding: .3rem .8rem; font-size: .8rem; font-weight: 700;
          background: #FFF1D6; color: #7A4B00; border: 1px solid #F6D48D; }}
.note {{ color: var(--muted); font-size: .8rem; margin-top: .6rem; }}
.cara {{ color: #3D4E66; font-size: .86rem; line-height: 1.5; margin: -.2rem 0 1.1rem; padding: .55rem .8rem; background: #fff;
         border: 1px dashed var(--line); border-radius: 12px; max-width: 100%; }}
.cara b {{ color: var(--ink); }}
.simwarn {{ display: flex; align-items: center; gap: .6rem; background: #FFF1D6; color: #7A4B00; border: 1px solid #F6D48D;
            border-radius: 14px; padding: .65rem .9rem; font-weight: 600; font-size: .9rem; margin: 0 0 .4rem; }}
.istilah dt {{ font-weight: 700; color: var(--ink); margin-top: .55rem; }}
.istilah dd {{ margin: .1rem 0 0; color: #3D4E66; line-height: 1.5; }}
.foot {{ margin-top: 3rem; padding-top: 1.2rem; border-top: 1px solid var(--line); color: var(--muted); font-size: .8rem; display: flex;
         justify-content: space-between; gap: 1rem; flex-wrap: wrap; }}

/* ---------- komponen Streamlit ---------- */
[class*="st-key-card_"] {{ background: #fff; border: 1px solid var(--line) !important; border-radius: 22px !important; padding: .6rem .8rem .4rem; }}
[class*="st-key-segbox_"] button {{ border-radius: 12px; font-weight: 600; }}
[data-testid="stTabs"] button[role="tab"] p {{ font-weight: 600; }}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background: var(--gold); height: 3px; }}
[data-testid="stExpander"] details {{ border-radius: 18px; background: #fff; border-color: var(--line); }}
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
div[data-testid="stSegmentedControl"] button[aria-checked="true"], div[data-testid="stButtonGroup"] button[aria-checked="true"] {{ font-weight: 700; }}

@media (max-width: 1100px) {{
  .hero {{ grid-template-columns: 1fr; padding: 2rem; }}
  .rings {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
}}
@media (max-width: 760px) {{
  .block-container {{ padding-left: 1rem; padding-right: 1rem; }}
  .hero {{ padding: 1.5rem 1.2rem; border-radius: 24px; gap: 1.6rem; }}
  .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); row-gap: 1.1rem; }}
  .stats div:nth-child(3) {{ border-left: 0; padding-left: 0; }}
  .ledger {{ padding: 1.2rem 1rem 1rem 1.8rem; }}
  .lrow, .lscale {{ grid-template-columns: 5.2rem 1fr 3.4rem; gap: .55rem; }}
  .months {{ gap: 2px; }} .m {{ height: 20px; border-radius: 4px; }}
  .lval {{ font-size: 1.05rem; }}
  .finds {{ grid-template-columns: 1fr; }}
  .rings.dua, .rings.tiga {{ grid-template-columns: 1fr; }}
  .fd {{ border-left: 0 !important; border-top: 1px solid var(--line) !important; }}
  .fd:first-child {{ border-top: 0 !important; }}
  .facts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .rings {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .wrap-waffle {{ grid-template-columns: 1fr; }}
  .matrix {{ grid-template-columns: 1.2rem 1fr 1fr; gap: .4rem; }}
  .tile {{ padding: .8rem; min-height: 8rem; }} .tile .act, .tile .stamp {{ display: none; }}
  .fd {{ grid-template-columns: 1fr; gap: .4rem; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .m i {{ animation: none; width: var(--w); }}
  .persona, .result {{ animation: none; }}
}}
</style>""", unsafe_allow_html=True)

# ======================================================================
# Data
# ======================================================================
@st.cache_data
def muat():
    r = lambda f, **k: pd.read_csv(f"{A}/{f}", **k)
    return dict(df=r("data_segmen.csv"), k_eval=r("k_eval.csv"), ari=r("ari.csv"), profil=r("profil.csv", index_col=0),
                cent=r("centroid.csv", index_col=0), krit=r("kriteria_saw.csv", index_col=0), mdi=r("mdi.csv", index_col=0)["MDI"],
                perm=r("permutation.csv", index_col=0), cm=r("confusion.csv", index_col=0), rep=r("class_report.csv", index_col=0),
                meta=json.load(open(f"{A}/meta.json")))
@st.cache_resource
def model():
    import sklearn
    versi = json.load(open(f"{A}/meta.json")).get("versi_sklearn")
    if versi and versi != sklearn.__version__:
        st.warning(f"Model dilatih dengan scikit-learn {versi}, sedangkan server memakai {sklearn.__version__}. "
                   "Samakan versinya di requirements.txt agar hasil prediksi konsisten.", icon=":material/warning:")
    return joblib.load(f"{A}/model_rf.joblib")

D = muat(); meta = D["meta"]; df = D["df"].copy(); profil = D["profil"]
SEGS = sorted(int(s) for s in df["SEGMEN"].unique())
NAMA = {int(k): v for k, v in meta["nama_segmen"].items()}
if NAMA_SEGMEN and set(NAMA_SEGMEN) == set(SEGS):
    NAMA = dict(NAMA_SEGMEN)
nm = lambda s: NAMA.get(int(s), f"Segmen {s}")
nomor = lambda s: f"Segmen {int(s)}"
_t = pd.Timestamp(meta["tanggal_referensi"]); TANGGAL = f"{_t.day} {BULAN[_t.month - 1]} {_t.year}"
df["NAMA_SEGMEN"] = df["SEGMEN"].map(nm)
URUT_SEG = [nm(s) for s in SEGS]
WARNA_SEG = dict(zip(URUT_SEG, PAL_SEG * 3)); WARNA_ID = {s: WARNA_SEG[nm(s)] for s in SEGS}
CO = {"NAMA_SEGMEN": URUT_SEG, "Segmen": URUT_SEG, "PRIORITAS": list(WARNA_PRI), "Prioritas": list(WARNA_PRI)}
ribu = lambda v: f"{v:,.0f}".replace(",", ".")
des = lambda v, d=1: f"{v:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")
rp = lambda v: "Rp" + (des(v / 1e6, 1) + " jt" if v >= 1e6 else ribu(v / 1e3) + " rb")
esc = html.escape

ARAH = {  # Tabel matriks prioritas pendekatan layanan (Bab III)
    ("Tinggi", "Tinggi"): ("Prioritas 1", "Pendekatan personal dan kunjungan langsung, pemutakhiran data kontak, serta penawaran produk simpanan atau pembiayaan yang sesuai kemampuan dan ketentuan yang berlaku."),
    ("Tinggi", "Rendah"): ("Prioritas 2", "Pemeliharaan hubungan melalui kanal yang sudah aktif (telepon, pesan singkat, atau mobile banking) dan penawaran produk secara tertarget."),
    ("Rendah", "Tinggi"): ("Prioritas 3", "Layanan dasar dan edukasi keamanan transaksi, pendampingan autentikasi berkala, pemutakhiran data, dan pertemuan kolektif pada hari pembayaran pensiun."),
    ("Rendah", "Rendah"): ("Prioritas 4", "Layanan standar dan komunikasi massal."),
}
RINGKAS = {"Prioritas 1": "Pendekatan personal dan kunjungan langsung", "Prioritas 2": "Pemeliharaan hubungan melalui kanal aktif",
           "Prioritas 3": "Edukasi dan pendampingan layanan dasar", "Prioritas 4": "Layanan standar dan komunikasi massal"}
KP = {"RATA_MUTASI_KREDIT": "Dana masuk per bulan (mutasi kredit)", "SALDO_MENGENDAP": "Saldo mengendap", "RASIO_SALDO_MUTASI": "Rasio saldo terhadap mutasi"}
KK = {"FREKUENSI_TRANSAKSI": "Frekuensi transaksi (kriteria cost)", "PROPORSI_TANPA_HP": "Proporsi tanpa nomor HP", "USIA": "Rata-rata usia"}
COST = {"FREKUENSI_TRANSAKSI"}
LABEL_VAR = {"USIA": "Usia", "SALDO_MENGENDAP": "Saldo mengendap", "RATA_MUTASI_KREDIT": "Dana masuk per bulan",
             "LAMA_NASABAH": "Lama menjadi nasabah", "FREKUENSI_TRANSAKSI": "Frekuensi transaksi", "RASIO_SALDO_MUTASI": "Rasio saldo/mutasi",
             "JUMLAH_REKENING": "Jumlah rekening", "PUNYA_NO_HP": "Nomor HP tercatat", "JENIS_KELAMIN": "Jenis kelamin",
             "KELOMPOK_MITRA": "Kelompok mitra", "PRODUCT_CODE": "Kode produk", "NAMA_OUTLET": "Outlet", "INSTANSIPENYALUR": "Instansi penyalur",
             "PROPORSI_TANPA_HP": "Tanpa nomor HP"}
NUM_PROFIL = ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI", "PROPORSI_TANPA_HP"]

# ---------------- state lintas halaman ----------------
for c in list(KP) + list(KK):
    st.session_state["w_" + c] = st.session_state.get("w_" + c, 1 / 3)
st.session_state["seg"] = st.session_state.get("seg", SEGS[0])

def saw(krit, bobot):
    """SAW: benefit r = x/max x, cost r = min x/x; V = Σ w r (Taherdoost, 2023)."""
    w = pd.Series(bobot, dtype=float); w = w / w.sum()
    r = pd.DataFrame({c: (krit[c].min() / krit[c]) if c in COST else (krit[c] / krit[c].max()) for c in w.index})
    return (r * w).sum(axis=1), r

def hitung_prioritas(wP, wK):
    VP, rP = saw(D["krit"], wP); VK, rK = saw(D["krit"], wK)
    mP, mK = VP.median(), VK.median()
    p = pd.DataFrame({"Segmen": [nm(s) for s in VP.index], "Skor P": VP.values, "Skor K": VK.values,
                      "Potensi": np.where(VP >= mP, "Tinggi", "Rendah"), "Keterlibatan": np.where(VK >= mK, "Tinggi", "Rendah")}, index=VP.index)
    p["Prioritas"] = [ARAH[(a, b)][0] for a, b in zip(p["Potensi"], p["Keterlibatan"])]
    p["Arah pendekatan layanan"] = [ARAH[(a, b)][1] for a, b in zip(p["Potensi"], p["Keterlibatan"])]
    p["Jumlah nasabah"] = profil["JUMLAH"].reindex(p.index).values
    return p, rP, rK, mP, mK

setara = {c: 1 / 3 for c in KP}, {c: 1 / 3 for c in KK}
prio_dasar = hitung_prioritas(*setara)[0]
wP = {c: st.session_state["w_" + c] for c in KP}; wK = {c: st.session_state["w_" + c] for c in KK}
if sum(wP.values()) == 0: wP = setara[0]
if sum(wK.values()) == 0: wK = setara[1]
prio, rP, rK, mP, mK = hitung_prioritas(wP, wK)
simulasi = any(abs(st.session_state["w_" + c] - 1 / 3) > 1e-9 for c in list(KP) + list(KK))
df["PRIORITAS"] = df["SEGMEN"].map(prio["Prioritas"])

def ciri(s):
    """Ciri menonjol berdasarkan peringkat antarsegmen (tertinggi/terendah), tanpa ambang buatan."""
    out = []
    lbl = lambda v: "proporsi tanpa nomor HP" if v == "PROPORSI_TANPA_HP" else LABEL_VAR[v][0].lower() + LABEL_VAR[v][1:]
    for v in ["SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "FREKUENSI_TRANSAKSI", "USIA", "LAMA_NASABAH", "PROPORSI_TANPA_HP"]:
        col = profil[v]
        if col.idxmax() == s: out.append(f"{lbl(v)} tertinggi")
        elif col.idxmin() == s: out.append(f"{lbl(v)} terendah")
    return out or ["tidak ada variabel yang tertinggi atau terendah antarsegmen"]

# ======================================================================
# Komponen
# ======================================================================
def card_chart(fig, key=None, select=False):
    with st.container(border=True, key=f"card_{key}"):
        return st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False, "responsive": True},
                               on_select="rerun" if select else "ignore", selection_mode="points")

def kepala(judul, lead):
    st.markdown(f'<header class="ph"><h1>{esc(judul)}</h1><p>{lead}</p></header>',
                unsafe_allow_html=True)

def bagian(judul, ket=""):
    st.markdown(f'<div class="sec"><h2>{esc(judul)}</h2>{f"<p>{ket}</p>" if ket else ""}</div>', unsafe_allow_html=True)

def cara(teks):
    """Kalimat 'cara membaca' di bawah grafik, dalam bahasa sehari-hari."""
    st.markdown(f'<div class="cara"><b>Cara membaca:</b> {teks}</div>', unsafe_allow_html=True)

def peringatan_simulasi(key):
    """Tampil di setiap halaman bila bobot SAW sedang diubah, supaya hasil simulasi tidak tertukar dengan hasil penelitian."""
    if not simulasi:
        return
    a, b = st.columns([4, 1], vertical_alignment="center")
    a.markdown('<div class="simwarn">Sedang menampilkan hasil simulasi bobot, bukan hasil penelitian (bobot setara). '
               'Kategori prioritas di semua halaman ikut berubah.</div>', unsafe_allow_html=True)
    b.button("Kembali ke hasil penelitian", key=f"reset_{key}", icon=":material/restart_alt:", width="stretch", on_click=reset_bobot)

def reset_bobot():
    for c_ in list(KP) + list(KK): st.session_state["w_" + c_] = 1 / 3

def stamp(pr, teks=None):
    return f'<span class="stamp" style="--p:{WARNA_PRI[pr]};--pt:{TEKS_PRI[pr]}">{esc(teks or pr)}</span>'

def pilih_segmen(key):
    """Pemilih segmen yang tersinkron di semua halaman."""
    v = st.segmented_control("Segmen", SEGS, format_func=nm, key=key, default=st.session_state["seg"], label_visibility="collapsed")
    if v is not None and v != st.session_state["seg"]:
        st.session_state["seg"] = v
    return st.session_state["seg"]

def tangkap_klik(ev):
    try:
        pts = ev.selection.points
        if pts:
            cd = pts[0]["customdata"]
            s = int(float(cd[0] if isinstance(cd, (list, tuple)) else cd.get("0", next(iter(cd.values())))))
            if s != st.session_state["seg"]:
                st.session_state["seg"] = s; st.rerun()
    except Exception:
        pass

def matrix_html(sorot=None):
    pos = [("Rendah", "Tinggi"), ("Tinggi", "Tinggi"), ("Rendah", "Rendah"), ("Tinggi", "Rendah")]
    tiles = []
    for p_, k_ in pos:
        pr = ARAH[(p_, k_)][0]; c = WARNA_PRI[pr]
        seg = prio[(prio["Potensi"] == p_) & (prio["Keterlibatan"] == k_)]
        chips = "".join(f'<span class="chip{" sel" if sorot == i else ""}" style="--s:{WARNA_ID[i]}">{esc(r["Segmen"])} <span>{ribu(r["Jumlah nasabah"])}</span></span>'
                        for i, r in seg.iterrows())
        isi = f'<div class="chips">{chips}</div>' if chips else '<div class="empty">Tidak ada segmen di kuadran ini</div>'
        tiles.append(f'<div class="tile{" on" if len(seg) else ""}" style="--c:{c}"><div class="hd"><span class="pr">{pr}</span>{stamp(pr, str(len(seg)) + " segmen") if len(seg) else ""}</div>'
                     f'<div class="q">Potensi {p_.lower()}, keterlibatan {k_.lower()}</div>{isi}<div class="act">{RINGKAS[pr]}</div></div>')
    return (f'<div class="matrix"><div class="axis-y">Kebutuhan keterlibatan, naik ke atas</div>{tiles[0]}{tiles[1]}'
            f'{tiles[2]}{tiles[3]}<div></div><div class="axis-x">Potensi bisnis, naik ke kanan</div></div>')

def buku_saldo():
    """Elemen khas: saldo mengendap dinyatakan sebagai jumlah bulan dana pensiun yang tertahan di rekening."""
    rows = []
    for r_, s in enumerate(SEGS):
        bulan = profil.loc[s, "SALDO_MENGENDAP"] / profil.loc[s, "RATA_MUTASI_KREDIT"]
        cells = "".join(f'<div class="m"><i style="--w:{max(0.0, min(1.0, bulan - k)) * 100:.0f}%;--k:{k};--r:{r_}"></i></div>' for k in range(12))
        lebih = f'<span class="more">+{des(bulan - 12, 1)} bln di luar buku</span>' if bulan > 12 else ""
        rows.append(f'<div class="lrow" style="--c:{WARNA_ID[s]}" title="{esc(nm(s))}: saldo rata-rata {rp(profil.loc[s, "SALDO_MENGENDAP"])}, '
                    f'mutasi kredit rata-rata {rp(profil.loc[s, "RATA_MUTASI_KREDIT"])} per bulan">'
                    f'<div class="lname"><span class="sw"></span><div>{esc(nm(s))}<small>{ribu(profil.loc[s, "JUMLAH"])} nasabah</small></div></div>'
                    f'<div class="months">{cells}</div><div class="lval">{des(bulan, 1)}<small>bulan</small>{lebih}</div></div>')
    return ('<div class="ledger"><h3>Berapa banyak dana pensiun yang tersisa di rekening?</h3>'
            '<div class="sub">Rata-rata saldo dibandingkan dana pensiun yang masuk dalam sebulan. Satu kotak sama dengan satu bulan dana pensiun. '
            'Contoh: 0,5 bulan berarti saldo rata-rata hanya setara setengah bulan dana pensiun.</div>'
            + '<div class="lrows">' + "".join(rows) + '</div><div class="lscale"><div></div><span><span>1 bln</span><span>6 bln</span><span>12 bln</span></span><div></div></div></div>')

def wafel():
    """100 kotak = seluruh nasabah; dikelompokkan per prioritas lalu per segmen (pembulatan sisa terbesar)."""
    sz = df.groupby(["PRIORITAS", "SEGMEN"]).size().reset_index(name="n")
    sz["o"] = sz["PRIORITAS"].map({p: i for i, p in enumerate(WARNA_PRI)}); sz = sz.sort_values(["o", "SEGMEN"])
    raw = sz["n"] / sz["n"].sum() * 100; base = np.floor(raw).astype(int)
    sisa = 100 - base.sum(); base[(raw - base).sort_values(ascending=False).index[:sisa]] += 1
    sel, cells, leg = st.session_state["seg"], [], []
    for (i, r), k in zip(sz.iterrows(), base):
        c = WARNA_PRI[r["PRIORITAS"]]
        alt = " alt" if list(sz[sz["PRIORITAS"] == r["PRIORITAS"]]["SEGMEN"]).index(r["SEGMEN"]) % 2 else ""
        cells += [f'<i class="{alt.strip()}" style="--c:{c}" title="{esc(nm(r["SEGMEN"]))}, {r["PRIORITAS"]}"></i>'] * int(k)
        leg.append(f'<div style="--c:{c}"><i class="{alt.strip()}"></i><div><b>{esc(nm(r["SEGMEN"]))}</b> <span>{r["PRIORITAS"]}</span></div>'
                   f'<div><b>{ribu(r["n"])}</b> <span>({des(raw[i], 1)}%)</span></div></div>')
    return (f'<div class="waffle-card"><h3>Siapa yang dilayani lebih dulu</h3><div class="sub">Satu kotak mewakili 1% nasabah, '
            f'diwarnai menurut kategori prioritas.</div><div class="wrap-waffle"><div class="waffle">{"".join(cells)}</div>'
            f'<div class="wlegend">{"".join(leg)}</div></div></div>')

def kartu_segmen(s):
    pr = prio.loc[s, "Prioritas"]; pct = profil.loc[s, "PERSEN"]
    traits = "".join(f"<span>{esc(t)}</span>" for t in ciri(s)[:3])
    return (f'<div class="seg" style="--c:{WARNA_ID[s]}"><div class="top"><span class="nm">{esc(nm(s))}</span>{stamp(pr)}</div>'
            f'<div class="size"><b>{ribu(profil.loc[s, "JUMLAH"])}</b> nasabah, {des(pct)}%</div>'
            f'<div class="bar"><i style="width:{min(100, pct / profil["PERSEN"].max() * 100):.0f}%"></i></div>'
            f'<div class="traits">{traits}</div></div>')

def footer():
    st.markdown(f'<div class="foot"><span>Bank BTN KC Pematang Siantar. Data core banking per {esc(TANGGAL)}, '
                f'seluruh nasabah memakai ID samaran.</span><span>K-Means, Random Forest, dan SAW pada tahap deployment CRISP-DM</span></div>',
                unsafe_allow_html=True)

# ======================================================================
# Halaman
# ======================================================================
def ringkasan():
    urut = prio.sort_values(["Prioritas", "Skor P"], ascending=[True, False])
    top = urut.iloc[0]; segs_top = prio.loc[prio["Prioritas"] == top["Prioritas"]]
    judul = "Analisis Segmentasi dan Klasifikasi Profil Nasabah Pensiun"
    sub = (f"<b>{ribu(meta['n_nasabah'])} nasabah pensiun</b> terbagi ke dalam {meta['K']} segmen profil berdasarkan karakteristik demografis, keuangan, "
           f"dan perilaku transaksi. ")
    if top["Prioritas"] == "Prioritas 1":
        sub += (f"<b>{esc(' dan '.join(segs_top['Segmen']))}</b> ({ribu(segs_top['Jumlah nasabah'].sum())} nasabah) memiliki skor potensi bisnis "
                f"dan kebutuhan keterlibatan yang sama-sama tinggi, sehingga berada di prioritas 1.")
    else:
        sub += (f"Belum ada segmen yang skor potensi bisnis dan kebutuhan keterlibatannya sama-sama tinggi. Prioritas teratas saat ini adalah "
                f"<b>{esc(' dan '.join(segs_top['Segmen']))}</b> ({top['Prioritas'].lower()}).")
    peringatan_simulasi("ringkasan")
    st.markdown(f"""<section class="hero"><div class="hero-copy"><div class="org"><i></i>Bank BTN KC Pematang Siantar, data per {esc(TANGGAL)}</div>
      <h1>{esc(judul)}</h1><p class="lead">{sub}</p>
      <div class="stats"><div><b>{ribu(meta['n_nasabah'])}</b>nasabah pensiun</div><div><b>{meta['K']}</b>segmen profil</div>
      <div><b>{des(meta['silhouette'], 3)}</b>Silhouette K-Means: kerapian segmen, skala −1 sampai 1</div>
      <div><b>{des(meta['metrik']['f1_macro'], 3)}</b>F1-macro Random Forest: ketepatan mengenali segmen, skala 0 sampai 1</div></div></div>
      {buku_saldo()}</section>""", unsafe_allow_html=True)
    with st.expander("Panduan istilah di dashboard ini", icon=":material/menu_book:"):
        st.markdown("""<dl class="istilah">
<dt>Segmen</dt><dd>Kelompok nasabah yang profilnya mirip, dibentuk dengan K-Means dari usia, saldo, dana pensiun masuk, lama menjadi nasabah, frekuensi transaksi, dan rasio saldo terhadap dana masuk.</dd>
<dt>Saldo mengendap</dt><dd>Uang yang tersisa di rekening.</dd>
<dt>Mutasi kredit</dt><dd>Dana yang masuk ke rekening per bulan, terutama dana pensiun.</dd>
<dt>Skor potensi bisnis (P)</dt><dd>Skor 0 sampai 1 dari dana masuk, saldo, dan rasio saldo terhadap dana masuk. Makin besar, makin besar nilai bisnis segmen bagi bank.</dd>
<dt>Skor kebutuhan keterlibatan (K)</dt><dd>Skor 0 sampai 1 dari usia, proporsi nasabah tanpa nomor HP, dan jarangnya bertransaksi. Makin besar, makin perlu didampingi.</dd>
<dt>Tinggi dan rendah</dt><dd>Skor yang sama dengan atau di atas nilai tengah (median) semua segmen disebut tinggi, di bawahnya disebut rendah.</dd>
<dt>Prioritas 1 sampai 4</dt><dd>Gabungan kategori P dan K. Prioritas 1: P tinggi dan K tinggi. Prioritas 2: P tinggi, K rendah. Prioritas 3: P rendah, K tinggi. Prioritas 4: keduanya rendah.</dd>
<dt>Silhouette</dt><dd>Ukuran kerapian segmen hasil K-Means, dari −1 sampai 1. Makin tinggi, makin jelas batas antarsegmen.</dd>
<dt>F1-macro</dt><dd>Ukuran ketepatan Random Forest mengenali segmen, dari 0 sampai 1. Makin dekat ke 1, makin tepat.</dd>
</dl>""", unsafe_allow_html=True)

    bagian("Kenali tiap segmen", "Buka profil untuk melihat rincian, perbandingan, dan arah pendekatan layanannya.")
    per_baris = 5 if len(SEGS) == 5 else min(4, len(SEGS))
    for i in range(0, len(SEGS), per_baris):
        cols = st.columns(per_baris, gap="small")
        for col, s in zip(cols, SEGS[i:i + per_baris]):
            with col, st.container(key=f"segbox_{s}"):
                st.markdown(kartu_segmen(s), unsafe_allow_html=True)
                if st.button("Buka profil", key=f"go_{s}", icon=":material/person_search:", width="stretch"):
                    st.session_state["seg"] = s
                    st.switch_page(HAL["profil"])

    besar = profil["JUMLAH"].idxmax(); tanpa = (1 - df["PUNYA_NO_HP"].mean()) * 100; hp_seg = profil["PROPORSI_TANPA_HP"].idxmax()
    top_var = LABEL_VAR.get(D["perm"].index[0], D["perm"].index[0])
    kartu = [
        (f"{des(profil.loc[besar, 'PERSEN'])}%", f"nasabah berada di <b>{esc(nm(besar))}</b>, segmen terbesar, yang termasuk {prio.loc[besar, 'Prioritas'].lower()}.", WARNA_ID[besar], ""),
        (f"{des(tanpa)}%", f"nasabah tidak memiliki nomor HP tercatat. Proporsi tertinggi ada di <b>{esc(nm(hp_seg))}</b> ({des(profil.loc[hp_seg, 'PROPORSI_TANPA_HP'] * 100)}%).", WARNA_PRI["Prioritas 1"], ""),
        (esc(top_var), "adalah variabel yang paling menentukan segmen (diukur dengan <i>permutation importance</i>).", BLUE, " word"),
        (des(meta["metrik"]["f1_macro"], 3), "ketepatan Random Forest mengenali segmen pada data uji (F1-macro, skala 0 sampai 1). Segmen dapat dikenali kembali secara konsisten dari profil nasabah.", "#0F9D8A", ""),
    ]
    bagian("Temuan utama")
    st.markdown('<div class="finds">' + "".join(f'<div class="fd" style="--c:{c}"><div class="k{w}">{k}</div><p>{t}</p></div>' for k, t, c, w in kartu)
                + "</div>", unsafe_allow_html=True)

    bagian("Matriks prioritas pendekatan layanan", "Skor SAW di atas atau sama dengan median antarsegmen masuk kategori tinggi.")
    a, b = st.columns([1.1, 1], gap="medium")
    with a:
        st.markdown(matrix_html(st.session_state["seg"]), unsafe_allow_html=True)
    with b:
        st.markdown(wafel(), unsafe_allow_html=True)
    cara("kotak kiri menempatkan setiap segmen ke salah satu dari empat prioritas. Ke kanan berarti potensi bisnis makin tinggi, ke atas berarti "
         "kebutuhan keterlibatan makin tinggi. Kotak kanan menunjukkan berapa banyak nasabah di tiap prioritas; satu kotak kecil sama dengan 1% nasabah.")

    ct = pd.crosstab(df["NAMA_OUTLET"], df["PRIORITAS"]).reindex(columns=[p for p in WARNA_PRI if p in set(df["PRIORITAS"])])
    ct = ct.loc[ct.sum(axis=1).sort_values().index]
    f = go.Figure()
    for p_ in ct.columns:
        f.add_trace(go.Bar(y=ct.index, x=ct[p_], name=p_, orientation="h", marker=dict(color=WARNA_PRI[p_], line=dict(color="#fff", width=1)),
                           hovertemplate="%{y}<br>" + p_ + ": %{x:,} nasabah<extra></extra>"))
    f.update_layout(barmode="stack", title="Sebaran prioritas di setiap outlet", height=max(300, 90 + 46 * len(ct)), bargap=.35,
                    xaxis_title="", yaxis_title="", legend=dict(orientation="h", y=-0.12, yanchor="top"), margin=dict(b=80))
    st.write("")
    card_chart(f, key="outlet")
    cara("setiap batang adalah satu outlet. Panjang batang menunjukkan jumlah nasabah, dan warnanya menunjukkan pembagian nasabah ke tiap prioritas.")
    footer()

def profil_segmen():
    kepala("Profil segmen", "Pilih segmen, lalu bandingkan dengan segmen lain atau dengan rata-rata semua nasabah. "
           "Segmen yang dipilih di sini ikut terpilih di halaman lain.")
    peringatan_simulasi("profil")
    a, b = st.columns([2.2, 1], gap="medium", vertical_alignment="bottom")
    with a:
        s = pilih_segmen("seg_profil")
    opsi_b = ["semua"] + [t for t in SEGS if t != s]
    with b:
        banding = st.selectbox("Bandingkan dengan", opsi_b, format_func=lambda v: "Rata-rata semua nasabah" if v == "semua" else nm(v))
    pr = prio.loc[s, "Prioritas"]; c = WARNA_ID[s]

    ref = (pd.Series({v: df[v].mean() for v in NUM_PROFIL if v != "PROPORSI_TANPA_HP"} | {"PROPORSI_TANPA_HP": 1 - df["PUNYA_NO_HP"].mean()})
           if banding == "semua" else profil.loc[banding, NUM_PROFIL])
    nama_ref = "rata-rata" if banding == "semua" else nm(banding)

    def delta(v, val, refv):
        if v in ("USIA", "LAMA_NASABAH"): d = val - refv; teks = f"{'+' if d >= 0 else '−'}{des(abs(d))} th"
        elif v == "PROPORSI_TANPA_HP": d = (val - refv) * 100; teks = f"{'+' if d >= 0 else '−'}{des(abs(d))} poin"
        else: d = (val / refv - 1) * 100 if refv else 0; teks = f"{'+' if d >= 0 else '−'}{des(abs(d), 0)}%"
        kls = "flat" if abs(d) < 0.5 else ("up" if d > 0 else "down")
        panah = "" if kls == "flat" else ("▲ " if d > 0 else "▼ ")
        return f'<em class="{kls}">{panah}{teks} vs {esc(nama_ref)}</em>'

    fakta = [("Rata-rata usia", f"{des(profil.loc[s, 'USIA'])} th", "USIA"), ("Saldo mengendap", rp(profil.loc[s, "SALDO_MENGENDAP"]), "SALDO_MENGENDAP"),
             ("Dana masuk per bulan", rp(profil.loc[s, "RATA_MUTASI_KREDIT"]), "RATA_MUTASI_KREDIT"),
             ("Transaksi per bulan", des(profil.loc[s, "FREKUENSI_TRANSAKSI"]), "FREKUENSI_TRANSAKSI"),
             ("Lama menjadi nasabah", f"{des(profil.loc[s, 'LAMA_NASABAH'])} th", "LAMA_NASABAH"),
             ("Tanpa nomor HP", f"{des(profil.loc[s, 'PROPORSI_TANPA_HP'] * 100)}%", "PROPORSI_TANPA_HP")]
    a, b = st.columns([1, 1.1], gap="medium")
    with a:
        st.markdown(f"""<div class="persona" style="--c:{c};--p:{WARNA_PRI[pr]}"><div class="band">{stamp(pr)}<h2>{esc(nm(s))}</h2>
          <div class="size">{ribu(profil.loc[s, 'JUMLAH'])} nasabah, {des(profil.loc[s, 'PERSEN'])}% dari seluruh nasabah</div></div>
          <div class="body"><div class="lbl">Ciri menonjol</div><div class="tags">{''.join(f'<span>{esc(x)}</span>' for x in ciri(s))}</div>
          <div class="facts">{''.join(f'<div>{k}<b>{v}</b>{delta(var, profil.loc[s, var], ref[var])}</div>' for k, v, var in fakta)}</div>
          <div class="act"><b>Arah pendekatan layanan.</b> {esc(prio.loc[s, 'Arah pendekatan layanan'])}</div></div></div>""", unsafe_allow_html=True)
    with b:
        # perbandingan rata-rata antarsegmen dalam satuan asli (pengganti grafik radar)
        VAR_BANDING = [("USIA", "Usia rata-rata", lambda v: f"{des(v)} th"), ("SALDO_MENGENDAP", "Saldo mengendap", rp),
                       ("RATA_MUTASI_KREDIT", "Dana masuk per bulan", rp), ("LAMA_NASABAH", "Lama menjadi nasabah", lambda v: f"{des(v)} th"),
                       ("FREKUENSI_TRANSAKSI", "Transaksi per bulan", lambda v: f"{des(v)} kali"),
                       ("PROPORSI_TANPA_HP", "Tanpa nomor HP", lambda v: f"{des(v * 100, 0)}%")]
        with st.container(border=True, key="card_banding"):
            st.markdown("#### Perbandingan rata-rata antarsegmen")
            for r_ in range(0, len(VAR_BANDING), 2):
                kol = st.columns(2, gap="small")
                for k_, (v, judul_v, fm) in zip(kol, VAR_BANDING[r_:r_ + 2]):
                    vals = [profil.loc[t, v] for t in SEGS]
                    warna = [WARNA_ID[t] if t in (s, banding) else "#CBD5E1" for t in SEGS]
                    g = go.Figure(go.Bar(y=[nm(t) for t in SEGS], x=vals, orientation="h", marker=dict(color=warna),
                                         text=[fm(x_) for x_ in vals], textposition="outside", cliponaxis=False, textfont=dict(size=11),
                                         hovertemplate="%{y}: %{text}<extra></extra>"))
                    g.update_xaxes(range=[0, max(vals) * 1.6], showticklabels=False, showgrid=False, zeroline=False)
                    g.update_yaxes(autorange="reversed", tickfont=dict(size=11, color=INK))
                    g.update_layout(title=dict(text=judul_v, font=dict(size=14)), height=190, bargap=.3, margin=dict(l=4, r=4, t=36, b=4))
                    with k_:
                        st.plotly_chart(g, width="stretch", theme=None, key=f"bd_{v}", config={"displaylogo": False, "displayModeBar": False})
        cara(f"batang berwarna adalah <b>{esc(nm(s))}</b>" + (f" dan <b>{esc(nm(banding))}</b> sebagai pembanding" if banding != "semua" else "")
             + ". Batang abu-abu adalah segmen lain. Angka di ujung batang adalah nilai rata-ratanya.")

    st.write("")
    t1, t2 = st.tabs([":material/straighten: Rentang nilai", ":material/stacked_bar_chart: Komposisi data kategori"])
    with t1:
        x, y = st.columns([1, 2.6], gap="medium")
        var = x.radio("Variabel", ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI", "RASIO_SALDO_MUTASI"],
                      format_func=lambda v: "Dana masuk per bulan" if v == "RATA_MUTASI_KREDIT" else LABEL_VAR[v])
        uang = var in ("SALDO_MENGENDAP", "RATA_MUTASI_KREDIT")
        fmt = rp if uang else (lambda v: des(v, 2)) if var == "RASIO_SALDO_MUTASI" else (lambda v: des(v, 0))
        satuan = {"USIA": " th", "LAMA_NASABAH": " th", "FREKUENSI_TRANSAKSI": " kali/bln"}.get(var, "")
        q = df.groupby("SEGMEN")[var].quantile([.25, .5, .75]).unstack()
        with y:
            f = go.Figure()
            for t in SEGS:
                q1, md, q3 = q.loc[t, .25], q.loc[t, .5], q.loc[t, .75]
                op = 1 if t == s else .45
                f.add_trace(go.Scatter(x=[q1, q3], y=[nm(t), nm(t)], mode="lines", line=dict(color=WARNA_ID[t], width=14), opacity=op,
                                       hovertemplate=f"{esc(nm(t))}: separuh nasabah antara {fmt(q1)}{satuan} dan {fmt(q3)}{satuan}<extra></extra>", showlegend=False))
                f.add_trace(go.Scatter(x=[md], y=[nm(t)], mode="markers+text", marker=dict(size=16, color="#fff", line=dict(color=INK, width=2.5)),
                                       text=[f"{fmt(md)}{satuan}"], textposition="top center", textfont=dict(size=12, color=INK), opacity=max(op, .7),
                                       hovertemplate=f"{esc(nm(t))}: nilai tengah {fmt(md)}{satuan}<extra></extra>", showlegend=False))
            if var == "SALDO_MENGENDAP":
                tv = [5e4, 1e5, 3e5, 1e6, 3e6, 1e7, 3e7]
                f.update_xaxes(type="log", tickvals=tv, ticktext=[rp(v) for v in tv])
            elif var == "RATA_MUTASI_KREDIT":
                tv = [1e6 * k for k in range(1, 13)]
                f.update_xaxes(tickvals=tv, ticktext=[rp(v) for v in tv])
            elif satuan:
                f.update_xaxes(ticksuffix=satuan)
            f.update_yaxes(autorange="reversed", tickfont=dict(size=12, color=INK), showgrid=False)
            judul_var = "dana masuk per bulan" if var == "RATA_MUTASI_KREDIT" else LABEL_VAR[var].lower()
            card_chart(f.update_layout(title=f"Rentang {judul_var} per segmen", height=360, xaxis_title="", yaxis_title=""), key="rentang")
            cara("titik putih adalah nilai tengah (median) tiap segmen. Batang berwarna adalah rentang tempat separuh nasabah segmen itu berada "
                 "(dari kuartil pertama sampai kuartil ketiga). Batang yang tidak saling tumpang tindih berarti segmennya jelas berbeda pada variabel ini."
                 + (" Rasio 1 berarti saldo setara dengan dana yang masuk dalam sebulan." if var == "RASIO_SALDO_MUTASI" else ""))
    with t2:
        x, y = st.columns([1, 2.6], gap="medium")
        kat = x.radio("Data kategori", ["KELOMPOK_MITRA", "PRODUCT_CODE", "JENIS_KELAMIN", "NAMA_OUTLET", "INSTANSIPENYALUR"],
                      format_func=LABEL_VAR.get)
        with y:
            comp = pd.crosstab(df["NAMA_SEGMEN"], df[kat].astype(str), normalize="index").mul(100).reset_index().melt(id_vars="NAMA_SEGMEN")
            seq = ["#0F2744", "#1452CC", "#5B8DEF", "#9DBCF5", "#F5A524", "#F7C873", "#94A3B8", "#C9D3E0"]
            card_chart(px.bar(comp, y="NAMA_SEGMEN", x="value", color=kat, orientation="h", category_orders=CO, color_discrete_sequence=seq,
                              title=f"Komposisi {LABEL_VAR[kat].lower()} di tiap segmen (%)", custom_data=[kat])
                       .update_traces(marker_line_color="#fff", marker_line_width=1, hovertemplate="%{y}<br>%{customdata[0]}: %{x:.1f}%<extra></extra>")
                       .update_layout(xaxis_title="Persen nasabah dalam segmen", yaxis_title="", height=max(300, 160 + 44 * len(SEGS)), bargap=.3,
                                      legend=dict(orientation="h", y=1.0, yanchor="bottom", title_text="")), key="komp")
            cara("setiap batang adalah satu segmen dan panjangnya selalu 100%. Potongan warna menunjukkan persentase nasabah di segmen itu yang masuk "
                 "tiap kategori." + (" Arti kode produk mengikuti kamus data bank." if kat == "PRODUCT_CODE" else ""))

    with st.expander("Mengapa jumlah segmennya " + str(meta["K"]) + "? (Elbow, Silhouette, Davies-Bouldin, dan stabilitas ARI)", icon=":material/rule:"):
        ke = D["k_eval"]; k_sil = int(ke.loc[ke["Silhouette"].idxmax(), "k"]); k_dbi = int(ke.loc[ke["DBI"].idxmin(), "k"])
        ari_min = D["ari"]["ARI"].min()
        st.markdown(f"K-Means dicoba dengan 2 sampai 10 segmen. Silhouette tertinggi ada pada **k = {k_sil}** dan Davies-Bouldin terendah ada pada "
                    f"**k = {k_dbi}**. Jumlah segmen yang dipakai adalah **{meta['K']}**. Saat K-Means diulang dengan titik awal berbeda, kesamaan hasilnya "
                    f"(ARI) paling rendah {des(ari_min, 3)} dari nilai maksimum 1, artinya pembagian segmennya stabil.")
        cols = st.columns(3)
        for col, m, t in zip(cols, ["WCSS", "Silhouette", "DBI"], ["Elbow (WCSS)", "Silhouette, makin tinggi makin baik", "Davies-Bouldin, makin rendah makin baik"]):
            f = px.line(ke, x="k", y=m, markers=True, title=t).update_traces(line_color=BLUE, line_width=3, marker_size=9,
                                                                             marker=dict(line=dict(color="#fff", width=2)))
            f.add_vline(x=meta["K"], line_dash="dot", line_color=GOLD, line_width=2, annotation_text=f"k = {meta['K']}")
            with col: card_chart(f.update_layout(height=300), key="k_" + m)
        cara("Elbow: cari titik tempat garis mulai melandai seperti siku. Silhouette: makin tinggi makin baik. Davies-Bouldin: makin rendah makin baik. "
             "Garis kuning putus-putus menandai jumlah segmen yang dipakai.")
        x, y = st.columns(2); x.dataframe(ke.round(4), hide_index=True, width="stretch"); y.dataframe(D["ari"].round(4), hide_index=True, width="stretch")
    footer()

def variabel_penentu():
    kepala("Variabel penentu segmen", "Random Forest dilatih untuk menebak segmen seorang nasabah dari profilnya. Halaman ini menunjukkan "
           "seberapa tepat tebakannya dan variabel mana yang paling menentukan segmen.")
    m = meta["metrik"]
    ring = lambda daftar, kelas="": (f'<div class="rings {kelas}">' + "".join(
        f'<div class="ring" style="--v:{v * 100:.1f};--c:{c}"><div class="dial"><b>{des(v * 100, 1)}%</b></div>'
        f'<div class="t"><strong>{k}</strong>{t}<br><span class="num">{des(v, 4)}</span></div></div>' for k, v, t, c in daftar) + "</div>")
    st.markdown(ring([("Akurasi", m["accuracy"], "tebakan benar pada data uji", BLUE),
                      ("F1-macro", m["f1_macro"], "ukuran utama, adil untuk segmen kecil", GOLD)], "dua"), unsafe_allow_html=True)
    cara(f"akurasi {des(m['accuracy'] * 100, 1)}% berarti dari 100 nasabah di data uji, sekitar {round(m['accuracy'] * 100)} ditebak masuk "
         f"segmen yang benar. F1-macro adalah ukuran utama karena memberi bobot yang sama untuk segmen besar maupun kecil. Keduanya berskala 0 sampai 100%.")

    pm = D["perm"].copy(); pm.index = [LABEL_VAR.get(i, i) for i in pm.index]; pm = pm.sort_values("mean")
    top3 = list(pm.index[::-1][:3])
    bagian("Variabel yang paling menentukan segmen",
           f"Tiga variabel teratas: <b>{esc(top3[0])}</b>, <b>{esc(top3[1])}</b>, dan <b>{esc(top3[2])}</b>.")
    warna = [BLUE if i >= len(pm) - 3 else "#B9CCEC" for i in range(len(pm))]
    f = go.Figure(go.Bar(x=pm["mean"], y=pm.index, orientation="h", error_x=dict(type="data", array=pm["std"], color=MUTED, thickness=1.2),
                         marker=dict(color=warna), text=[des(v, 3) if v > 0.005 else "" for v in pm["mean"]], textposition="inside", insidetextanchor="end",
                         textfont=dict(color="#fff", size=11), cliponaxis=False,
                         hovertemplate="%{y}: F1 turun %{x:.3f}<extra></extra>"))
    card_chart(f.update_layout(title="Pengaruh tiap variabel (permutation importance)", height=460,
                               xaxis_title="Penurunan F1-macro saat data diacak", yaxis_title=""), key="perm")
    cara("makin panjang batang, makin penting variabelnya. Cara mengukurnya: data satu variabel diacak, lalu dilihat seberapa turun ketepatan "
         "model. Batang yang mendekati nol berarti variabel itu hampir tidak berpengaruh.")
    st.info("Label segmen berasal dari variabel yang juga menjadi masukan model. Jadi, ketepatan yang tinggi berarti segmen terpisah dengan jelas "
            "dan dapat dikenali kembali secara konsisten, bukan kemampuan meramal perilaku nasabah.", icon=":material/info:")

    with st.expander("Detail teknis: presisi, recall, MDI, confusion matrix, dan ketepatan per segmen", icon=":material/science:"):
        st.markdown(ring([("Presisi", m["precision_macro"], "rata-rata macro", BLUE), ("Recall", m["recall_macro"], "rata-rata macro", BLUE),
                          ("F1-macro CV", m["f1_macro_cv"], "validasi silang 5-fold pada data latih", BLUE)], "tiga"), unsafe_allow_html=True)
        cara("presisi: dari nasabah yang ditebak masuk suatu segmen, berapa persen yang benar. Recall: dari anggota sebenarnya suatu segmen, berapa "
             "persen yang tertebak. F1-macro CV adalah hasil uji silang 5 kali pada data latih, untuk memastikan hasilnya tidak kebetulan.")
        a, b = st.columns([1, 1], gap="medium")
        with a:
            mdi = D["mdi"].head(12).sort_values()
            mdi.index = [(lambda t: t if len(t) <= 28 else t[:27] + "…")(next((LABEL_VAR[k] + ": " + i[len(k) + 1:].title() for k in LABEL_VAR if i.startswith(k + "_")), LABEL_VAR.get(i, i))) for i in mdi.index]
            f = go.Figure(go.Bar(x=mdi.values, y=mdi.index, orientation="h", marker=dict(color=[GOLD if i >= len(mdi) - 3 else "#F8D99B" for i in range(len(mdi))]),
                                 hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            card_chart(f.update_layout(title="Pembanding: Mean Decrease in Impurity (12 teratas)", height=440, xaxis_title="Nilai MDI", yaxis_title=""), key="mdi")
            cara("cara kedua untuk mengukur pentingnya variabel, dihitung dari struktur pohon Random Forest. Jika urutan teratasnya mirip dengan "
                 "grafik permutation importance, hasil variabel penentunya makin meyakinkan.")
        with b:
            cm = D["cm"]; lab = [nm(x) for x in cm.index]
            z = cm.values / cm.values.sum(axis=1, keepdims=True)
            f = go.Figure(go.Heatmap(z=z, x=lab, y=lab, text=cm.values, texttemplate="%{text}", colorscale=[[0, "#FFFFFF"], [.5, "#9DBCF5"], [1, INK]],
                                     hovertemplate="Sebenarnya %{y}<br>Tebakan %{x}<br>%{text} nasabah<extra></extra>", showscale=False, xgap=3, ygap=3,
                                     textfont=dict(family=DISPLAY, size=14)))
            card_chart(f.update_layout(title="Confusion matrix: tebakan vs sebenarnya", height=440, xaxis_title="Tebakan model",
                                       yaxis_title="Segmen sebenarnya", yaxis_autorange="reversed", xaxis_showgrid=False, yaxis_showgrid=False), key="cm")
            cara("angka adalah jumlah nasabah di data uji. Kotak diagonal (kiri atas ke kanan bawah) adalah tebakan yang benar; kotak lain adalah tebakan yang keliru.")
        with st.container(border=True, key="card_rep"):
            rep = D["rep"].copy()
            rep.index = [nm(i) if str(i).isdigit() else {"accuracy": "Akurasi", "macro avg": "Rata-rata (macro)",
                                                          "weighted avg": "Rata-rata tertimbang"}.get(i, i) for i in rep.index]
            rep = rep.drop(index="Akurasi", errors="ignore")
            rep = rep.rename(columns={"precision": "Presisi", "recall": "Recall", "f1-score": "F1", "support": "Jumlah data uji"})
            st.markdown("#### Ketepatan per segmen (classification report)")
            st.dataframe(rep.style.format(precision=3).format(precision=0, subset=["Jumlah data uji"])
                         .background_gradient(cmap="Blues", subset=["F1"], vmin=0, vmax=1), width="stretch")
            st.caption("Parameter terbaik hasil grid search: " + ", ".join(f"{k.replace('rf__', '')} = {v}" for k, v in meta["best_params"].items()))
    footer()

def prioritas():
    kepala("Prioritas layanan", "Setiap segmen diberi dua skor dengan metode SAW: potensi bisnis (P) dan kebutuhan keterlibatan (K). "
           "Skor yang sama dengan atau di atas nilai tengah (median) semua segmen disebut tinggi. Gabungan keduanya menentukan prioritas 1 sampai 4.")
    top = st.columns([1, 1, 2.2], vertical_alignment="center")
    with top[0].popover("Simulasi bobot kriteria", icon=":material/tune:", width="stretch"):
        st.caption("Hasil penelitian memakai bobot setara. Slider ini hanya untuk simulasi kepekaan prioritas terhadap perubahan bobot.")
        st.markdown("**Potensi bisnis**")
        for c_, l_ in KP.items(): st.slider(l_, 0.0, 1.0, step=0.05, key="w_" + c_)
        st.markdown("**Kebutuhan keterlibatan**")
        for c_, l_ in KK.items(): st.slider(l_, 0.0, 1.0, step=0.05, key="w_" + c_)
    top[1].button("Kembalikan bobot setara", icon=":material/restart_alt:", disabled=not simulasi, width="stretch", on_click=reset_bobot)
    if simulasi:
        berubah = [nm(s) for s in prio.index if prio.loc[s, "Prioritas"] != prio_dasar.loc[s, "Prioritas"]]
        top[2].markdown('<div class="simwarn">' + (f"Sedang simulasi bobot, bukan hasil penelitian. Prioritas berubah untuk {esc(', '.join(berubah))}." if berubah
                        else "Sedang simulasi bobot, bukan hasil penelitian. Prioritas semua segmen masih sama dengan bobot setara.") + "</div>", unsafe_allow_html=True)
    else:
        top[2].markdown('<span class="note">Menampilkan hasil penelitian (bobot setara untuk semua kriteria).</span>', unsafe_allow_html=True)

    a, b = st.columns([1.25, 1], gap="medium")
    with a:
        s_sel = st.session_state["seg"]
        f = go.Figure()
        xr = prio["Skor P"].max() - prio["Skor P"].min(); yr = prio["Skor K"].max() - prio["Skor K"].min()
        x0, x1 = prio["Skor P"].min() - .18 * xr - .03, prio["Skor P"].max() + .18 * xr + .03
        y0, y1 = prio["Skor K"].min() - .18 * yr - .02, prio["Skor K"].max() + .32 * yr + .02
        for (px0, px1, py0, py1, pr_) in [(mP, x1, mK, y1, "Prioritas 1"), (mP, x1, y0, mK, "Prioritas 2"), (x0, mP, mK, y1, "Prioritas 3"), (x0, mP, y0, mK, "Prioritas 4")]:
            f.add_shape(type="rect", x0=px0, x1=px1, y0=py0, y1=py1, fillcolor=WARNA_PRI[pr_], opacity=.07, line_width=0, layer="below")
            f.add_annotation(x=px1 if px0 == mP else px0, y=py1 if py0 == mK else py0, text=pr_, showarrow=False,
                             xanchor="right" if px0 == mP else "left", yanchor="top" if py0 == mK else "bottom",
                             font=dict(family=DISPLAY, size=13, color=WARNA_PRI[pr_] if pr_ != "Prioritas 4" else MUTED), xshift=-8 if px0 == mP else 8,
                             yshift=-6 if py0 == mK else 6)
        uk = 26 + 44 * np.sqrt(prio["Jumlah nasabah"] / prio["Jumlah nasabah"].max())
        if simulasi:
            f.add_trace(go.Scatter(x=prio_dasar["Skor P"], y=prio_dasar["Skor K"], mode="markers", name="Posisi hasil penelitian (bobot setara)",
                                   marker=dict(symbol="circle-open", size=uk, color=MUTED, line=dict(width=1.5, dash="dot")), hoverinfo="skip"))
        for i in prio.index:
            p_ = prio.loc[i, "Prioritas"]
            f.add_trace(go.Scatter(x=[prio.loc[i, "Skor P"]], y=[prio.loc[i, "Skor K"]], mode="markers+text", name=f"{nm(i)} ({p_})",
                                   text=[nm(i)], textposition="top center", textfont=dict(family=DISPLAY, size=13, color=INK),
                                   customdata=[[i, prio.loc[i, "Jumlah nasabah"]]],
                                   marker=dict(size=uk[i], color=WARNA_ID[i], opacity=.95,
                                               line=dict(width=5 if i == s_sel else 2, color=INK if i == s_sel else "#fff")),
                                   hovertemplate="<b>%{text}</b><br>Skor P %{x:.3f}, skor K %{y:.3f}<br>%{customdata[1]:,} nasabah<extra>" + p_ + "</extra>"))
        f.add_vline(x=mP, line_dash="dot", line_color=MUTED, annotation_text="batas P (median)", annotation_position="bottom right", annotation_font_size=11)
        f.add_hline(y=mK, line_dash="dot", line_color=MUTED, annotation_text="batas K (median)", annotation_position="bottom left", annotation_font_size=11)
        f.update_xaxes(range=[x0, x1], showgrid=False); f.update_yaxes(range=[y0, y1], showgrid=False)
        f.update_layout(title="Posisi segmen pada matriks prioritas", height=560, showlegend=True,
                        legend=dict(orientation="h", y=-0.17, yanchor="top"), margin=dict(b=80),
                        xaxis_title="Skor potensi bisnis (P)", yaxis_title="Skor kebutuhan keterlibatan (K)")
        tangkap_klik(card_chart(f, key="mat", select=True))
        cara("setiap gelembung adalah satu segmen; ukurannya menunjukkan jumlah nasabah. Garis putus-putus adalah batas tinggi dan rendah (median), "
             "yang membagi grafik menjadi empat kotak prioritas. Klik gelembung untuk melihat rinciannya di kartu segmen."
             + (" Lingkaran abu-abu putus-putus adalah posisi hasil penelitian sebelum bobot diubah." if simulasi else ""))
    with b:
        s = pilih_segmen("seg_prio"); pr = prio.loc[s, "Prioritas"]
        st.markdown(f"""<div class="persona" style="--c:{WARNA_ID[s]};--p:{WARNA_PRI[pr]};height:auto"><div class="band">{stamp(pr)}<h2>{esc(nm(s))}</h2>
          <div class="size">{ribu(prio.loc[s, 'Jumlah nasabah'])} nasabah. Skor P {des(prio.loc[s, 'Skor P'], 3)}, skor K {des(prio.loc[s, 'Skor K'], 3)}</div></div>
          <div class="body" style="padding-top:.2rem"><div class="act">{esc(prio.loc[s, 'Arah pendekatan layanan'])}</div></div></div>""", unsafe_allow_html=True)
        st.write("")
        kontrib = pd.DataFrame({"Kriteria": [KP[c] for c in KP] + [KK[c] for c in KK],
                                "Dimensi": ["Potensi bisnis"] * 3 + ["Kebutuhan keterlibatan"] * 3,
                                "Kontribusi": [rP.loc[s, c] * wP[c] / sum(wP.values()) for c in KP] + [rK.loc[s, c] * wK[c] / sum(wK.values()) for c in KK]})
        f = px.bar(kontrib, x="Kontribusi", y="Kriteria", color="Dimensi", orientation="h", text_auto=".3f",
                   color_discrete_map={"Potensi bisnis": BLUE, "Kebutuhan keterlibatan": GOLD}, title="Dari mana skor segmen ini berasal")
        card_chart(f.update_traces(textfont_size=11).update_layout(height=320, yaxis_title="", xaxis_title="", bargap=.3,
                                                                   legend=dict(orientation="h", y=-0.15, yanchor="top", title_text=""), margin=dict(b=50)), key="kontrib")
        cara("batang biru dijumlahkan menjadi skor P, batang kuning menjadi skor K. Batang terpanjang adalah kriteria yang paling menaikkan skor segmen ini.")

    bagian("Ringkasan prioritas")
    tb = prio.sort_values("Prioritas")[["Segmen", "Prioritas", "Skor P", "Skor K", "Jumlah nasabah", "Arah pendekatan layanan"]]
    st.dataframe(tb, hide_index=True, width="stretch", column_config={
        "Skor P": st.column_config.ProgressColumn("Skor P", min_value=0, max_value=1, format="%.3f"),
        "Skor K": st.column_config.ProgressColumn("Skor K", min_value=0, max_value=1, format="%.3f"),
        "Jumlah nasabah": st.column_config.NumberColumn(format="%d"),
        "Arah pendekatan layanan": st.column_config.TextColumn(width="large")})
    cara("tabel ini merangkum prioritas setiap segmen. Batang pada kolom skor menunjukkan besarnya skor dari 0 sampai 1.")
    with st.expander("Lihat angka perhitungan SAW (nilai kriteria dan nilai ternormalisasi)", icon=":material/calculate:"):
        kr = D["krit"].copy(); kr.index = [nm(x) for x in kr.index]
        st.dataframe(kr.rename(columns=LABEL_VAR).style.format(precision=3, thousands="."), width="stretch")
        x, y = st.columns(2); rp_, rk_ = rP.copy(), rK.copy(); rp_.index = rk_.index = kr.index
        x.markdown("Ternormalisasi, potensi bisnis"); x.dataframe(rp_.rename(columns=LABEL_VAR).style.format(precision=3), width="stretch")
        y.markdown("Ternormalisasi, kebutuhan keterlibatan"); y.dataframe(rk_.rename(columns=LABEL_VAR).style.format(precision=3), width="stretch")

    bagian("Rincian nasabah per prioritas", "Saring daftar lalu unduh untuk tindak lanjut di outlet.")
    a, b, c = st.columns([1.3, 1.2, 1])
    opsi = [p for p in WARNA_PRI if p in set(df["PRIORITAS"])]
    pil_p = a.pills("Prioritas", opsi, selection_mode="multi", default=opsi[:1])
    pil_o = b.multiselect("Outlet", sorted(df["NAMA_OUTLET"].unique()), placeholder="Semua outlet")
    hp = c.segmented_control("Nomor HP", ["Semua", "Tercatat", "Belum tercatat"], default="Semua")
    q = df[df["PRIORITAS"].isin(pil_p or opsi)]
    if pil_o: q = q[q["NAMA_OUTLET"].isin(pil_o)]
    if hp and hp != "Semua": q = q[q["PUNYA_NO_HP"] == (1 if hp == "Tercatat" else 0)]
    kol = ["ID_NASABAH", "NAMA_SEGMEN", "PRIORITAS", "NAMA_OUTLET", "USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT",
           "FREKUENSI_TRANSAKSI", "PUNYA_NO_HP", "KELOMPOK_MITRA", "PRODUCT_CODE"]
    x, y = st.columns([3, 1], vertical_alignment="center")
    x.markdown(f'<span style="font-family:{DISPLAY};font-size:1.5rem;font-weight:700">{ribu(len(q))}</span> '
               f'<span class="note">nasabah sesuai saringan</span>', unsafe_allow_html=True)
    y.download_button("Unduh daftar (CSV)", q[kol].to_csv(index=False).encode(), "daftar_prioritas.csv", "text/csv",
                      icon=":material/download:", width="stretch", type="primary")
    st.dataframe(q[kol].round(1), hide_index=True, width="stretch", height=360, column_config={
        "ID_NASABAH": "ID nasabah", "NAMA_SEGMEN": "Segmen", "PRIORITAS": "Prioritas", "NAMA_OUTLET": "Outlet",
        "USIA": st.column_config.NumberColumn("Usia", format="%.0f th"),
        "SALDO_MENGENDAP": st.column_config.NumberColumn("Saldo", format="Rp%d"),
        "RATA_MUTASI_KREDIT": st.column_config.NumberColumn("Dana masuk/bln", format="Rp%d"),
        "FREKUENSI_TRANSAKSI": st.column_config.NumberColumn("Transaksi/bln"),
        "PUNYA_NO_HP": st.column_config.CheckboxColumn("No. HP"), "KELOMPOK_MITRA": "Mitra", "PRODUCT_CODE": "Produk"})
    st.caption("ID nasabah adalah kode samaran. Pencocokan ke CIF asli dilakukan petugas berwenang dengan file kunci yang tidak dimuat di dashboard.")
    footer()

def simulasi_penempatan():
    kepala("Simulasi penempatan", "Ubah nilai profil untuk melihat segmen yang dikenali Random Forest beserta kategori prioritasnya. "
           "Hasil diperbarui setiap kali nilai diubah.")
    peringatan_simulasi("simulasi")
    mdl = model(); pk = meta["pilihan_kat"]
    tab1, tab2 = st.tabs([":material/person: Satu profil", ":material/upload_file: Banyak profil (unggah file)"])
    with tab1:
        a, b = st.columns([1, 1.15], gap="large")
        with a, st.container(border=True, key="card_form"):
            st.markdown("#### Profil nasabah")
            usia = st.slider("Usia (tahun)", 18, 100, 62)
            saldo = st.select_slider("Saldo mengendap", options=[5e4, 1e5, 2e5, 3e5, 5e5, 1e6, 2e6, 5e6, 1e7, 2e7, 5e7], value=3e5, format_func=rp)
            mut = st.slider("Dana masuk per bulan (juta Rp)", 1.5, 6.5, 2.8, 0.1, format="%.1f")
            x1, x2 = st.columns(2)
            lama = x1.slider("Lama menjadi nasabah (th)", 1, 40, 10)
            frek = x2.slider("Transaksi per bulan", 1, 15, 5)
            x1, x2 = st.columns(2)
            rek = x1.number_input("Jumlah rekening", 1, 10, 1)
            hpv = x2.segmented_control("Nomor HP tercatat", ["Ya", "Tidak"], default="Ya")
            with st.expander("Atribut kategorikal"):
                isi = {k: st.selectbox(LABEL_VAR.get(k, k), v, index=v.index(df[k].mode()[0]) if df[k].mode()[0] in v else 0) for k, v in pk.items()}
        x = pd.DataFrame([{"USIA": usia, "SALDO_MENGENDAP": saldo, "RATA_MUTASI_KREDIT": mut * 1e6, "LAMA_NASABAH": lama,
                           "FREKUENSI_TRANSAKSI": frek, "RASIO_SALDO_MUTASI": saldo / (mut * 1e6), "JUMLAH_REKENING": rek,
                           "PUNYA_NO_HP": int((hpv or "Ya") == "Ya"), **isi}])[meta["fitur_num"] + meta["fitur_kat"]]
        s = int(mdl.predict(x)[0]); pr = mdl.predict_proba(x)[0]; p_ = prio.loc[s, "Prioritas"]
        with b:
            st.markdown(f"""<div class="result" style="--c:{WARNA_ID[s]};--t:#fff;--v:{pr.max() * 100:.0f}"><div class="top"><div>
                <div class="lb">Profil ini paling mirip dengan</div><div class="big">{esc(nm(s))}</div>{stamp(p_)}</div>
                <div class="conf"><div><b>{des(pr.max() * 100, 0)}%</b><small>keyakinan</small></div></div></div>
                <p>{esc(prio.loc[s, 'Arah pendekatan layanan'])}</p></div>""", unsafe_allow_html=True)
            st.write("")
            # posisi masukan dibanding rata-rata tiap segmen pada skala 0-1 antarsegmen
            vv = ["USIA", "SALDO_MENGENDAP", "RATA_MUTASI_KREDIT", "LAMA_NASABAH", "FREKUENSI_TRANSAKSI"]
            tr = lambda v, a_: np.log(a_) if v == "SALDO_MENGENDAP" else a_
            nilai = {"USIA": usia, "SALDO_MENGENDAP": saldo, "RATA_MUTASI_KREDIT": mut * 1e6, "LAMA_NASABAH": lama, "FREKUENSI_TRANSAKSI": frek}
            f = go.Figure()
            for i_, v in enumerate(vv):
                col = tr(v, profil[v]); lo, hi = col.min(), col.max(); sp = (hi - lo) or 1
                f.add_shape(type="line", x0=0, x1=1, y0=i_, y1=i_, line=dict(color="#E3E9F2", width=8), layer="below")
                for t in SEGS:
                    f.add_trace(go.Scatter(x=[(col[t] - lo) / sp], y=[i_], mode="markers", showlegend=i_ == 0, name=nm(t), legendgroup=str(t),
                                           marker=dict(size=13 if t == s else 10, color=WARNA_ID[t], opacity=1 if t == s else .5,
                                                       line=dict(color="#fff", width=1.5)),
                                           hovertemplate=f"{nm(t)}: rata-rata {LABEL_VAR[v].lower()}<extra></extra>"))
                xv = float(np.clip((tr(v, nilai[v]) - lo) / sp, -0.12, 1.12))
                f.add_trace(go.Scatter(x=[xv], y=[i_], mode="markers", name="Profil masukan", showlegend=i_ == 0, legendgroup="in",
                                       marker=dict(symbol="diamond", size=17, color=INK, line=dict(color=GOLD, width=2.5)),
                                       hovertemplate=f"Profil masukan: {LABEL_VAR[v].lower()}<extra></extra>"))
            f.update_yaxes(tickvals=list(range(len(vv))), ticktext=[LABEL_VAR[v] for v in vv], autorange="reversed", showgrid=False, zeroline=False)
            f.update_xaxes(range=[-0.18, 1.18], tickvals=[0, 1], ticktext=["terendah antarsegmen", "tertinggi"], showgrid=False, zeroline=False)
            card_chart(f.update_layout(title="Posisi profil masukan terhadap rata-rata tiap segmen", height=380, margin=dict(b=70),
                                       legend=dict(orientation="h", y=-0.2, yanchor="top")), key="posisi")
            cara("titik berwarna adalah rata-rata tiap segmen, belah ketupat hitam adalah profil yang kamu isi. Makin dekat belah ketupat ke titik "
                 "suatu segmen, makin mirip profil itu dengan segmen tersebut.")
            f = go.Figure(go.Bar(x=pr, y=[nm(k) for k in mdl.classes_], orientation="h", marker_color=[WARNA_ID[int(k)] for k in mdl.classes_],
                                 marker_opacity=[1 if int(k) == s else .45 for k in mdl.classes_],
                                 text=[f"{v * 100:.0f}%" for v in pr], textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
            card_chart(f.update_layout(title="Seberapa yakin model untuk tiap segmen", height=max(220, 110 + 34 * len(SEGS)), bargap=.35,
                                       xaxis=dict(range=[0, 1.12], tickformat=".0%"), yaxis=dict(autorange="reversed")), key="proba")
            cara("persentase adalah bagian pohon Random Forest yang memilih tiap segmen. Totalnya 100%. Segmen dengan persentase terbesar menjadi hasil tebakan.")
            st.caption("Simulasi ini menunjukkan cara segmen dikenali dari profil nasabah. Penempatan nasabah dan tindak lanjutnya tetap menjadi keputusan bank.")
    with tab2:
        st.markdown("Unggah file CSV atau XLSX dengan kolom: `" + "`, `".join(meta["fitur_num"] + meta["fitur_kat"]) +
                    "`. Kolom `RASIO_SALDO_MUTASI` boleh dikosongkan karena dihitung otomatis.")
        up = st.file_uploader("File profil nasabah", type=["csv", "xlsx"])
        if up:
            bb = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
            if "RASIO_SALDO_MUTASI" not in bb or bb["RASIO_SALDO_MUTASI"].isna().any():
                bb["RASIO_SALDO_MUTASI"] = bb["SALDO_MENGENDAP"] / bb["RATA_MUTASI_KREDIT"]
            kurang = [k for k in meta["fitur_num"] + meta["fitur_kat"] if k not in bb]
            if kurang: st.error(f"Kolom berikut belum ada di file: {', '.join(kurang)}. Tambahkan kolom tersebut lalu unggah ulang.")
            else:
                bb["SEGMEN"] = mdl.predict(bb[meta["fitur_num"] + meta["fitur_kat"]])
                bb["NAMA_SEGMEN"] = bb["SEGMEN"].map(nm); bb["PRIORITAS"] = bb["SEGMEN"].map(prio["Prioritas"])
                rk = bb["NAMA_SEGMEN"].value_counts().reindex(URUT_SEG).dropna()
                st.markdown(" ".join(f'<span class="chip" style="--s:{WARNA_SEG[k]}">{esc(k)} <span>{ribu(v)}</span></span>' for k, v in rk.items()),
                            unsafe_allow_html=True)
                st.dataframe(bb, width="stretch")
                st.download_button("Unduh hasil (CSV)", bb.to_csv(index=False).encode(), "hasil_simulasi.csv", "text/csv", icon=":material/download:")
    footer()

HAL = {"ringkasan": st.Page(ringkasan, title="Ringkasan", icon=":material/space_dashboard:", default=True),
       "profil": st.Page(profil_segmen, title="Profil segmen", icon=":material/groups:", url_path="profil"),
       "variabel": st.Page(variabel_penentu, title="Variabel penentu", icon=":material/account_tree:", url_path="variabel"),
       "prioritas": st.Page(prioritas, title="Prioritas layanan", icon=":material/flag:", url_path="prioritas"),
       "simulasi": st.Page(simulasi_penempatan, title="Simulasi penempatan", icon=":material/science:", url_path="simulasi")}
pg = st.navigation(list(HAL.values()), position="top")
pg.run()
