import os, re, json, math, random
from collections import Counter
from datetime import datetime, timedelta
import numpy as np
import streamlit as st

st.set_page_config(page_title="NeuralCore 10X", page_icon="⚡", layout="centered")
st.markdown("""<style>
.stApp, [data-testid="stHeader"] {background-color: #f8fafc !important; color: #0f172a !important;}
label, p, span, div[data-testid="stMarkdownContainer"] {color: #1e293b !important;}
button[data-baseweb="tab"] {background-color: #e2e8f0 !important; border-radius: 8px 8px 0 0 !important; margin-right: 4px !important; padding: 6px 12px !important;}
button[data-baseweb="tab"] p {color: #475569 !important; font-weight: 600 !important;}
button[data-baseweb="tab"][aria-selected="true"] {background-color: #ffffff !important; border-top: 3px solid #0284c7 !important;}
button[data-baseweb="tab"][aria-selected="true"] p {color: #0284c7 !important; font-weight: 700 !important;}
div[data-testid="stButton"] button {width: 100%; border-radius: 8px; font-weight: 700; box-shadow: 0 1px 3px rgba(0,0,0,0.1);}
div[data-baseweb="select"] > div, input, textarea {background-color: #ffffff !important; color: #0f172a !important; border: 1px solid #cbd5e1 !important; border-radius: 8px !important;}
div[data-testid="stAlert"] p {color: #065f46 !important; font-weight: 600 !important;}
</style>""", unsafe_allow_html=True)

DATA_DIR = "data_ls"
os.makedirs(DATA_DIR, exist_ok=True)
W_FILE = os.path.join(DATA_DIR, "EVOLVED_WEIGHTS.json")

@st.cache_data
def load_history():
    d645, d655 = {}, {}
    for root, _, files in os.walk(DATA_DIR):
        for fn in files:
            if fn.endswith((".txt", ".json")) and not fn.startswith(("F3_4DA", "EVOLVED", "LAST_SESSION")):
                try:
                    txt = open(os.path.join(root, fn), "r", encoding="utf-8", errors="ignore").read()
                    if "LICH_SU_BO_SUNG" in fn:
                        for ln in txt.splitlines():
                            m_id = re.search(r"id\W+(\d+)", ln)
                            m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", ln)
                            idx_r = ln.find("result")
                            if m_id and m_dt and idx_r != -1:
                                k, dt = int(m_id.group(1)), m_dt.group(1)
                                nums = [int(x) for x in re.findall(r"\d+", ln[idx_r:idx_r+38])]
                                if len(nums) == 6: d645[k] = {"id": k, "date": dt, "main": sorted(nums)}
                                elif len(nums) >= 7: d655[k] = {"id": k, "date": dt, "main": sorted(nums[:6]), "bonus": nums[6]}
                    else:
                        for part in txt.split("id")[1:]:
                            m_id = re.search(r"(\d+)", part[:15])
                            m_dt = re.search(r"(\d{4}-\d{2}-\d{2})", part[:80])
                            idx_r = part.find("result")
                            if m_id and m_dt and idx_r != -1:
                                k, dt = int(m_id.group(1)), m_dt.group(1)
                                nums = [int(x) for x in re.findall(r"\d+", part[idx_r:idx_r+38])]
                                if len(nums) == 6: d645[k] = {"id": k, "date": dt, "main": sorted(nums)}
                                elif len(nums) >= 7: d655[k] = {"id": k, "date": dt, "main": sorted(nums[:6]), "bonus": nums[6]}
                except Exception: pass
    for k, dt, m in [(1601,"2026-12-13",[15,29,33,37,42,43]),(1602,"2026-12-16",[7,14,20,33,37,38]),(1603,"2026-12-18",[2,10,25,29,41,44]),(1604,"2026-12-20",[8,13,16,33,36,43]),(1605,"2026-12-23",[1,22,23,36,39,41]),(1606,"2026-12-25",[8,14,17,24,27,39])]:
        if k not in d645: d645[k] = {"id": k, "date": dt, "main": sorted(m)}
    for k, dt, m, b in [(1436,"2026-12-12",[3,17,39,41,42,43],49),(1437,"2026-12-15",[4,7,12,20,34,40],39),(1438,"2026-12-17",[14,23,39,44,53,55],24),(1439,"2026-12-19",[2,6,9,10,27,51],14),(1440,"2026-12-22",[5,18,19,21,44,45],34),(1441,"2026-12-24",[4,7,14,19,21,45],18),(1442,"2026-12-26",[7,20,21,44,45,51],46)]:
        if k not in d655: d655[k] = {"id": k, "date": dt, "main": sorted(m), "bonus": b}
    return [d645[k] for k in sorted(d645) if len(d645[k]["main"]) == 6], [d655[k] for k in sorted(d655) if len(d655[k]["main"]) == 6]

def mc_norm(sr, sd):
    rg = np.random.default_rng(sd)
    sa = {x: (0.0 if r <= 0 else float((v := np.maximum(0.0, rg.normal(r, 0.035*r, 13400))).mean() - 0.15*v.std(ddof=1))) for x, r in sr.items()}
    lo, hi = min(sa.values()), max(sa.values())
    return {x: round(100.0 * (sa[x] - lo) / max(1e-9, hi - lo), 2) for x in sa}

def build_ctx(is_55, arr_full, arr_other):
    N = 55 if is_55 else 45
    gz = lambda x: (1 if x <= 18 else (2 if x <= 37 else 3)) if is_55 else (1 if x <= 15 else (2 if x <= 30 else 3))
    cur = arr_full[-1]
    p_main, b_cur = cur["main"], (cur.get("bonus", 0) if is_55 else 0)
    p_cur = p_main + ([b_cur] if is_55 and b_cur > 0 else [])
    p_other = [n for n in (arr_other[-1]["main"] + ([arr_other[-1].get("bonus", 0)] if not is_55 else [])) if 1 <= n <= N]
    lag = {x: next((i for i, d in enumerate(reversed(arr_full)) if x in d["main"] or (is_55 and x == d.get("bonus"))), len(arr_full)) for x in range(1, N + 1)}
    f5 = Counter(n for d in arr_full[-5:] for n in d["main"])
    f10 = Counter(n for d in arr_full[-10:] for n in d["main"])
    f9y = Counter(n for d in arr_full for n in d["main"])
    cyc = next((k for k in range(1, len(arr_full) + 1) if len(set(n for d in arr_full[-k:] for n in (d["main"] + ([d.get("bonus")] if is_55 else [])))) >= N), len(arr_full))
    prev_c = arr_full[-(cyc - 1):] if cyc > 1 else []
    crem = sorted([x for x in range(1, N + 1) if x not in set(n for d in prev_c for n in (d["main"] + ([d.get("bonus")] if is_55 else [])))])
    cov = round((N - len(crem)) / N * 100, 1)
    arr_20c = arr_full[-min(len(arr_full), 20 * (35 if is_55 else 29)):]
    f20c = Counter(n for d in arr_20c for n in d["main"])
    K9, K20 = max(1, len(arr_full)), max(1, len(arr_20c))
    Px = {x: 0.70*(f9y[x]/K9) + 0.30*(f20c[x]/K20) for x in range(1, N + 1)}
    p9, p20 = Counter(), Counter()
    for d in arr_full:
        for i in range(6):
            for j in range(i+1, 6): p9[(d["main"][i], d["main"][j])] += 1
    for d in arr_20c:
        for i in range(6):
            for j in range(i+1, 6): p20[(d["main"][i], d["main"][j])] += 1
    lift = lambda x, y: (0.70*(p9[(min(x,y),max(x,y))]/K9) + 0.30*(p20[(min(x,y),max(x,y))]/K20)) / max(1e-9, Px[x]*Px[y])
    zc = Counter(gz(n) for d in arr_full[-3:] for n in d["main"])
    comp = {z for z in (1, 2, 3) if zc[z] / 18.0 < 0.22}
    sm = sorted(p_main)
    gap2 = {sm[i] + 1 for i in range(len(sm) - 1) if sm[i + 1] - sm[i] == 2}
    ap = {k + 1 for k in (p_cur if is_55 else p_main) if k + 1 <= N}
    am = {k - 1 for k in (p_cur if is_55 else p_main) if k - 1 >= 1}
    t1_prev = set(arr_full[-2]["main"]) if len(arr_full) >= 2 else set()
    echo_pool = sorted([x for x in t1_prev if x not in p_main], key=lambda x: -(f10[x]*2 + (3 if gz(x) in comp else 0)))
    is_def = (cov >= 80.0 or sum(1 for n in p_main if f5[n] >= 2) >= 3)
    kb_v9 = ("KB-05 [Khoa Vong]" if cov >= 80.0 else ("KB-04 [Vung Nen]" if comp else "KB-02 [Day Bien]")) if is_def else "KB-01 [Can Bang]"
    return locals()
def _raw_sc(ctx, md):
    all_w = json.load(open(W_FILE, encoding="utf-8")) if os.path.exists(W_FILE) else {}
    ew = all_w.get("655" if ctx["is_55"] else "645", {}).get(md, {})
    gw = lambda k: ew.get(k, 1.0)
    N, is_55, gz = ctx["N"], ctx["is_55"], ctx["gz"]
    lag, f5, f10, p_main, p_cur, p_other, b_cur = ctx["lag"], ctx["f5"], ctx["f10"], ctx["p_main"], ctx["p_cur"], ctx["p_other"], ctx["b_cur"]
    ap, am, gap2, comp, crem, cov = ctx["ap"], ctx["am"], ctx["gap2"], ctx["comp"], ctx["crem"], ctx["cov"]
    n_lda = 2 if (md == "V10" or is_55) else 3
    lda = set(sorted(p_other, key=lambda x: -(f10[x]*5 + (10 if gz(x) in comp else 0) + (8 if x == b_cur else 0)))[:n_lda])
    sr = {}
    for x in range(1, N + 1):
        p1 = ((15.0 if f5[x] >= 2 else (0.0 if (md == "V10" and is_55 and x != b_cur) else (6.0 if is_55 else 7.0))) if x in p_cur else 0.0) * gw("PP1")
        p5 = ((15.0 if is_55 else 16.0) if f10[x] >= 3 else ((7.5 if is_55 else 12.0) if f10[x] == 2 else 0.0)) * gw("PP5")
        p2a = (15.5 if x in ap else ((6.5 if is_55 else 7.5) if x in am else 0.0)) * gw("PP2")
        p2g = (((18.5 if is_55 else 17.5) if gz(x) in comp else 14.5) if x in gap2 else 0.0) * gw("PP2")
        p4 = (11.0 if (any(abs(x-y)==1 for y in p_main) and (md != "V10" or f10[x] >= 2 or (5 <= lag[x] <= 15))) else 0.0) * gw("PP4")
        p3 = ((13.0 if is_55 else 18.5) if x in lda else ((10.5 if is_55 else 14.5) if any(x==y+1 for y in lda) else ((5.5 if is_55 else 6.5) if any(x==y-1 for y in lda) else 0.0))) * gw("PP3")
        p6 = (((11.5 if is_55 else 12.5) if ((N+1-x) in p_main and sum(1 for k in p_cur if k <= N//2) >= (5 if is_55 else 4)) else (0.0 if md == "V10" else 5.0)) if (N+1-x) in p_main else 0.0) * gw("PP6")
        p7 = (((11.0 if is_55 else 8.5) if gz(x) in comp else (5.0 if is_55 else 4.5)) if (5 <= lag[x] <= (18 if is_55 else 15)) else 0.0) * gw("PP7")
        p8 = ((11.0 if (cov >= 80.0 and x in crem[:2]) else (5.0 if x in crem else 0.0)) if md in ("V8","V9") else (10.0 if (cov >= 80.0 and x in crem[:2]) else 0.0)) * gw("PP8")
        sc = max(p1, p5) + max(p2a, p4) + p2g + p3 + p6 + p7 + p8
        if sum(1 for g in (max(p1,p5,p3), max(p2a,p4,p2g,p6), p7, p8) if g > 0) >= 2: sc += 6.5
        if md == "V8" and sum(1 for g in (p1, p2a, p2g, p3, p4, p5, p6, p7, p8) if g > 0) >= 3: sc += 10.0
        if md == "V10" and max(p1, p5, p2a, p2g, p3, p8) >= 12.0: sc += 8.0
        if md == "V9" and max(p1,p5,p3) > 0 and max(p2a, p4, p2g) > 0: sc *= 1.05
        sr[x] = sc
    return sr

def _roll_5k(ctx, md):
    af, ao, N, is_55 = ctx["arr_full"], ctx["arr_other"], ctx["N"], ctx["is_55"]
    tsz = 21 if is_55 else 18
    streak = Counter()
    for k in range(max(5, len(af)-5), len(af)):
        sub_o = [d for d in ao if d["date"] <= af[k]["date"]]
        if not sub_o: continue
        c_k = build_ctx(is_55, af[:k], sub_o)
        s_k = _raw_sc(c_k, md)
        for x in range(1, N + 1):
            if streak[x] == 1: s_k[x] += 10.0
            elif streak[x] == 2: s_k[x] += 5.5
            elif streak[x] >= 3: s_k[x] -= 14.0
        bsk_k = set(sorted(range(1, N + 1), key=lambda x: (-s_k[x], -c_k["lag"][x]))[:tsz])
        win_k = set(af[k]["main"] + ([af[k].get("bonus", 0)] if is_55 else []))
        for x in range(1, N + 1):
            if x in win_k: streak[x] = 0
            elif x in bsk_k: streak[x] += 1
            elif streak[x] > 0: streak[x] += 1
    return streak

def score_and_basket(ctx, md):
    N, is_55, gz = ctx["N"], ctx["is_55"], ctx["gz"]
    lag, f5, f10, f9y, f20c = ctx["lag"], ctx["f5"], ctx["f10"], ctx["f9y"], ctx["f20c"]
    p_main, p_other, crem, cov, lift = ctx["p_main"], ctx["p_other"], ctx["crem"], ctx["cov"], ctx["lift"]
    ap, am, gap2, comp = ctx["ap"], ctx["am"], ctx["gap2"], ctx["comp"]
    if md == "V5":
        ew = (json.load(open(W_FILE, encoding="utf-8")) if os.path.exists(W_FILE) else {}).get("655" if is_55 else "645", {}).get("V5", {})
        gw = lambda k: ew.get(k, 1.0)
        g_avg = 9.17 if is_55 else 7.50
        sr = {}
        for x in range(1, N + 1):
            g = lag[x]
            w1 = ((40+30*(g/g_avg)) if g < g_avg else ((70+25*((g-g_avg)/(1.5*g_avg))) if g <= 2.5*g_avg else (95+min(5.0,(g-2.5*g_avg)*0.5)))) * gw("PP7")
            if 12 <= g <= 25 and (x in ap or x in am or x in p_other): w1 += 15.0
            w2 = ((22.0255 if x in ap else 0) + (22.0 if x in am else 0) + (65.0 if x in gap2 else 0)) * gw("PP2") + (28.0 if (N+1-x) in p_main else 0) * gw("PP6")
            w3 = (24.0 if gz(x) in comp else 0) + (15.0 if f10[x] >= 2 else 0) * gw("PP5")
            w4 = (20.0 if (x in p_other or any(abs(x-y)==1 for y in p_other)) else 0.0) * gw("PP3")
            sr[x] = 0.28*w1 + 0.30*w2 + 0.24*w3 + 0.18*w4
        smas = mc_norm(sr, 500 + N)
        top2_b = [n for n in p_main if f5[n] >= 2 or n in p_other][:2]
        for x in range(1, N + 1):
            if cov >= 80.0 and x in crem[:2]: smas[x] = max(smas[x], 85.0)
            elif x in top2_b: smas[x] = max(smas[x], 88.0)
        rk = sorted(range(1, N + 1), key=lambda x: (-smas[x], -lag[x], -f20c[x]))
        tsz, q = (21, 7) if is_55 else (18, 6)
        bsk = [x for z in (1, 2, 3) for x in [n for n in rk if gz(n) == z][:q]]
        bsk = sorted((bsk + [x for x in rk if x not in bsk])[:tsz], key=lambda x: -smas[x])
        anc, used = [], set()
        for i in range(len(bsk)):
            for j in range(i+1, len(bsk)):
                if bsk[i] not in used and bsk[j] not in used and lift(bsk[i], bsk[j]) > 1.25:
                    anc.append((bsk[i], bsk[j])); used.update([bsk[i], bsk[j]])
                    if len(anc) == 3: break
            if len(anc) == 3: break
        while len(anc) < 3:
            rb = [x for x in bsk if x not in used]
            if len(rb) < 2: break
            anc.append((rb[0], rb[1])); used.update([rb[0], rb[1]])
        return smas, bsk, anc
    sr_base = _raw_sc(ctx, md)
    sr = dict(sr_base)
    st5 = _roll_5k(ctx, md) if md in ("V8", "V9") else Counter()
    for x in range(1, N + 1):
        if md in ("V8", "V9"):
            w_m = 1.0 if md == "V9" else 0.75
            if st5[x] == 1: sr[x] += (13.5 if sr_base[x] >= 12.0 else 9.5) * w_m
            elif st5[x] == 2: sr[x] += 6.5 * w_m
            elif st5[x] == 3: sr[x] -= 12.0
            elif st5[x] >= 4: sr[x] -= 20.0
        else:
            if x not in p_main and x in ctx["echo_pool"][:2]: sr[x] += 5.0
        sr[x] = max(0.0, sr[x])
    smas = mc_norm(sr, (800 if md=="V8" else (900 if md=="V9" else 1000)) + N)
    top5_n = sorted(range(1, N + 1), key=lambda x: -smas[x])[:5]
    for x in range(1, N + 1):
        if any(lift(x, t3x) > 1.25 for t3x in top5_n[:3] if x != t3x): sr[x] += 5.0
        if any(abs(x - t5x) == 1 for t5x in top5_n if x != t5x): sr[x] += 6.5
    smas = mc_norm(sr, (805 if md=="V8" else (905 if md=="V9" else 1005)) + N)
    if is_55 and md in ("V8", "V9"):
        p_src = set(ctx["p_cur"]) | set(p_other)
        dec_c = Counter(n // 10 for d in ctx["arr_full"][-2:] for n in d["main"])
        empty_d = {d for d in range(N // 10 + 1) if dec_c[d] == 0}
        for x in range(1, N + 1):
            if any(abs(x - y) == 10 for y in p_src) and 2 <= lag[x] <= 16: smas[x] += 8.5
            if (x // 10) in empty_d and 2 <= lag[x] <= 15: smas[x] += 11.0
    rk = sorted(range(1, N + 1), key=lambda x: (-smas[x], -lag[x], -f9y[x]))
    tsz = (18 if is_55 else 16) if md == "V10" else (21 if is_55 else 18)
    n_strong = sum(1 for x in rk if smas[x] >= 48.0)
    t1_cap = 11 if md == "V10" else max(12, min((tsz - 6) if is_55 else (tsz - 5), n_strong))
    bsk = rk[:t1_cap]
    for x in rk[t1_cap:]:
        if len(bsk) >= tsz: break
        is_sat = ((md in ("V8","V9") and st5[x] in (1, 2)) or (N+1-x) in p_main or any(abs(x-y)==2 for y in p_main) or gz(x) in comp)
        cap_d = 5 if (is_55 and smas[x] >= 38.0) else 4
        if is_sat and sum(1 for y in bsk if y//10 == x//10) < cap_d and sum(1 for y in bsk if y%10 == x%10) < 3: bsk.append(x)
    for x in rk[t1_cap:]:
        if len(bsk) >= tsz: break
        if x not in bsk and sum(1 for y in bsk if y%10 == x%10) < 3: bsk.append(x)
    for x in rk:
        if len(bsk) >= tsz: break
        if x not in bsk: bsk.append(x)
    g_lim = 4 if md == "V10" else 5
    gld = []
    for x in sorted(bsk, key=lambda c: -smas[c]):
        if len(gld) >= g_lim: break
        if sum(1 for y in gld if y//10 == x//10) < 2: gld.append(x)
    for x in sorted(bsk, key=lambda c: -smas[c]):
        if len(gld) >= g_lim: break
        if x not in gld: gld.append(x)
    rest = sorted([x for x in bsk if x not in gld], key=lambda c: -smas[c])
    ctx["t_split"] = (g_lim, t1_cap - g_lim, tsz - t1_cap)
    return smas, gld + rest, []
arr45, arr55 = load_history()
if "logs" not in st.session_state: st.session_state.logs = []
def add_log(txt):
    t = txt.strip()
    if t:
        st.session_state.logs = [x for x in st.session_state.logs if x != t] + [t]

st.success(f"🟢 HỆ THỐNG SẴN SÀNG | 6/45: {len(arr45)} kỳ (#{arr45[-1]['id']:05d}) | 6/55: {len(arr55)} kỳ (#{arr55[-1]['id']:05d})")
c1, c2, c3, c4 = st.columns(4)
sel = [m for m, c in zip(["V5", "V8", "V9", "V10"], [c1.checkbox("V5", True), c2.checkbox("V8", True), c3.checkbox("V9", True), c4.checkbox("V10", True)]) if c]

t1, t2, t3, t4 = st.tabs(["🎯 Dàn 6 Số", "📦 Vé Bao 7-11", "💾 Lưu KQ", "📊 Kiểm Toán F4"])
with t1:
    col1, col2 = st.columns(2)
    md_6 = col1.selectbox("Chọn đài", ["Auto", "6/55", "6/45"], key="d6")
    k_6 = col2.number_input("Số dãy/dự án", 1, 50, 10)
    if st.button("🚀 XUẤT DÀN 6 SỐ", type="primary"):
        is_55 = (md_6 == "6/55") if md_6 != "Auto" else (arr55[-1]["date"] < arr45[-1]["date"])
        ctx = build_ctx(is_55, arr55 if is_55 else arr45, arr45 if is_55 else arr55)
        tag = "655" if is_55 else "645"; s_min, s_max = (135, 205) if is_55 else (110, 165)
        out, used_g = [f"=== {'POWER 6/55' if is_55 else 'MEGA 6/45'} | KY #{ctx['cur']['id']+1:05d} | DAN {k_6} VE ==="], set()
        for p in sel:
            smas, bsk, _ = score_and_basket(ctx, p)
            rng_f, clean_tks = random.Random(999 + len(p) + ctx['cur']['id']), []
            while len(clean_tks) < k_6:
                cand = tuple(sorted(rng_f.sample(bsk, 6)))
                if s_min <= sum(cand) <= s_max and cand not in used_g:
                    clean_tks.append(cand); used_g.add(cand)
            sl = ["S " + " ".join(f"{n:02d}" for n in t) for t in clean_tks]
            sms = "*".join(f"{tag} K1 " + " ".join(sl[i:i+6]) for i in range(0, k_6, 6))
            out.append(f"\n[{p}] Ro Me: {' '.join(f'{x:02d}' for x in bsk)}\nSMS: {sms}")
            for i, t in enumerate(clean_tks, 1): out.append(f"Ve {i:02d}: {' '.join(f'{n:02d}' for n in t)} (sum={sum(t)})")
        add_log("\n".join(out))

with t2:
    b_cols = st.columns(5)
    bsel = [b for b, c in zip([7,8,9,10,11], [b_cols[i].checkbox(f"Bao {b}", b==7) for i, b in enumerate([7,8,9,10,11])]) if c]
    col1, col2 = st.columns(2)
    md_b = col1.selectbox("Chọn đài Bao", ["Auto", "6/55", "6/45"], key="db")
    k_b = col2.number_input("Số vé/loại", 1, 30, 8)
    if st.button("📦 XUẤT VÉ BAO", type="primary"):
        is_55 = (md_b == "6/55") if md_b != "Auto" else (arr55[-1]["date"] < arr45[-1]["date"])
        ctx = build_ctx(is_55, arr55 if is_55 else arr45, arr45 if is_55 else arr55)
        tag = "655" if is_55 else "645"
        out = [f"=== {'POWER 6/55' if is_55 else 'MEGA 6/45'} | KY #{ctx['cur']['id']+1:05d} | VE BAO ({k_b} TO/LOAI) ==="]
        for p in sel:
            smas, bsk, _ = score_and_basket(ctx, p)
            wts = [max(1.0, smas[x]) for x in bsk]
            out.append(f"\n[{p}] Ro Me: {' '.join(f'{x:02d}' for x in bsk)}")
            for b_sz in bsel:
                rng, b_list, seen_b = random.Random(b_sz*1000 + len(p)*37 + ctx['cur']['id']), [], set()
                while len(b_list) < k_b:
                    pk = []
                    while len(pk) < b_sz:
                        c = rng.choices(bsk, weights=wts, k=1)[0]
                        if c not in pk: pk.append(c)
                    tp = tuple(sorted(pk))
                    if tp not in seen_b: seen_b.add(tp); b_list.append(tp)
                sl = [f"B{b_sz} " + " ".join(f"{n:02d}" for n in t) for t in b_list]
                out.append(f"--- BAO {b_sz} ({p}) ---\nSMS: " + "*".join(f"{tag} K1 " + " ".join(sl[i:i+6]) for i in range(0, len(sl), 6)))
        add_log("\n".join(out))

with t3:
    kq_in = st.text_input("Nhập kết quả (6 số cho 6/45 hoặc 7 số cho 6/55):")
    dt_in = st.text_input("Ngày mở thưởng (YYYY-MM-DD):", datetime.now().strftime("%Y-%m-%d"))
    if st.button("💾 LƯU KẾT QUẢ"):
        nums = [int(x) for x in re.findall(r"\d+", kq_in)]
        if len(nums) in (6, 7):
            is_55 = (len(nums) == 7); tag = "655" if is_55 else "645"
            k_new = (arr55[-1]["id"] + 1) if is_55 else (arr45[-1]["id"] + 1)
            rec = {"date": dt_in, "id": f"{k_new:05d}", "result": " ".join(f"{n:02d}" for n in sorted(nums[:6])) + (f" + {nums[6]:02d}" if is_55 else "")}
            open(os.path.join(DATA_DIR, f"LICH_SU_BO_SUNG_{tag}.txt"), "a", encoding="utf-8").write(json.dumps(rec) + "\n")
            st.cache_data.clear()
            add_log(f"--> DA LUU {tag.upper()} KY #{k_new:05d}: {rec['result']}")
            st.rerun()

with t4:
    md_f4 = st.selectbox("Đài kiểm toán", ["Auto", "6/55", "6/45"], key="df4")
    if st.button("📊 KIỂM TOÁN KỲ MỚI NHẤT"):
        is_55 = (md_f4 == "6/55") if md_f4 != "Auto" else (arr55[-1]["date"] >= arr45[-1]["date"])
        af, ao = (arr55, arr45) if is_55 else (arr45, arr55)
        cd = af[-1]; ws = set(cd["main"])
        ctx = build_ctx(is_55, af[:-1], [d for d in ao if d["date"] <= cd["date"]])
        out = [f"=== KIEM TOAN F4: KY #{cd['id']:05d} ({cd['date']}) | KQ: {cd['main']} ==="]
        for p in sel:
            smas, bsk, _ = score_and_basket(ctx, p)
            hi = [x for x in bsk if x in ws]
            out.append(f"[{p}] Trung Ro: {len(hi)}/6 {hi} | Ro Me: {bsk}")
        add_log("\n".join(out))

st.divider()
col_c1, col_c2 = st.columns([3, 1])
col_c1.subheader("📋 BÁO CÁO TỔNG HỢP (1 CHẠM)")
if col_c2.button("🗑️ Xóa"): st.session_state.logs = []; st.rerun()
rep_txt = ("\n" + "-"*45 + "\n").join(st.session_state.logs) if st.session_state.logs else "Chưa có thao tác nào trong phiên này."
st.text_area("Kết quả xuất ra (bấm giữ chọn tất cả để copy):", rep_txt, height=220)
