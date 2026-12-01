import os, time, html, random, kagglehub
import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from collections import deque
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss, roc_auc_score
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier

st.set_page_config(page_title="CS2 Typer", layout="wide")

DATASET = "ektarr/counter-strike-pro-matches"
P1 = [f"team1_player{i}" for i in range(1, 6)]
P2 = [f"team2_player{i}" for i in range(1, 6)]
EMPTY = frozenset()


def to_set(row):
    return frozenset(str(x).strip().lower() for x in row if pd.notna(x))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ---------- DANE ----------
@st.cache_data(show_spinner="Wczytuję dane...")
def load():
    p = kagglehub.dataset_download(DATASET)
    cols = ["match_id", "datetime", "team1", "team2", "score1_match",
            "score2_match", "bestOf", "is_total"] + P1 + P2
    raw = pd.read_csv(os.path.join(p, "cs2_all_tiers_games.csv"), usecols=cols)
    raw["tot"] = raw["is_total"].astype(str).str.lower().isin(["true", "1", "1.0"])

    # składy z wierszy map (pierwszy wiersz meczu, w którym są gracze)
    maps = raw[~raw["tot"]].dropna(subset=[P1[0], P2[0]]).drop_duplicates("match_id")
    lineups = maps.set_index("match_id")[P1 + P2]

    # wiersze całego meczu + dołączone składy
    df = raw[raw["tot"]].drop_duplicates("match_id").drop(columns=P1 + P2)
    df = df.join(lineups, on="match_id")

    # tier z osobnych plików (tier1 ma priorytet)
    tmap = {}
    for t in (3, 2, 1):
        ids = pd.read_csv(os.path.join(p, f"cs2_tier{t}_games.csv"),
                          usecols=["match_id"])["match_id"].unique()
        tmap.update({i: t for i in ids})

    out = pd.DataFrame({
        "date": pd.to_datetime(df["datetime"], errors="coerce"),
        "t1": df["team1"].astype(str).str.strip(),
        "t2": df["team2"].astype(str).str.strip(),
        "l1": df[P1].apply(to_set, axis=1),
        "l2": df[P2].apply(to_set, axis=1),
        "bo": pd.to_numeric(df["bestOf"], errors="coerce").fillna(1),
        "tier": df["match_id"].map(tmap).fillna(0).astype(int),
        "s1": pd.to_numeric(df["score1_match"], errors="coerce"),
        "s2": pd.to_numeric(df["score2_match"], errors="coerce"),
    })
    out = out.dropna(subset=["date", "s1", "s2"])
    out = out[out.s1 != out.s2]
    out["y"] = (out.s1 > out.s2).astype(int)
    out = out.drop(columns=["s1", "s2"]).sort_values("date").reset_index(drop=True)

    # losowa zamiana stron (kolejność team1/team2 nie może nieść informacji)
    sw = pd.Series(np.random.default_rng(42).random(len(out)) < 0.5, index=out.index)
    t1, t2 = out.t1.copy(), out.t2.copy()
    l1, l2 = out.l1.copy(), out.l2.copy()
    out["t1"], out["t2"] = t1.where(~sw, t2), t2.where(~sw, t1)
    out["l1"], out["l2"] = l1.where(~sw, l2), l2.where(~sw, l1)
    out["y"] = out.y.where(~sw, 1 - out.y)
    return out


# ---------- CECHY (wyłącznie ze stanu sprzed meczu) ----------
def new_state():
    return {"elo": {}, "pelo": {}, "hist": {}, "h2h": {}, "games": {},
            "last": {}, "streak": {}}


def team_feats(t, lineup, s):
    prev = s["last"].get(t)
    known = bool(prev) and bool(lineup)
    overlap = len(prev & lineup) if known else 3          # 3 = neutralnie
    streak = (s["streak"].get(t, 0) + 1) if (known and overlap >= 4) else 0
    h = s["hist"].get(t)
    return overlap, streak, (float(np.mean(h)) if h else 0.5)


def player_rating(lineup, s):
    if not lineup:
        return 1500.0
    return float(np.mean([s["pelo"].get(x, 1500.0) for x in lineup]))


def features_for(a, b, la, lb, tier, bo, s):
    oa, sa, fa = team_feats(a, la, s)
    ob, sb, fb = team_feats(b, lb, s)
    ea, eb = s["elo"].get(a, 1500.0), s["elo"].get(b, 1500.0)
    ga, gb = np.log1p(s["games"].get(a, 0)), np.log1p(s["games"].get(b, 0))
    w, n = s["h2h"].get((a, b), (0, 0))
    return {
        "elo_a": ea, "elo_b": eb, "elo_diff": ea - eb,
        "games_a": ga, "games_b": gb,
        "form_diff": fa - fb,
        "h2h": (w + 1) / (n + 2),
        "overlap_diff": oa - ob,
        "streak_diff": np.log1p(sa) - np.log1p(sb),
        "pelo_diff": player_rating(la, s) - player_rating(lb, s),
        "tier": tier, "bo": bo,
    }


def update(s, a, b, la, lb, y):
    ea, eb = s["elo"].get(a, 1500.0), s["elo"].get(b, 1500.0)
    ka = 24 + 40 / (1 + s["games"].get(a, 0) / 5)   # nowe drużyny uczą się szybciej
    kb = 24 + 40 / (1 + s["games"].get(b, 0) / 5)
    exp = 1 / (1 + 10 ** ((eb - ea) / 400))
    s["elo"][a], s["elo"][b] = ea + ka * (y - exp), eb - kb * (y - exp)

    # Elo graczy (po nickach)
    pa, pb = player_rating(la, s), player_rating(lb, s)
    pexp = 1 / (1 + 10 ** ((pb - pa) / 400))
    for x in la:
        s["pelo"][x] = s["pelo"].get(x, 1500.0) + 16 * (y - pexp)
    for x in lb:
        s["pelo"][x] = s["pelo"].get(x, 1500.0) - 16 * (y - pexp)

    for t, l, r in [(a, la, y), (b, lb, 1 - y)]:
        _, stk, _ = team_feats(t, l, s)
        s["streak"][t] = stk
        if len(l) == 5:
            s["last"][t] = l                      # pamiętamy ostatni PEŁNY skład (5 graczy)
        s["hist"].setdefault(t, deque(maxlen=10)).append(r)
        s["games"][t] = s["games"].get(t, 0) + 1
    for x, z, r in [(a, b, y), (b, a, 1 - y)]:
        w, n = s["h2h"].get((x, z), (0, 0))
        s["h2h"][(x, z)] = (w + r, n + 1)


@st.cache_resource(show_spinner="Liczę cechy...")
def build(_df):
    s, rows = new_state(), []
    for r in _df.itertuples():
        rows.append(features_for(r.t1, r.t2, r.l1, r.l2, r.tier, r.bo, s))  # najpierw cechy
        update(s, r.t1, r.t2, r.l1, r.l2, r.y)                              # potem stan
    return pd.DataFrame(rows), s


# ---------- MODELE (cache, żeby nie trenować przy każdym kliknięciu) ----------
@st.cache_resource(show_spinner="Trenuję modele...")
def train(_X, _y, i1, i2):
    Xtr, ytr = _X[:i1], _y[:i1]
    Xca, yca = _X[i1:i2], _y[i1:i2]

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        eval_metric="logloss").fit(Xtr, ytr)

    raw_ca = xgb.predict_proba(Xca)[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(raw_ca, yca)
    sig = LogisticRegression().fit(logit(raw_ca).reshape(-1, 1), yca)
    return lr, xgb, iso, sig


# ---------- WCZYTANIE I TRENING ----------
st.title("CS2: przewidywanie meczów i typer")

df = load()
st.write(f"Mecze: {len(df)}, od {df.date.min().date()} do {df.date.max().date()}")
cov = ((df.l1.map(len) > 0) & (df.l2.map(len) > 0)).mean()
st.write(f"Mecze z poprawnie wczytanym składem obu drużyn: {cov:.1%}")

X, state = build(df)
y = df["y"]

n = len(df)
i1, i2 = int(n * .70), int(n * .85)
Xte, yte = X[i2:], y[i2:]
st.write(f"Train do {df.date[i1-1].date()} | kalibracja do {df.date[i2-1].date()} | "
         f"test od {df.date[i2].date()}")

lr, xgb, iso, sig = train(X, y, i1, i2)

raw_te = xgb.predict_proba(Xte)[:, 1]
probs = {
    "Regresja logistyczna": lr.predict_proba(Xte)[:, 1],
    "XGBoost": raw_te,
    "XGBoost + izotonic": iso.predict(raw_te),
    "XGBoost + sigmoid": sig.predict_proba(logit(raw_te).reshape(-1, 1))[:, 1],
}

# ---------- OCENA MODELU ----------
with st.expander("Ocena modelu (zbiór testowy)", expanded=False):
    res = [{"model": k, "accuracy": accuracy_score(yte, p > .5), "log_loss": log_loss(yte, p),
            "brier": brier_score_loss(yte, p), "roc_auc": roc_auc_score(yte, p)}
           for k, p in probs.items()]
    st.dataframe(pd.DataFrame(res).set_index("model").round(4))
    st.caption("Punkt odniesienia: model zawsze mówiący 50% ma log loss ≈ 0.693 i Brier 0.25.")

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], "k--", label="idealna")
    for k, p in probs.items():
        fr, mp = calibration_curve(yte, p, n_bins=10)
        ax.plot(mp, fr, marker="o", label=k)
    ax.set_xlabel("Przewidziane prawdopodobieństwo")
    ax.set_ylabel("Faktyczna częstość wygranych")
    ax.legend()
    st.pyplot(fig)

    wybrany = st.selectbox("Model do tabeli kalibracji", list(probs), index=1)
    tab = pd.DataFrame({"p": probs[wybrany], "y": yte.values})
    tab["przedział"] = pd.cut(tab.p, [0, .2, .3, .4, .5, .6, .7, .8, .9, 1])
    st.dataframe(tab.groupby("przedział", observed=True).agg(
        ile=("y", "size"), srednia_p=("p", "mean"), faktyczna=("y", "mean")).round(3))

    st.subheader("Ważność cech (XGBoost)")
    st.bar_chart(pd.Series(xgb.feature_importances_, index=X.columns).sort_values())


# ---------- PREDYKCJA ----------
def predict(a, b, tier, bo):
    """Szansa wygranej A, uśredniona po obu kolejnościach drużyn."""
    def one(x, z):
        f = features_for(x, z, state["last"].get(x, EMPTY),
                         state["last"].get(z, EMPTY), tier, bo, state)
        Xf = pd.DataFrame([f])[X.columns]
        raw = xgb.predict_proba(Xf)[0, 1]
        p = sig.predict_proba(logit(np.array([raw])).reshape(-1, 1))[0, 1]
        return float(p), f
    p1, f = one(a, b)
    p2, _ = one(b, a)
    return (p1 + (1 - p2)) / 2, f


# ---------- GRA ----------
CSS = """
<style>
.mc{display:flex;align-items:stretch;gap:14px;flex-wrap:wrap;margin:8px 0 4px 0}
.team{flex:1 1 260px;border:2px solid rgba(128,128,128,.35);border-radius:16px;padding:16px 18px;background:rgba(128,128,128,.08);text-align:center}
.team .name{font-size:1.7rem;font-weight:800;line-height:1.2;word-break:break-word}
.team .meta{font-size:.8rem;opacity:.7;margin-top:2px;min-height:1em}
.team.spin{animation:pulse .35s infinite alternate}
.team.spin .name{filter:blur(1.2px);opacity:.75}
.team.locked{border-color:#22c55e;background:rgba(34,197,94,.10);animation:pop .45s ease-out}
.vs{align-self:center;font-weight:900;font-size:1.3rem;opacity:.6}
.chips{margin-top:12px;display:flex;flex-wrap:wrap;gap:6px;justify-content:center}
.chip{padding:3px 10px;border-radius:999px;font-size:.85rem;background:rgba(128,128,128,.18);border:1px solid rgba(128,128,128,.3);animation:pop .45s ease-out}
.pills{display:flex;gap:10px;justify-content:center;margin:10px 0 4px 0}
.pill{padding:6px 16px;border-radius:999px;font-weight:700;border:2px solid rgba(128,128,128,.4);background:rgba(128,128,128,.10)}
.pill.spin{animation:pulse .35s infinite alternate;filter:blur(.8px)}
.pill.locked{border-color:#f59e0b;background:rgba(245,158,11,.12);animation:pop .45s ease-out}
@keyframes pulse{from{transform:scale(1);box-shadow:0 0 0 rgba(99,102,241,0)}to{transform:scale(1.025);box-shadow:0 0 18px rgba(99,102,241,.55)}}
@keyframes pop{0%{transform:scale(.85);opacity:.3}60%{transform:scale(1.06);opacity:1}100%{transform:scale(1);opacity:1}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def team_tiers(_df):
    """Najczęstszy tier, w którym gra dana drużyna."""
    tt = pd.concat([
        _df[["t1", "tier"]].set_axis(["team", "tier"], axis=1),
        _df[["t2", "tier"]].set_axis(["team", "tier"], axis=1)])
    tt = tt[tt.tier > 0]
    return tt.groupby("team")["tier"].agg(lambda s: int(s.mode().iloc[0])).to_dict()


TEAM_TIER = team_tiers(df)
ACTIVE_DAYS = 120    # drużyna jest "aktywna", jeśli grała w ostatnich 120 dniach danych


@st.cache_resource(show_spinner=False)
def activity_info(_df):
    """Data ostatniego meczu drużyny i ostatnia drużyna każdego gracza (df jest posortowany)."""
    last_date, player_team = {}, {}
    for r in _df.itertuples():
        last_date[r.t1] = r.date
        last_date[r.t2] = r.date
        for p in r.l1:
            player_team[p] = r.t1
        for p in r.l2:
            player_team[p] = r.t2
    return last_date, player_team


LAST_DATE, PLAYER_TEAM = activity_info(df)
CUTOFF = df.date.max() - pd.Timedelta(days=ACTIVE_DAYS)


def is_active(t):
    """Grała niedawno ORAZ min. 4 z 5 graczy jej składu nie przeszło do innej drużyny."""
    lineup = state["last"].get(t, EMPTY)
    same = sum(PLAYER_TEAM.get(p) == t for p in lineup)
    return LAST_DATE.get(t, pd.Timestamp.min) >= CUTOFF and same >= 4


# do losowania: min. 15 meczów, PEŁNY skład (5 graczy), aktywna drużyna
ELIGIBLE = [t for t, g in state["games"].items()
            if g >= 15 and len(state["last"].get(t, EMPTY)) == 5 and is_active(t)]
if len(ELIGIBLE) < 2:
    st.error("Za mało drużyn z kompletnym składem 5 graczy, żeby losować mecze.")
    st.stop()
POOLS = {k: [t for t in ELIGIBLE if TEAM_TIER.get(t) == k] for k in (1, 2, 3)}
MIN_TIER_POOL = 6                                  # tier z mniejszą liczbą drużyn nie jest losowany
TIERS_OK = [k for k in (1, 2, 3) if len(POOLS[k]) >= MIN_TIER_POOL]
TIER_W = {1: .30, 2: .35, 3: .35}
if not TIERS_OK:
    st.error("Żaden tier nie ma wystarczająco drużyn z pełnym składem.")
    st.stop()


def chips(lineup):
    if not lineup:
        return '<div class="meta">brak danych o składzie</div>'
    return '<div class="chips">' + "".join(
        f'<span class="chip">{html.escape(p)}</span>' for p in sorted(lineup)) + "</div>"


def team_box(name, cls, lineup=None, meta=""):
    body = chips(lineup) if lineup is not None else ""
    return (f'<div class="team {cls}"><div class="name">{html.escape(name)}</div>'
            f'<div class="meta">{meta}</div>{body}</div>')


def card_html(a, b, tier, bo, ca, cb, ct, cbo, la=None, lb=None, ma="", mb=""):
    return ('<div class="mc">' + team_box(a, ca, la, ma) + '<div class="vs">VS</div>'
            + team_box(b, cb, lb, mb) + '</div>'
            f'<div class="pills"><span class="pill {ct}">🏆 Tier {tier}</span>'
            f'<span class="pill {cbo}">🗺️ Bo{bo}</span></div>')


def team_meta(t):
    return (f"{state['games'][t]} meczów w bazie · Elo {state['elo'][t]:.0f} · "
            f"ostatni mecz {LAST_DATE[t].date()}")


def make_match(a, b, tier, bo):
    p_a, f = predict(a, b, tier, bo)
    return dict(a=a, b=b, tier=int(tier), bo=int(bo), p_a=p_a, f=f,
                la=state["last"].get(a, EMPTY), lb=state["last"].get(b, EMPTY))


def draw_match(slot):
    """Losuje mecz i pokazuje animację w automacie losującym."""
    tier = random.choices(TIERS_OK, weights=[TIER_W[k] for k in TIERS_OK])[0]
    pool = POOLS[tier]
    last_pair = st.session_state.get("last_pair")
    for _ in range(30):             # nie powtarzaj poprzedniej pary
        a, b = random.sample(pool, 2)
        if frozenset((a, b)) != last_pair:
            break
    st.session_state.last_pair = frozenset((a, b))
    bo = random.choices([1, 3, 5], weights=[.35, .50, .15])[0]
    final = make_match(a, b, tier, bo)

    N, lock_a, lock_b, lock_t, lock_bo = 26, 12, 17, 21, 26
    names = pool if len(pool) >= 6 else ELIGIBLE
    for i in range(1, N + 1):
        la_ok, lb_ok, t_ok, bo_ok = i >= lock_a, i >= lock_b, i >= lock_t, i >= lock_bo
        ra, rb = random.sample(names, 2)
        slot.markdown(card_html(
            a if la_ok else ra, b if lb_ok else rb,
            tier if t_ok else random.choice([1, 2, 3]),
            bo if bo_ok else random.choice([1, 3, 5]),
            "locked" if la_ok else "spin", "locked" if lb_ok else "spin",
            "locked" if t_ok else "spin", "locked" if bo_ok else "spin",
            final["la"] if la_ok else None, final["lb"] if lb_ok else None),
            unsafe_allow_html=True)
        time.sleep(0.04 + 0.22 * (i / N) ** 2)     # zwalnia ku końcowi
    return final


def reset_game():
    st.session_state.balance = 1000
    st.session_state.history = []
    st.session_state.result = None
    st.session_state.match = None


for key, default in [("balance", 1000), ("history", []), ("result", None), ("match", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

st.header("Typer meczów CS2")
hist = st.session_state.history
m1, m2, m3 = st.columns(3)
m1.metric("Punkty", st.session_state.balance)
m2.metric("Rozegrane mecze", len(hist))
m3.metric("Trafione typy",
          f"{sum(h['trafiony'] for h in hist) / len(hist):.0%}" if hist else "-")

mode = st.radio("Tryb", ["🎲 Losowy mecz", "🛠️ Wybór ręczny"], horizontal=True)

if mode.startswith("🎲"):
    with st.expander("Pula losowania (ile drużyn może się wylosować)"):
        all15 = [t for t, g in state["games"].items() if g >= 15]
        tab_pool = pd.DataFrame({
            f"Tier {k}": {"drużyny z ≥15 meczami": sum(TEAM_TIER.get(t) == k for t in all15),
                          f"grały w ost. {ACTIVE_DAYS} dniach": sum(
                              TEAM_TIER.get(t) == k and LAST_DATE[t] >= CUTOFF for t in all15),
                          "aktywne z pełnym składem (losowane)": len(POOLS[k]),
                          "tier losowany?": "tak" if k in TIERS_OK else "nie"}
            for k in (1, 2, 3)}).T
        st.dataframe(tab_pool)
        st.caption(f"Tiery z mniej niż {MIN_TIER_POOL} drużynami z pełnym składem "
                   "są pomijane w losowaniu.")
    draw_clicked = st.button("🎲 Losuj mecz", type="primary")
    slot = st.empty()
    if draw_clicked:
        st.session_state.result = None
        st.session_state.match = draw_match(slot)
    m = st.session_state.match
    if m is None:
        slot.info("Kliknij „Losuj mecz”, żeby wylosować drużyny, tier i format.")
else:
    teams = sorted(state["games"], key=lambda t: -state["games"][t])
    c1, c2, c3, c4 = st.columns(4)
    a = c1.selectbox("Drużyna 1", teams)
    b = c2.selectbox("Drużyna 2", teams, index=1)
    tier = c3.selectbox("Tier", [1, 2, 3])
    bo = c4.selectbox("Best of", [1, 3, 5], index=1)
    slot = st.empty()
    if a == b:
        m = None
        st.warning("Wybierz dwie różne drużyny.")
    else:
        m = make_match(a, b, tier, bo)
        if len(m["la"]) < 5 or len(m["lb"]) < 5:
            st.warning("Jedna z drużyn nie ma kompletnego składu 5 graczy w danych, "
                       "więc predykcja może być mniej wiarygodna.")
        if not (is_active(a) and is_active(b)):
            st.warning("Jedna z drużyn jest nieaktywna (dawno nie grała albo jej gracze "
                       "przeszli do innych drużyn), więc predykcja jest mało wiarygodna.")

# karta meczu (ten sam kod rysuje stan końcowy po animacji)
if m is not None:
    slot.markdown(card_html(
        m["a"], m["b"], m["tier"], m["bo"], "locked", "locked", "locked", "locked",
        m["la"], m["lb"], team_meta(m["a"]), team_meta(m["b"])), unsafe_allow_html=True)

if m is not None:
    a, b = m["a"], m["b"]
    p_a = m["p_a"]
    p_b = 1 - p_a

    if st.session_state.balance < 10:
        st.error("Skończyły Ci się punkty! Kliknij „Zresetuj grę”.")
    else:
        st.subheader("Szanse według modelu")
        k1, k2 = st.columns(2)
        k1.metric(a, f"{p_a:.1%}", f"kurs {1 / p_a:.2f}", delta_color="off")
        k2.metric(b, f"{p_b:.1%}", f"kurs {1 / p_b:.2f}", delta_color="off")
        st.progress(float(p_a))

        pick = st.radio("Na kogo stawiasz?", [a, b], horizontal=True)
        stake = st.number_input("Stawka (punkty)", min_value=10,
                                max_value=int(st.session_state.balance),
                                value=min(100, int(st.session_state.balance)), step=10)
        p_pick = p_a if pick == a else p_b
        st.caption(f"Potencjalna wygrana: +{round(stake * (1 / p_pick - 1))} pkt, "
                   f"potencjalna strata: -{int(stake)} pkt")

        if st.button("Zatwierdź mecz", type="primary"):
            winner = a if random.random() < p_a else b      # losowanie wg prawdopodobieństwa
            hit = winner == pick
            change = round(stake * (1 / p_pick - 1)) if hit else -int(stake)
            st.session_state.balance += change
            st.session_state.result = dict(a=a, b=b, winner=winner, hit=hit, change=change)
            st.session_state.history.append({
                "mecz": f"{a} vs {b}", "tier": m["tier"], "bo": m["bo"], "typ": pick,
                "zwycięzca": winner, "szansa typu": round(p_pick, 3), "trafiony": hit,
                "zmiana": change, "saldo": st.session_state.balance})
            if mode.startswith("🎲"):
                st.session_state.match = None               # po meczu trzeba losować kolejny
            st.rerun()

# wynik ostatniego meczu
r = st.session_state.result
if r:
    if r["hit"]:
        st.success(f"{r['a']} vs {r['b']}: wygrywa **{r['winner']}**! "
                   f"Trafiłeś: {r['change']:+d} pkt")
    else:
        st.error(f"{r['a']} vs {r['b']}: wygrywa **{r['winner']}**. "
                 f"Pudło: {r['change']:+d} pkt")

if hist:
    st.subheader("Historia")
    h = pd.DataFrame(hist)
    st.line_chart(h["saldo"])
    st.dataframe(h.iloc[::-1])

if st.button("Zresetuj grę"):
    reset_game()
    st.rerun()

with st.expander("Szczegóły modelu dla tego meczu"):
    if m is not None:
        st.write(m["f"])
    else:
        st.write("Brak wylosowanego meczu.")