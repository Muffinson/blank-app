import os, kagglehub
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

DATASET = "ektarr/counter-strike-pro-matches"
P1 = [f"team1_player{i}" for i in range(1, 6)]
P2 = [f"team2_player{i}" for i in range(1, 6)]
EMPTY = frozenset()


def to_set(row):
    return frozenset(str(x).strip().lower() for x in row if pd.notna(x))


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
        if l:
            s["last"][t] = l                      # pamiętamy ostatni ZNANY skład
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


df = load()
st.write(f"Mecze: {len(df)}, od {df.date.min().date()} do {df.date.max().date()}")
cov = ((df.l1.map(len) > 0) & (df.l2.map(len) > 0)).mean()
st.write(f"Mecze z poprawnie wczytanym składem obu drużyn: {cov:.1%}")

X, state = build(df)
y = df["y"]

# ---------- PODZIAŁ CZASOWY ----------
n = len(df)
i1, i2 = int(n * .70), int(n * .85)
Xtr, ytr = X[:i1], y[:i1]
Xca, yca = X[i1:i2], y[i1:i2]
Xte, yte = X[i2:], y[i2:]
st.write(f"Train do {df.date[i1-1].date()} | kalibracja do {df.date[i2-1].date()} | "
         f"test od {df.date[i2].date()}")

lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8,
                    eval_metric="logloss").fit(Xtr, ytr)

# kalibracja na osobnym fragmencie czasowym
raw_ca = xgb.predict_proba(Xca)[:, 1]
iso = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99).fit(raw_ca, yca)
logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
sig = LogisticRegression().fit(logit(raw_ca).reshape(-1, 1), yca)

raw_te = xgb.predict_proba(Xte)[:, 1]
probs = {
    "Regresja logistyczna": lr.predict_proba(Xte)[:, 1],
    "XGBoost": raw_te,
    "XGBoost + izotonic": iso.predict(raw_te),
    "XGBoost + sigmoid": sig.predict_proba(logit(raw_te).reshape(-1, 1))[:, 1],
}

res = [{"model": k, "accuracy": accuracy_score(yte, p > .5), "log_loss": log_loss(yte, p),
        "brier": brier_score_loss(yte, p), "roc_auc": roc_auc_score(yte, p)}
       for k, p in probs.items()]
st.subheader("Wyniki na zbiorze testowym")
st.dataframe(pd.DataFrame(res).set_index("model").round(4))
st.caption("Punkt odniesienia: model zawsze mówiący 50% ma log loss ≈ 0.693 i Brier 0.25.")

# krzywa kalibracji
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1], "k--", label="idealna")
for k, p in probs.items():
    fr, mp = calibration_curve(yte, p, n_bins=10)
    ax.plot(mp, fr, marker="o", label=k)
ax.set_xlabel("Przewidziane prawdopodobieństwo")
ax.set_ylabel("Faktyczna częstość wygranych")
ax.legend()
st.pyplot(fig)

# tabela kalibracji
wybrany = st.selectbox("Model do tabeli kalibracji", list(probs), index=1)
tab = pd.DataFrame({"p": probs[wybrany], "y": yte.values})
tab["przedział"] = pd.cut(tab.p, [0, .2, .3, .4, .5, .6, .7, .8, .9, 1])
st.dataframe(tab.groupby("przedział", observed=True).agg(
    ile=("y", "size"), srednia_p=("p", "mean"), faktyczna=("y", "mean")).round(3))

# ważność cech
st.subheader("Ważność cech (XGBoost)")
st.bar_chart(pd.Series(xgb.feature_importances_, index=X.columns).sort_values())

# ---------- PREDYKCJA ----------
st.header("Przewidywanie meczu")
teams = sorted(state["games"], key=lambda t: -state["games"][t])
c1, c2, c3, c4 = st.columns(4)
a = c1.selectbox("Drużyna 1", teams)
b = c2.selectbox("Drużyna 2", teams, index=1)
tier = c3.selectbox("Tier", [1, 2, 3])
bo = c4.selectbox("Best of", [1, 3, 5], index=1)

if a != b:
    la, lb = state["last"].get(a, EMPTY), state["last"].get(b, EMPTY)
    f = features_for(a, b, la, lb, tier, bo, state)
    Xf = pd.DataFrame([f])[X.columns]
    raw_p = xgb.predict_proba(Xf)[0, 1]
    p_iso = iso.predict([raw_p])[0]
    p_sig = sig.predict_proba(logit(np.array([raw_p])).reshape(-1, 1))[0, 1]
    p_lr = lr.predict_proba(Xf)[0, 1]

    st.metric(f"Szansa wygranej: {a} (XGBoost + sigmoid)", f"{p_sig:.1%}")
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("XGBoost surowy", f"{raw_p:.1%}")
    cc2.metric("XGBoost + izotonic", f"{p_iso:.1%}")
    cc3.metric("Regresja logistyczna", f"{p_lr:.1%}")

    st.write(f"Skład {a} ({state['games'][a]} meczów, Elo {state['elo'][a]:.0f}):", sorted(la))
    st.write(f"Skład {b} ({state['games'][b]} meczów, Elo {state['elo'][b]:.0f}):", sorted(lb))
    with st.expander("Cechy użyte w predykcji"):
        st.write(f)