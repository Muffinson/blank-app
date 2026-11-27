"""
features.py - buduje tabelę cech dla meczów CS2 bez wycieku z przyszłości.

Uruchomienie:  python src/features.py              # pobiera najnowszą wersję z Kaggle
               python src/features.py --local data  # albo czyta pliki z lokalnego folderu
Wejście:       cs2_all_tiers_games.csv, cs2_tier{1,2,3}_games.csv
Wyjście:       artifacts/features.parquet   (1 wiersz = 1 mecz / seria BO1-BO3-BO5)

Zasada antywyciekowa: mecze przetwarzamy chronologicznie. Dla każdego meczu
NAJPIERW zapisujemy cechy obliczone ze stanu "sprzed meczu", DOPIERO POTEM
aktualizujemy stan (Elo, forma, H2H, skład) wynikiem tego meczu.
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

KAGGLE_DATASET = "ektarr/counter-strike-pro-matches"
OUT_PATH = Path("artifacts/features.parquet")

ELO_INIT = 1500.0
ELO_K = 24.0
FORM_N = 10        # ile ostatnich meczów liczy się do "formy"
REST_CAP = 60      # dni przerwy powyżej tej wartości traktujemy jak 60
SEED = 42


# --------------------------------------------------------------------------
# 1. Wczytanie i czyszczenie
# --------------------------------------------------------------------------
def norm_team(name: str) -> str:
    """'BETBOOM TEAM' i 'BetBoom Team' to ta sama drużyna."""
    return re.sub(r"\s+", " ", str(name)).strip().casefold()


def resolve_data_dir(local_dir: str | None = None) -> Path:
    """Folder z plikami CSV: lokalny (--local) albo najnowsza wersja z Kaggle.

    kagglehub trzyma pobrane wersje w cache (~/.cache/kagglehub). Przy każdym
    wywołaniu sprawdza, jaka jest najnowsza wersja zbioru, i pobiera tylko wtedy,
    gdy pojawiła się nowa. Przy tygodniowych aktualizacjach nic nie robisz ręcznie.
    """
    if local_dir:
        return Path(local_dir)
    import kagglehub  # import tutaj, żeby tryb --local działał bez tej biblioteki

    path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    print(f"Dane z Kaggle: {path}")
    return path


def find_file(root: Path, name: str) -> Path:
    """Szuka pliku także w podfolderach (układ folderów w paczce może się zmienić)."""
    hits = sorted(root.rglob(name))
    if not hits:
        raise FileNotFoundError(f"Nie znaleziono {name} w {root}")
    return hits[0]


def load_matches(data_dir: Path) -> pd.DataFrame:
    player_cols = [f"team{t}_player{p}_id" for t in (1, 2) for p in range(1, 6)]
    cols = ["match_id", "tournament", "team1", "team2", "score1_match",
            "score2_match", "is_total", "bestOf", "datetime"] + player_cols
    g = pd.read_csv(find_file(data_dir, "cs2_all_tiers_games.csv"), usecols=cols)

    # Plik jest na poziomie MAP. Wiersz is_total = podsumowanie całej serii.
    m = g[g["is_total"]].copy()

    # Czyszczenie (w danych są duplikaty is_total, mecze bez wyniku i remisy)
    m = m.drop_duplicates("match_id")
    m = m.dropna(subset=["score1_match", "score2_match", "datetime", "bestOf"])
    m = m[m["score1_match"] != m["score2_match"]]

    m["datetime"] = pd.to_datetime(m["datetime"])
    m["team1"] = m["team1"].map(norm_team)
    m["team2"] = m["team2"].map(norm_team)

    # UWAGA: kolumna team1_win w wierszach is_total jest błędna (ok. 43% zgodności
    # z wynikiem serii), więc etykietę liczymy sami z wyniku.
    m["team1_won"] = (m["score1_match"] > m["score2_match"]).astype(int)

    # Tier turnieju: tiery nie nakładają się, więc to czysta etykieta z nazwy pliku.
    tier = {}
    for t in (1, 2, 3):
        ids = pd.read_csv(find_file(data_dir, f"cs2_tier{t}_games.csv"), usecols=["match_id"])
        tier.update({mid: t for mid in ids["match_id"].unique()})
    m["tier"] = m["match_id"].map(tier)

    # Składy jako zbiory ID graczy (ID graczy są stabilne, w przeciwieństwie do team_id)
    for t in (1, 2):
        pc = [f"team{t}_player{p}_id" for p in range(1, 6)]
        m[f"roster{t}"] = m[pc].apply(
            lambda r: frozenset(int(x) for x in r.dropna()), axis=1
        )

    return m.sort_values(["datetime", "match_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. Stan drużyny
# --------------------------------------------------------------------------
class TeamState:
    __slots__ = ("elo", "results", "n", "last_date", "roster", "streak")

    def __init__(self):
        self.elo = ELO_INIT
        self.results = deque(maxlen=FORM_N)   # 1 = wygrana, 0 = porażka
        self.n = 0                            # ile meczów rozegrała do tej pory
        self.last_date = None
        self.roster = None                    # skład z poprzedniego meczu
        self.streak = 0                       # ile kolejnych meczów w tym samym składzie


def side_features(st: TeamState, roster: frozenset, date: pd.Timestamp) -> dict:
    """Cechy jednej strony, liczone WYŁĄCZNIE ze stanu sprzed meczu."""
    wins = sum(st.results)
    k = len(st.results)
    if st.roster is None:                      # pierwszy mecz drużyny w danych
        overlap, streak = np.nan, 0
    else:
        overlap = len(roster & st.roster)      # ilu graczy z 5 grało poprzednio
        streak = st.streak if roster == st.roster else 0
    rest = np.nan if st.last_date is None else min((date - st.last_date).days, REST_CAP)
    return {
        "elo": st.elo,
        "form": (wins + 1.0) / (k + 2.0),      # wygładzony winrate z ostatnich N meczów
        "n_prior": st.n,
        "days_rest": rest,
        "roster_overlap": overlap,
        "roster_streak": streak,
    }


def update_state(st: TeamState, won: int, new_elo: float, roster: frozenset, date) -> None:
    st.elo = new_elo
    st.results.append(won)
    st.n += 1
    st.last_date = date
    if st.roster is not None and roster == st.roster:
        st.streak += 1
    else:
        st.roster, st.streak = roster, 1


# --------------------------------------------------------------------------
# 3. Główna pętla chronologiczna
# --------------------------------------------------------------------------
def build_features(matches: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    states: dict[str, TeamState] = defaultdict(TeamState)
    h2h: dict[tuple, list] = defaultdict(list)   # (nazwa_min, nazwa_max) -> lista zwycięzców
    rows = []

    for r in matches.itertuples(index=False):
        # Losowa orientacja: w danych team1 wygrywa 55% meczów, więc bez tego
        # model uczyłby się artefaktu "kolejność w pliku".
        swap = bool(rng.integers(0, 2))
        if swap:
            a, b = r.team2, r.team1
            ra, rb = r.roster2, r.roster1
            a_won = 1 - r.team1_won
        else:
            a, b = r.team1, r.team2
            ra, rb = r.roster1, r.roster2
            a_won = r.team1_won

        sa, sb = states[a], states[b]
        fa = side_features(sa, ra, r.datetime)
        fb = side_features(sb, rb, r.datetime)

        key = tuple(sorted((a, b)))
        past = h2h[key]
        h2h_n = len(past)
        h2h_wins_a = sum(1 for w in past if w == a)

        row = {
            "match_id": r.match_id, "datetime": r.datetime, "tournament": r.tournament,
            "team_a": a, "team_b": b, "tier": r.tier, "best_of": int(r.bestOf),
            "h2h_n": h2h_n,
            "h2h_wr_a": (h2h_wins_a + 1.0) / (h2h_n + 2.0),
            "elo_prob_a": 1.0 / (1.0 + 10 ** ((fb["elo"] - fa["elo"]) / 400.0)),
            "y": a_won,
        }
        for k, v in fa.items():
            row[f"a_{k}"] = v
        for k, v in fb.items():
            row[f"b_{k}"] = v
        # Różnice (A - B): zmniejszają liczbę cech i wymuszają symetrię
        for k in ("elo", "form", "n_prior", "roster_overlap", "roster_streak"):
            row[f"d_{k}"] = fa[k] - fb[k]
        rows.append(row)

        # ---- DOPIERO TERAZ aktualizujemy stan wynikiem meczu ----
        exp_a = row["elo_prob_a"]
        new_a = fa["elo"] + ELO_K * (a_won - exp_a)
        new_b = fb["elo"] + ELO_K * ((1 - a_won) - (1 - exp_a))
        update_state(sa, a_won, new_a, ra, r.datetime)
        update_state(sb, 1 - a_won, new_b, rb, r.datetime)
        h2h[key].append(a if a_won else b)

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Buduje cechy meczów CS2.")
    ap.add_argument("--local", metavar="DIR",
                    help="czytaj CSV z lokalnego folderu zamiast pobierać z Kaggle")
    args = ap.parse_args()

    matches = load_matches(resolve_data_dir(args.local))
    print(f"Mecze po czyszczeniu: {len(matches)} "
          f"({matches.datetime.min().date()} -> {matches.datetime.max().date()})")
    feats = build_features(matches)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(OUT_PATH, index=False)
    print(f"Zapisano {OUT_PATH}: {feats.shape[0]} wierszy, {feats.shape[1]} kolumn, "
          f"średnie y = {feats.y.mean():.3f}")


if __name__ == "__main__":
    main()