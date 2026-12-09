"""Rdzeń: nazwy drużyn, devig, siły drużyn (xG/gole), Dixon-Coles, blend z rynkiem, Kelly, kupon."""
from __future__ import annotations

import csv
import difflib
import io
import math
import re
import unicodedata
from collections import defaultdict
from datetime import datetime

# ------------------------------------------------------------------ nazwy drużyn
_DROP = {"fc", "cf", "afc", "sc", "ssc", "rc", "rcd", "ca", "fsv", "vfb", "vfl", "tsg", "sv", "calcio", "club", "de", "ac", "as", "us", "ud", "cd", "1"}
ALIASES = {
    "man united": "manchester united", "man utd": "manchester united", "man city": "manchester city",
    "spurs": "tottenham", "tottenham hotspur": "tottenham", "wolves": "wolverhampton wanderers",
    "newcastle": "newcastle united", "nott m forest": "nottingham forest", "nottm forest": "nottingham forest",
    "west ham": "west ham united", "brighton and hove albion": "brighton", "leeds": "leeds united",
    "leicester": "leicester city", "ath madrid": "atletico madrid", "ath bilbao": "athletic club",
    "athletic bilbao": "athletic club", "sociedad": "real sociedad", "betis": "real betis",
    "celta": "celta vigo", "alaves": "deportivo alaves", "espanol": "espanyol", "vallecano": "rayo vallecano",
    "bayern munich": "bayern munchen", "bayern": "bayern munchen", "dortmund": "borussia dortmund",
    "m gladbach": "borussia monchengladbach", "mgladbach": "borussia monchengladbach",
    "leverkusen": "bayer leverkusen", "ein frankfurt": "eintracht frankfurt", "fc koln": "koln",
    "inter milan": "inter", "internazionale": "inter", "psg": "paris saint germain",
    "paris sg": "paris saint germain", "marseille": "olympique marseille", "lyon": "olympique lyonnais",
    "st etienne": "saint etienne", "paris saint germain": "paris saint germain",
}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s.replace("&", " and "))
    s = " ".join(t for t in s.split() if t not in _DROP)
    return ALIASES.get(s, s)


def match_team(name: str, keys) -> str | None:
    """Dopasowuje nazwę z dowolnego API do znormalizowanego klucza modelu (dokładnie, potem fuzzy)."""
    n = norm(name)
    if n in keys:
        return n
    close = difflib.get_close_matches(n, list(keys), n=1, cutoff=0.75)
    return close[0] if close else None


# ------------------------------------------------------------------ kursy
def devig(odds: list[float]) -> list[float]:
    """Usuwa marżę metodą potęgową (lepsza niż proporcjonalna przy faworytach/underdogach)."""
    q = [1.0 / o for o in odds]
    if sum(q) <= 1.0:
        s = sum(q)
        return [x / s for x in q]
    lo, hi = 1.0, 30.0
    for _ in range(80):
        c = (lo + hi) / 2
        if sum(x ** c for x in q) > 1.0:
            lo = c
        else:
            hi = c
    c = (lo + hi) / 2
    return [x ** c for x in q]


def blend(p_model: float, p_sharp: float, w: float) -> float:
    return w * p_model + (1 - w) * p_sharp


def kelly_stake(p: float, odds: float, bankroll: float, frac: float = 0.25, cap: float = 0.02) -> float:
    b = odds - 1
    if b <= 0:
        return 0.0
    f = (p * b - (1 - p)) / b
    return max(0.0, min(f * frac, cap)) * bankroll


# ------------------------------------------------------------------ model siły drużyn
def fit_strengths(matches, now: datetime, xi: float = 0.0065, k: float = 4.0, iters: int = 40):
    """Multiplicative Poisson (quasi-ML, działa na xG). Ważenie czasowe exp(-xi*dni) i shrinkage do średniej.
    matches: [{"home","away","yh","ya","date"}] (nazwy znormalizowane)."""
    if not matches:
        raise ValueError("brak meczów do dopasowania modelu")
    w = [math.exp(-xi * max((now - m["date"]).days, 0)) for m in matches]
    teams = {m["home"] for m in matches} | {m["away"] for m in matches}
    att, dfn = dict.fromkeys(teams, 1.0), dict.fromkeys(teams, 1.0)
    sw = sum(w)
    mu_h = sum(wi * m["yh"] for wi, m in zip(w, matches)) / sw
    mu_a = sum(wi * m["ya"] for wi, m in zip(w, matches)) / sw
    prior = k * (mu_h + mu_a) / 2
    for _ in range(iters):
        num, den = defaultdict(float), defaultdict(float)
        for wi, m in zip(w, matches):
            h, a = m["home"], m["away"]
            num[h] += wi * m["yh"]; den[h] += wi * mu_h * dfn[a]
            num[a] += wi * m["ya"]; den[a] += wi * mu_a * dfn[h]
        att = {t: (num[t] + prior) / (den[t] + prior) for t in teams}
        num, den = defaultdict(float), defaultdict(float)
        for wi, m in zip(w, matches):
            h, a = m["home"], m["away"]
            num[a] += wi * m["yh"]; den[a] += wi * mu_h * att[h]
            num[h] += wi * m["ya"]; den[h] += wi * mu_a * att[a]
        dfn = {t: (num[t] + prior) / (den[t] + prior) for t in teams}
        ma, md = sum(att.values()) / len(att), sum(dfn.values()) / len(dfn)
        att = {t: v / ma for t, v in att.items()}
        dfn = {t: v / md for t, v in dfn.items()}
        mu_h = sum(wi * m["yh"] for wi, m in zip(w, matches)) / sum(
            wi * att[m["home"]] * dfn[m["away"]] for wi, m in zip(w, matches))
        mu_a = sum(wi * m["ya"] for wi, m in zip(w, matches)) / sum(
            wi * att[m["away"]] * dfn[m["home"]] for wi, m in zip(w, matches))
    return {"att": att, "def": dfn, "mu_h": mu_h, "mu_a": mu_a}


def predict_lambdas(model, home: str, away: str, miss_h: int = 0, miss_a: int = 0):
    """Oczekiwane gole. Nowa drużyna (brak danych) = lekko słabsza od średniej. Nieobecni: -2.5% ataku
    własnego i +1.5% dla rywala za każdego (max 4). To heurystyka - kalibruj backtestem."""
    a_h, d_h = model["att"].get(home, 0.92), model["def"].get(home, 1.10)
    a_a, d_a = model["att"].get(away, 0.92), model["def"].get(away, 1.10)
    mh, ma = min(miss_h, 4), min(miss_a, 4)
    lh = model["mu_h"] * a_h * d_a * (1 - 0.025 * mh) * (1 + 0.015 * ma)
    la = model["mu_a"] * a_a * d_h * (1 - 0.025 * ma) * (1 + 0.015 * mh)
    return max(lh, 0.05), max(la, 0.05)


# ------------------------------------------------------------------ Dixon-Coles
def score_matrix(lh: float, la: float, rho: float = -0.08, n: int = 10):
    def pois(k, lam):
        return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))
    m = [[pois(i, lh) * pois(j, la) for j in range(n)] for i in range(n)]
    m[0][0] *= 1 - lh * la * rho
    m[0][1] *= 1 + lh * rho
    m[1][0] *= 1 + la * rho
    m[1][1] *= 1 - rho
    s = sum(map(sum, m))
    return [[x / s for x in r] for r in m]


def market_probs(lh: float, la: float, rho: float = -0.08):
    m = score_matrix(lh, la, rho)
    n = len(m)
    home = sum(m[i][j] for i in range(n) for j in range(n) if i > j)
    draw = sum(m[i][i] for i in range(n))
    away = 1.0 - home - draw
    over = sum(m[i][j] for i in range(n) for j in range(n) if i + j >= 3)
    btts = sum(m[i][j] for i in range(1, n) for j in range(1, n))
    return {"1": home, "X": draw, "2": away, "1X": home + draw, "X2": draw + away, "12": home + away,
            "O2.5": over, "U2.5": 1 - over, "BTTS_Y": btts, "BTTS_N": 1 - btts}


# ------------------------------------------------------------------ kupon
def select_legs(legs, min_edge=1.03, min_p=0.55, min_odds=1.20):
    """legs: [{"match","name","sel","p","p_model","odds"}]. Warunki: przewaga po blendzie ORAZ model nie
    jest przeciwny rynkowi (p_model*odds >= 1). Z każdego meczu najlepsza noga."""
    good = [l for l in legs
            if l["p"] * l["odds"] >= min_edge and l["p"] >= min_p
            and l["p_model"] * l["odds"] >= 1.0 and l["odds"] >= min_odds]
    best = {}
    for l in good:
        if l["match"] not in best or l["p"] * l["odds"] > best[l["match"]]["p"] * best[l["match"]]["odds"]:
            best[l["match"]] = l
    return sorted(best.values(), key=lambda l: l["p"] * l["odds"], reverse=True)


def build_coupon(legs, n=10, **kw):
    pool = select_legs(legs, **kw)
    if len(pool) < n:
        return None, pool
    picked = pool[:n]
    hit = math.prod(l["p"] for l in picked)
    odds = math.prod(l["odds"] for l in picked)
    return {"legs": picked, "hit_prob": hit, "odds": odds, "ev": hit * odds}, pool


# ------------------------------------------------------------------ football-data.co.uk (gole + kursy historyczne)
FD_CODES = {"E0": "Premier League", "SP1": "La Liga", "D1": "Bundesliga", "I1": "Serie A", "F1": "Ligue 1"}


def fd_url(code: str, season: str) -> str:
    return f"https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"


def parse_fd(text: str):
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        if not r.get("FTHG") or not r.get("Date"):
            continue
        d = None
        for fmt in ("%d/%m/%Y", "%d/%m/%y"):
            try:
                d = datetime.strptime(r["Date"], fmt)
                break
            except ValueError:
                pass
        if d is None:
            continue
        rows.append({"date": d, "home": norm(r["HomeTeam"]), "away": norm(r["AwayTeam"]),
                     "yh": int(r["FTHG"]), "ya": int(r["FTAG"]), "raw": r})
    return rows
