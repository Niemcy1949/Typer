"""Bot analityczny: value bety + kupon N nóg. NIE stawia zakładów - wysyła typy (Telegram / konsola).

Przewaga bota = (1) kursy Pinnacle jako "prawda rynkowa" po usunięciu marży, (2) własny model xG
z kontuzjami jako dodatkowy sygnał o małej wadze, (3) różnica ceny u docelowego bukmachera.

Uruchamianie: python bot.py   (np. z crona raz dziennie rano)
"""
import asyncio
import csv
import hashlib
import json
import logging
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import requests

from core import (FD_CODES, blend, build_coupon, devig, fd_url, fit_strengths, kelly_stake, market_probs,
                  match_team, norm, parse_fd, predict_lambdas, select_legs)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bot")

# ------------------------------------------------------------------ konfiguracja (zmienne środowiskowe)
AF_KEY = os.getenv("API_FOOTBALL_KEY", "")
ODDS_KEY = os.getenv("ODDS_API_KEY", "")
TG_TOKEN, TG_CHAT = os.getenv("TG_TOKEN", ""), os.getenv("TG_CHAT", "")
BANKROLL = float(os.getenv("BANKROLL", "1000"))
N_LEGS = int(os.getenv("N_LEGS", "10"))
HOURS = int(os.getenv("HOURS_AHEAD", "36"))
W_MODEL = float(os.getenv("W_MODEL", "0.15"))      # waga własnego modelu; backtest zwykle pokazuje: niska = lepiej
MIN_EDGE = float(os.getenv("MIN_EDGE", "1.03"))
MIN_P = float(os.getenv("MIN_P", "0.55"))
REGIONS = os.getenv("ODDS_REGIONS", "eu")
TARGET_BOOK = os.getenv("TARGET_BOOK", "betclic")   # prefiks klucza bukmachera w The Odds API

LEAGUES = {  # nazwa -> (id API-Football, klucz The Odds API, nazwa Understat, kod football-data)
    "Premier League": (39, "soccer_epl", "epl", "E0"),
    "La Liga": (140, "soccer_spain_la_liga", "la_liga", "SP1"),
    "Bundesliga": (78, "soccer_germany_bundesliga", "bundesliga", "D1"),
    "Serie A": (135, "soccer_italy_serie_a", "serie_a", "I1"),
    "Ligue 1": (61, "soccer_france_ligue_one", "ligue_1", "F1"),
}
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
PICKS_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picks_log.csv")


def season_start_year(now):
    return now.year if now.month >= 7 else now.year - 1


# ------------------------------------------------------------------ HTTP z cache (oszczędza limity API)
def cached_get(url, params=None, headers=None, ttl=6 * 3600):
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.md5((url + json.dumps(params or {}, sort_keys=True)).encode()).hexdigest()
    path = os.path.join(CACHE_DIR, key + ".json")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < ttl:
        return json.load(open(path, encoding="utf-8"))
    r = requests.get(url, params=params, headers=headers, timeout=30)
    r.raise_for_status()
    data = r.json()
    json.dump(data, open(path, "w", encoding="utf-8"))
    return data


# ------------------------------------------------------------------ dane historyczne: xG (Understat) lub gole (football-data)
async def _understat(league, seasons):
    import aiohttp
    from understat import Understat
    out = []
    async with aiohttp.ClientSession() as session:
        u = Understat(session)
        for season in seasons:
            for r in await u.get_league_results(league, str(season)):
                if not r.get("isResult"):
                    continue
                xg_h, xg_a = float(r["xG"]["h"]), float(r["xG"]["a"])
                g_h, g_a = int(r["goals"]["h"]), int(r["goals"]["a"])
                out.append({"home": norm(r["h"]["title"]), "away": norm(r["a"]["title"]),
                            "yh": 0.75 * xg_h + 0.25 * g_h, "ya": 0.75 * xg_a + 0.25 * g_a,  # xG + trochę goli
                            "date": datetime.strptime(r["datetime"][:19], "%Y-%m-%d %H:%M:%S")})
    return out


def history(understat_name, fd_code, now):
    yr = season_start_year(now)
    try:
        rows = asyncio.run(_understat(understat_name, [yr - 1, yr]))
        if len(rows) > 150:
            return rows, "xG (Understat)"
    except Exception as e:  # noqa: BLE001
        log.warning("Understat niedostępny (%s) - fallback na gole z football-data", e)
    rows = []
    for y in (yr - 1, yr):
        season = f"{y % 100:02d}{(y + 1) % 100:02d}"
        r = requests.get(fd_url(fd_code, season), timeout=30)
        r.raise_for_status()
        rows += parse_fd(r.content.decode("utf-8-sig", "replace"))
    return rows, "gole (football-data)"


# ------------------------------------------------------------------ kontuzje / zawieszenia (API-Football)
def injuries_by_team(league_id, season, dates):
    """{znormalizowana nazwa drużyny: liczba pewnych nieobecnych}. Tylko 'Missing Fixture'."""
    if not AF_KEY:
        log.warning("Brak API_FOOTBALL_KEY - model bez kontuzji")
        return {}
    miss = defaultdict(set)
    for d in dates:
        data = cached_get("https://v3.football.api-sports.io/injuries",
                          {"league": league_id, "season": season, "date": d},
                          {"x-apisports-key": AF_KEY}, ttl=3 * 3600)
        for i in data.get("response", []):
            if i["player"].get("type", "Missing Fixture") == "Missing Fixture":
                miss[norm(i["team"]["name"])].add(i["player"]["id"])
    return {t: len(p) for t, p in miss.items()}


# ------------------------------------------------------------------ kursy (The Odds API)
def fetch_events(sport_key):
    return cached_get(f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds",
                      {"apiKey": ODDS_KEY, "regions": REGIONS, "markets": "h2h,totals", "oddsFormat": "decimal"},
                      ttl=20 * 60)


def book_prices(book, home):
    """{'1','X','2','O2.5','U2.5'} -> kurs."""
    out = {}
    for m in book.get("markets", []):
        for o in m["outcomes"]:
            if m["key"] == "h2h":
                out["X" if o["name"] == "Draw" else ("1" if o["name"] == home else "2")] = o["price"]
            elif m["key"] == "totals" and o.get("point") == 2.5:
                out["O2.5" if o["name"] == "Over" else "U2.5"] = o["price"]
    return out


def fair_probs(prices):
    fair = {}
    if all(k in prices for k in ("1", "X", "2")):
        fair.update(zip(("1", "X", "2"), devig([prices["1"], prices["X"], prices["2"]])))
    if all(k in prices for k in ("O2.5", "U2.5")):
        fair.update(zip(("O2.5", "U2.5"), devig([prices["O2.5"], prices["U2.5"]])))
    return fair


def evaluate_event(ev, model, miss, w=W_MODEL):
    """Zwraca listę nóg (value) dla jednego meczu albo [] gdy brak danych."""
    keys = set(model["att"])
    home, away = match_team(ev["home_team"], keys), match_team(ev["away_team"], keys)
    if not home or not away:
        log.warning("Nie dopasowano drużyn: %s - %s", ev["home_team"], ev["away_team"])
        return []
    books = {b["key"]: b for b in ev.get("bookmakers", [])}
    if not books:
        return []
    prices = {k: book_prices(b, ev["home_team"]) for k, b in books.items()}
    # "prawda rynkowa": Pinnacle, a gdy go brak - średnia z devigowanych kursów wszystkich księgarzy
    if "pinnacle" in prices and fair_probs(prices["pinnacle"]):
        sharp, sharp_name = fair_probs(prices["pinnacle"]), "Pinnacle"
    else:
        allfair = [fair_probs(p) for p in prices.values() if fair_probs(p)]
        sharp = {s: sum(f[s] for f in allfair if s in f) / sum(1 for f in allfair if s in f)
                 for s in {s for f in allfair for s in f}}
        sharp_name = "konsensus rynku"
    tkey = next((k for k in books if k.startswith(TARGET_BOOK)), None)
    if tkey:
        target, target_name = prices[tkey], books[tkey].get("title", tkey)
    else:  # proxy: najlepszy kurs spośród nie-Pinnacle; PRZED grą sprawdź realny kurs w aplikacji
        target = {}
        for k, p in prices.items():
            if k == "pinnacle":
                continue
            for s, o in p.items():
                target[s] = max(target.get(s, 0), o)
        target_name = "najlepszy rynkowy (proxy)"
    pm = market_probs(*predict_lambdas(model, home, away, miss.get(home, 0), miss.get(away, 0)))
    legs = []
    for s, odds in target.items():
        if s in sharp and s in pm:
            legs.append({"match": ev["id"], "name": f'{ev["home_team"]} - {ev["away_team"]}', "sel": s,
                         "p": blend(pm[s], sharp[s], w), "p_model": pm[s], "p_sharp": sharp[s], "odds": odds,
                         "book": target_name, "ref": sharp_name, "kickoff": ev["commence_time"]})
    return legs


# ------------------------------------------------------------------ wyjście
LABEL = {"1": "1 (gospodarz)", "X": "remis", "2": "2 (gość)", "O2.5": "powyżej 2.5", "U2.5": "poniżej 2.5"}


def fmt_leg(i, l):
    return (f'{i}. {l["name"]} - {LABEL[l["sel"]]} @ {l["odds"]:.2f} '
            f'(szansa {l["p"]:.0%}, graj od kursu {MIN_EDGE / l["p"]:.2f}) [{l["book"]}]')


def notify(text):
    print(text)
    if TG_TOKEN and TG_CHAT:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT, "text": text}, timeout=20)


def log_picks(legs):
    new = not os.path.exists(PICKS_LOG)
    with open(PICKS_LOG, "a", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["ts", "kickoff", "match", "sel", "odds", "p", "p_model", "p_sharp", "book", "ref"])
        for l in legs:
            wr.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), l["kickoff"], l["name"], l["sel"],
                         l["odds"], round(l["p"], 4), round(l["p_model"], 4), round(l["p_sharp"], 4), l["book"], l["ref"]])


SITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "site")


def build_site(legs, coupon, pool_n, sources, mode="live"):
    """Zapisuje site/index.html (szablon + dane). Hostuj folder site/ np. na Netlify/GitHub Pages."""
    ms = {}
    for l in legs:
        m = ms.setdefault(l["match"], {"id": l["match"], "league": l.get("league", ""), "match": l["name"],
                                       "kickoff": l["kickoff"], "p": {}, "odds": {}, "edge": {}, "ok": {}})
        m["p"][l["sel"]] = round(l["p"], 4)
        m["odds"][l["sel"]] = l["odds"]
        m["edge"][l["sel"]] = round(l["p"] * l["odds"], 3)
        m["ok"][l["sel"]] = l["p_model"] * l["odds"] >= 1.0
    cp = None
    if coupon:
        cp = {"odds": coupon["odds"], "hit": coupon["hit_prob"], "ev": coupon["ev"],
              "legs": [{"match": l["name"], "league": l.get("league", ""), "kickoff": l["kickoff"], "sel": l["sel"],
                        "p": l["p"], "odds": l["odds"]} for l in coupon["legs"]]}
    data = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode, "n_legs": N_LEGS,
            "min_edge": MIN_EDGE, "pool": pool_n, "sources": sources or "-", "coupon": cp,
            "matches": sorted(ms.values(), key=lambda m: m["kickoff"])}
    here = os.path.dirname(os.path.abspath(__file__))
    tpath = next(p for p in (os.path.join(SITE_DIR, "template.html"), os.path.join(here, "template.html")) if os.path.exists(p))
    tpl = open(tpath, encoding="utf-8").read()
    os.makedirs(SITE_DIR, exist_ok=True)
    out = tpl.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    open(os.path.join(SITE_DIR, "index.html"), "w", encoding="utf-8").write(out)
    log.info("Strona zapisana: %s", os.path.join(SITE_DIR, "index.html"))


def run():
    now = datetime.now(timezone.utc)
    end = now + timedelta(hours=HOURS)
    dates = sorted({(now + timedelta(hours=h)).date().isoformat() for h in range(0, HOURS + 1, 12)})
    season = season_start_year(now)
    legs, sources = [], []
    for name, (lid, sport, us, fd) in LEAGUES.items():
        try:
            hist, src = history(us, fd, now.replace(tzinfo=None))
            model = fit_strengths(hist, now.replace(tzinfo=None))
            miss = injuries_by_team(lid, season, dates)
            events = [e for e in fetch_events(sport)
                      if now <= datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) <= end]
        except Exception as e:  # noqa: BLE001
            log.error("%s: pominięta (%s)", name, e)
            continue
        sources.append(f"{name}: {src}, mecze w oknie: {len(events)}")
        for ev in events:
            for l in evaluate_event(ev, model, miss):
                l["league"] = name
                legs.append(l)

    coupon, pool = build_coupon(legs, n=N_LEGS, min_edge=MIN_EDGE, min_p=MIN_P)
    build_site(legs, coupon, len(pool), "; ".join(sources))
    head = "Źródła: " + "; ".join(sources)
    if coupon:
        stake = kelly_stake(coupon["hit_prob"], coupon["odds"], BANKROLL, frac=0.1, cap=0.01)
        lines = [fmt_leg(i, l) for i, l in enumerate(coupon["legs"], 1)]
        notify(f"KUPON {N_LEGS} nóg\n" + "\n".join(lines) +
               f'\n\nŁączny kurs {coupon["odds"]:.1f} | szansa trafienia {coupon["hit_prob"]:.1%} | EV {coupon["ev"]:.2f}x'
               f"\nSugerowana stawka (1/10 Kelly, max 1% banku): {stake:.0f} zł\n"
               "Przed grą sprawdź kursy w Betclic - jeśli któryś jest niższy niż 'graj od kursu', pomiń nogę.\n\n" + head)
        log_picks(coupon["legs"])
    else:
        singles = select_legs(legs, min_edge=MIN_EDGE, min_p=0.0)[:5]
        txt = f"Brak kuponu {N_LEGS} nóg z przewagą (kwalifikuje się {len(pool)}/{N_LEGS}). Nie wymuszam.\n"
        if singles:
            txt += "Najlepsze pojedyncze value bety (mała stała stawka):\n" + "\n".join(fmt_leg(i, l) for i, l in enumerate(singles, 1)) + "\n"
            log_picks(singles)
        notify(txt + "\n" + head)


if __name__ == "__main__":
    run()
