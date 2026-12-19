# wa-pass-forecast

Predict the chance that a Washington mountain pass will have traction tire, chain or closure restrictions in the next 6–48 hours, from historical WSDOT pass reports plus weather forecasts.

The logger records every pass WSDOT reports. Modeling starts with Snoqualmie (I-90), Stevens (US 2), White (US 12) and Blewett (US 97); others (e.g. Manastash Ridge I-82) can be added in `passes.py` once they have history. Features include static pass attributes so one model can share what it learns across passes.

## How it fits together

```
WSDOT pass report API ──► log_passes.py ──► data/raw/pass_log.csv   (restriction history)
Open-Meteo weather    ──► weather.py    ──► data/raw/weather_*.csv  (hourly weather per pass)
                                   │
                         labels.py + features.py
                                   ▼
                     train.py ──► models/*.joblib
                                   ▼
            predict.py + live forecast ──► "Snoqualmie: 62% chance of traction tires required in next 24h"
```

## Restriction ladder (target labels)

| Level | WSDOT wording (roughly) |
|---|---|
| 0 | No restrictions |
| 1 | Traction tires advised |
| 2 | Traction tires required |
| 3 | Chains required on vehicles over 10,000 GVW (passenger cars still just need traction tires) |
| 4 | Chains required on all vehicles except all-wheel drive |
| 5 | Chains required on all vehicles |
| 6 | Closed |

Closures can appear only in WSDOT's road-condition text (e.g. "US 12 White Pass is currently closed ... due to a collision"); these count as level 6 and the cause is recorded (`collision`, `avalanche`, `weather`, `other`). Seasonal closures and "reports have ended for this season" get no label. `labels.load_pass_log()` re-derives all of this from the stored text, so pattern fixes apply to the whole history.

The model predicts, for each horizon (6h, 12h, 24h, 48h), the probability that the **max** level reached in that window is at or above each threshold (≥2, ≥4, 6).

## Data sources

1. **WSDOT Traveler Information API** (live pass reports). Free access code: https://wsdot.wa.gov/traffic/api/
   There's no public history, so `log_passes.py` builds one by polling every 15 minutes (a systemd user timer, see `scripts/systemd/`; the GitHub Actions workflow is a manual backup).
2. **WSDOT records** (historical). Requested from WSDOT South Central Region: the closure log behind the 2024 Snoqualmie Winter Operations Study, and the Mountain Pass Entry system history. Put whatever comes back in `data/raw/wsdot_history/` and write a loader in `labels.py`.
3. **PassConditions.com** (backfill). Each public pass page lists its last ~30 status changes with WSDOT's wording. `passconditions.py` scrapes these politely (HTML pages only; robots.txt disallows `/api/`) into `data/raw/passconditions_transitions.csv`, which is committed because older rows drop off the site. As of Dec 19 2026 this covers Snoqualmie from Dec 3, Stevens from Nov 26, White from Nov 30 and Blewett from Nov 24. Changes within one of its categories (e.g. level 3 to 4, both "chains") aren't recorded. The site keeps a full archive; info@passconditions.com is the contact for asking about it.
4. **Open-Meteo** (weather, no key). The archive API is used for historical weather. For training on what was *forecast* rather than what actually happened, switch to the Historical Forecast API (`historical-forecast-api.open-meteo.com`), which better matches live use.
5. **NWS gridded forecasts** (api.weather.gov, 2.5 km cells within ~500 ft of pass elevation). No history in the API, so `nws.py` logs the next 72 hours for each pass every ~3 hours from the logger workflow into `data/raw/nws/` (committed), including NWS hazards (winter storm warnings, advisories). Archived NWS forecasts exist on AWS (NDFD grids since Apr 2020; National Blend of Models since May 2020). `nbm.py` backfills NBM at each pass (00z/12z runs, 6-hour steps to 48 h: precipitation, snowfall, temperature and its spread, gust, snow level) via byte-range reads of only the needed fields; the Backfill NBM forecasts workflow runs one job per winter and publishes to the `nbm-data` release (`uv run python -m passcast.weather --fetch-release nbm-data`).
6. **WSDOT road-weather stations** (Traveler API `Scanweb`, current only): `wsdot_weather.py` logs stations within 8 km of each pass about hourly into `data/raw/wsdot_weather/` (air temp, precip type/amounts, snow depth, pavement sensors). Historical readings for these stations are archived by Synoptic (MesoWest), which needs an API token.
7. **NWAC stations** (Snoqualmie, Alpental, Stevens, White, Blewett, Mission Ridge): hourly temp, precip, 24h new snow and snow depth at the passes, years of history. The CSV download is behind a bot check, so historical files have to come from a manual download or from NWAC (info@nwac.us).
8. Optional later: NRCS SNOTEL (Stevens Pass, Stampede Pass), NWS Seattle area forecast discussions, NWAC avalanche forecasts.

## Weather data notes (checked Dec 2026)

Downloaded 2017-10-01 to 2026-12-18 for the 13 passes open in winter (`weather-data` release).

- **Complete apart from one gap:** no duplicate hours, and the archive has no missing values. The Historical Forecast data is missing Oct-Dec 2017 for every pass (2.7% of rows), so forecast-based training starts with the 2018-19 season.
- **Snow amounts are biased low.** Oct-May snowfall at Snoqualmie is 80-190 in/season (archive) and 70-140 (historical forecast), against roughly 400 in reality; Stevens is about 2x low. The model grid smooths the terrain, and the snowfall variable uses that terrain to split rain from snow. The historical forecast runs drier than the archive.
- For a tree model a consistent bias matters less than training and live inputs agreeing; the historical forecast and live forecast come from the same models, which is why training should use them. `features.py` also adds `cold_precip` (precipitation while the temperature at pass elevation is at or below 34F) and freezing level above the pass, which don't depend on the model's rain/snow split.
- SNOTEL or station observations would help calibrate the "past weather" side if this bias turns out to hurt.

## Quick start

```bash
# install uv: https://docs.astral.sh/uv/getting-started/installation/
uv sync                                # creates .venv, installs deps + dev group from uv.lock
cp .env.example .env                   # add WSDOT_ACCESS_CODE
uv run python -m passcast.log_passes   # one poll, appends to data/raw/pass_log.csv
# weather: run the "Download weather history" workflow on GitHub, then
uv run python -m passcast.weather --fetch-release
# (or call Open-Meteo directly: --start 2017-10-01 --end 2026-04-30 [--source historical_forecast])
uv run pytest

# add a dependency: uv add <pkg>   (dev-only: uv add --dev <pkg>)
```

## Roadmap

- [x] Get WSDOT access code; start the logger (local systemd timer) so history accumulates this winter
- [ ] Hear back from WSDOT on historical data; write loader
- [ ] Pull 8+ seasons of hourly weather per pass
- [ ] Build labels (max level in next N hours) and features: recent past weather, forecast weather, calendar (weekend, holidays, holiday travel periods), pass attributes (see `features.py` docstring)
- [ ] Baseline: logistic regression; then gradient boosting (LightGBM)
- [ ] Evaluate with season-based splits (train on old winters, test on the latest); check calibration
- [ ] `predict.py` against the live forecast; simple web page or notification

## Data credits

- Weather history: [Open-Meteo](https://open-meteo.com/), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The `weather-data` release redistributes it unchanged apart from format.
- Pass reports and road-weather readings: [WSDOT Traveler Information API](https://wsdot.wa.gov/traffic/api/).
- Forecasts: [National Weather Service](https://www.weather.gov/) (api.weather.gov), public domain.
- Restriction history before our logger started: [PassConditions.com](https://passconditions.com/), whose transition records quote WSDOT's published wording.
