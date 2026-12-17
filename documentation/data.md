# Data

Where the data comes from, which stations and trains are used, and what the data cannot show. Back to the [README](../README.md).

## Data

| Source | Content | Access | License |
| --- | --- | --- | --- |
| [piebro/deutsche-bahn-data](https://huggingface.co/datasets/piebro/deutsche-bahn-data) (Hugging Face) | Planned and actual times of all stops, one Parquet file per month (`monthly_processed_data/data-YYYY-MM.parquet`), from July 2024 | free, no sign-up | Data CC BY 4.0 (source: Deutsche Bahn), code MIT |
| [Open-Meteo Previous Runs API](https://open-meteo.com/en/docs/previous-runs-api) | Weather forecasts made the day before, per station and hour, from January 2024. Cached per month in `data/raw/weather/`. | free, no API key, non-commercial | CC BY 4.0 |
| [`holidays`](https://pypi.org/project/holidays/) (Python package) | Public holidays per federal state | offline | MIT |
| [DB StaDa API](https://developers.deutschebahn.com/) | Station name, category, federal state and coordinates per EVA number, stored in `config/stations.csv` | free API key | see DB API Marketplace |
| [OpenHolidays API](https://www.openholidaysapi.org/en/) | School holidays per federal state (planned, not used yet) | free | see website |

**How the rail dataset is built:** According to its [GitHub README](https://github.com/piebro/deutsche-bahn-data), a GitHub Actions job queries the DB Timetables API four times a day (endpoints `plan` and `fchg`) and turns the raw responses into tables once a month.

**Coverage:** Until 2025-11-02 only the largest stations were collected, after that all of them. This project is limited to those 110 large stations (134 EVA numbers), so the history from July 2024 on is consistent.

**Weather without leakage:** For training we use the forecast that was made the day before (Open-Meteo `_previous_day1`), not the observed weather. This way the model sees the same information in training as it will in production.

**Plan B:** If the dataset is discontinued, the project collects the data itself through the [DB Timetables API](https://developers.deutschebahn.com/) with a free key. Scraping bahn.de is not an option.

## Stations

`config/stations.csv` lists every EVA number that appears in the dataset before the coverage change (146 in total). Each one was looked up in the DB StaDa API for name, category, federal state and coordinates.

- **134 EVA numbers** are rail stations known to StaDa (`collect = true`). They belong to **110 stations**: many large stations have a separate EVA number for their S-Bahn level, Berlin Hbf even has three.
- **12 EVA numbers** are bus stations or tram stops without a StaDa entry (`collect = false`).

| Column | Source | Meaning | Example |
| --- | --- | --- | --- |
| `eva` | dataset | EVA number: DB's ID of a stopping point, with a leading `0` as in the dataset. One station can have several. | `08000207` |
| `xml_station_name` | dataset | Most common name the Timetables API uses for this EVA number. Differs per level of a station. | `Berlin Hbf (S-Bahn)` |
| `n_stops` | dataset | Number of stop records (rows) for this EVA number in the 16 months before 2025-11 | `583068` |
| `n_months` | dataset | In how many of these 16 months the EVA number appears | `16` |
| `stada_name` | StaDa | Official station name, the same for all EVA numbers of one station | `Berlin Hauptbahnhof` |
| `category` | StaDa | DB station category from 1 (largest stations) to 7 (smallest) | `1` |
| `federal_state` | StaDa | Federal state, used for public holidays | `Nordrhein-Westfalen` |
| `lat`, `lon` | StaDa | Coordinates of this EVA number, used for weather and the map | `50.94303`, `6.958729` |
| `is_main_eva` | StaDa | Whether this is the main EVA number of the station | `true` |
| `collect` | derived | `true` if StaDa knows the EVA number: it is a rail station that we collect and model | `true` |

`notebooks/02_station_map.ipynb` draws the stations on an interactive map, coloured by their share of late arrivals. You can filter by train type group and by single train types.

## Train type groups

`train_type` in the data is often an operator brand (`NX` = National Express, `VIA`, `HLB` = Hessische Landesbahn), not a product. Brands also change over time: from 2025-11 on, some lines that were `RE` before appear as `NX`. The data contains 209 different values at our stations, most of them typos and replacement buses with only a few stops.

`config/train_type_groups.csv` maps each train type to one group:

| Group | Train types | Share of arrivals (2024-07 to 2026-09) |
| --- | --- | --- |
| `s_bahn` | 9, e.g. S, SBH (S-Bahn Hannover), AVG (Karlsruhe) | 46.3 % |
| `regional` | 43, e.g. RE, RB, IRE, NX, VIA, HLB, MEX | 39.6 % |
| `long_distance` | 18, e.g. ICE, IC, EC, NJ, FLX, TGV | 12.3 % |
| `exclude` | Bus (no real-time data: 86 % of arrivals exactly on time), CBG | 1.8 % |

- Only train types with at least 1,000 arrivals are mapped. They cover 99.987 % of all arrivals. The remaining 137 types (0.013 %) are treated as unmapped and left out.
- Operators were assigned by their most common line (`line_number`), e.g. `SWE` → `s_bahn` because its most common line is S2. Operators that run both S-Bahn and regional lines are therefore simplified. The `note` column explains every non-obvious choice.
- **Why groups instead of raw train types:** the group stays stable when an operator changes its brand, and it allows evaluating the model per group. The S-Bahn makes up almost half of all arrivals, so an overall metric alone would mostly describe the S-Bahn.
- **Check:** `data/validate.py` warns when more than 0.5 % of a new month's arrivals have a train type that is not in the file, so brand changes are noticed instead of silently dropping trains.

## Getting the data

All commands run from the repository root. For the usual monthly steps, `make data MONTH=YYYY-MM` is enough (see [Quickstart](../README.md#quickstart)).

```bash
# 1. Monthly files from Hugging Face (about 5 GB for 2024-07 to 2026-09)
uv run python -m db_delay_mlops.data.download --start 2024-07 --end 2026-09

# 2. Station list (needs a DB API key in .env and the months before 2025-11 from step 1)
uv run python -m db_delay_mlops.data.stations

# 3. Own collection of raw data: current changes + plan of the next hour (needs a DB API key)
uv run python -m db_delay_mlops.data.collect run
```

The DB API key goes into a `.env` file that is never committed:

```
DB_CLIENT_ID=...
DB_API_KEY=...
```

The download pins the dataset to a fixed Hugging Face commit, so a repeated download returns the same files.

Weather data needs no command: `add_weather` fetches every missing month from Open-Meteo on first use and caches it in `data/raw/weather/`. The free API allows 600 calls per minute, 5,000 per hour and 10,000 per day; one month for all 110 stations costs about 220 calls.

## Coverage and limitations

- **Only 110 large stations.** Predictions only cover arrivals at these stations. Smaller stations have been in the data only since November 2025 and have few stops, which is not enough for a fair test.
- **Not representative of DB as a whole.** Large hubs collect delays from many directions. At our stations 20–24 % of arrivals are at least 6 minutes late (2024-07 to 2026-09), while across all stations in September 2026 it was about 16 %.
- **Cancellations are excluded from the target.** About 4 % of planned arrivals at our stations are cancelled (3.9–4.6 % in 2024-07, 2025-01 and 2026-09). Cancellations cluster on chaotic days (storms, strikes), so the remaining data looks better than reality. The cancellation share is therefore tracked separately in monitoring. A three-class target (on time / late / cancelled) is possible future work.
- **"Actual" times are the last reported times**, not measured arrivals. If a delay was never captured by a snapshot of the `fchg` endpoint, the stop keeps its planned time and looks on time.
- **Minute resolution.** Delays are only known in whole minutes, so stops near the 6-minute threshold are uncertain.
- **Weather only at the station of arrival.** A storm 200 km earlier on the route of an ICE is not seen by the model.
- **Weather is a forecast.** It can be wrong; that is intended, because production has the same uncertainty.
- **Regional holidays below state level are not covered**, e.g. the Augsburger Friedensfest or Assumption Day only in parts of Bavaria.
- **Train type groups are simplified.** Operators that run both S-Bahn and regional lines were assigned by their most common line.
- **Correlation is not causation.** The findings above describe associations in the data; confounders such as the time of day can create or hide effects.
