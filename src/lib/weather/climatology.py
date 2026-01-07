import json
from datetime import datetime
from datetime import timedelta
from functools import lru_cache

import numpy as np
import pandas as pd
from attr import asdict
from attr import dataclass
from meteostat import Daily
from meteostat import Stations


@dataclass
class StationInfo:
    id: str
    name: str
    distance_km: float


@dataclass
class AVGWeatherInfo:
    avg_temperature: float | None = None
    avg_max_temperature: float | None = None
    avg_min_temperature: float | None = None
    avg_precipitation: float | None = None
    avg_snowfall: float | None = None
    avg_wind_speed_kmh: float | None = None
    station_info: StationInfo | None = None


class ClimatologyProvider:
    DEFAULT_REQUIRED_COLS = frozenset({"tavg", "tmin", "tmax"})

    def __init__(self, history_years: int = 4, min_coverage: float = 0.7, limit: int = 20, required_cols: set[str] | frozenset[str] | None = None):
        self.history_window = history_years
        self.min_coverage = min_coverage
        self.limit = limit
        self.required_cols = frozenset(required_cols) if required_cols else self.DEFAULT_REQUIRED_COLS

    @staticmethod
    def save_weather_stats_to_json(
        stats: dict[str, dict[datetime, AVGWeatherInfo]],
        path: str,
    ) -> None:
        def serialize_info(info: AVGWeatherInfo) -> dict:
            return {
                "avg_temperature": info.avg_temperature,
                "avg_max_temperature": info.avg_max_temperature,
                "avg_min_temperature": info.avg_min_temperature,
                "avg_precipitation": info.avg_precipitation,
                "avg_snowfall": info.avg_snowfall,
                "avg_wind_speed_kmh": info.avg_wind_speed_kmh,
                "station_info": (
                    asdict(info.station_info)
                    if info.station_info
                    else None
                ),
            }

        out: dict[str, dict[str, dict]] = {}

        for station_id, by_date in stats.items():
            out[station_id] = {}
            for date, info in by_date.items():
                out[station_id][date.isoformat()] = serialize_info(info)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

    @staticmethod
    def _avg(col: pd.Series | None) -> float | None:
        if col is None or col.empty:
            return None

        col = pd.to_numeric(col, errors='coerce')
        if col.notna().sum() == 0:
            return np.nan

        return round(float(col.mean()), 2)

    @staticmethod
    def _test_coverage(col: pd.Series, threshold: float) -> bool:
        return col.notna().mean() >= threshold

    @lru_cache(maxsize=64)
    def _resolve_station_data(self, lat: float, lon: float, start: datetime, end: datetime) -> tuple[StationInfo, pd.DataFrame] | None:
        stations = Stations().nearby(lat, lon).inventory('daily', (start, end)).fetch(self.limit)

        if stations is None or stations.empty:
            return None

        for station_id, row in stations.sort_values('distance').iterrows():
            df = Daily(str(station_id), start, end).fetch()
            if df is None or df.empty:
                continue

            if not self.required_cols.issubset(df.columns):
                continue

            df = df.copy()
            df['month'] = df.index.month
            df['day'] = df.index.day

            station = StationInfo(
                id=str(station_id),
                name=row.get('name'),
                distance_km=round(row['distance'] / 1000, 2),
            )

            return station, df

        return None

    def _stats_for_date(self, station: StationInfo, df: pd.DataFrame, date: datetime) -> AVGWeatherInfo:
        if date.month == 2 and date.day == 29:
            sample = df[(df['month'] == 2) & (df['day'] == 28)]
        else:
            sample = df[(df['month'] == date.month) & (df['day'] == date.day)]

        if sample.empty:
            return AVGWeatherInfo(station_info=station)

        if not all(self._test_coverage(sample[col], self.min_coverage) for col in self.required_cols):
            return AVGWeatherInfo(station_info=station)

        return AVGWeatherInfo(
            avg_temperature=self._avg(sample.get('tavg')),
            avg_max_temperature=self._avg(sample.get('tmax')),
            avg_min_temperature=self._avg(sample.get('tmin')),
            avg_precipitation=self._avg(sample.get('prcp')),
            avg_snowfall=self._avg(sample.get('snow')),
            avg_wind_speed_kmh=self._avg(sample.get('wspd')),
            station_info=station,
        )

    def single_date_stats(self, lat: float, lon: float, date: datetime) -> AVGWeatherInfo | None:
        history_start = date.replace(year=date.year - self.history_window)
        history_end = date.replace(year=date.year - 1)

        station_data = self._resolve_station_data(lat, lon, history_start, history_end)

        if station_data is None:
            return None

        station, df = station_data
        return self._stats_for_date(station, df, date)

    def date_range_stats(self, lat: float, lon: float, start: datetime, end: datetime) -> dict[datetime, AVGWeatherInfo]:
        history_start = start.replace(year=start.year - self.history_window)
        history_end = end.replace(year=end.year - 1)
        station_data = self._resolve_station_data(lat, lon, history_start, history_end)

        if station_data is None:
            return {d: AVGWeatherInfo() for d in pd.date_range(start, end)}

        station, df = station_data

        results: dict[datetime, AVGWeatherInfo] = {}
        current = start
        while current <= end:
            results[current] = self._stats_for_date(station, df, current)
            current += timedelta(days=1)
        return results
