import math
import time
from collections import deque
from datetime import datetime

import openmeteo_requests
import requests_cache
from retry_requests import retry


class WeatherProvider:
    VARIABLE_FACTOR = 2.6
    MAX_RPM = 500
    MAX_RPH = 4900
    DEFAULT_VARIABLES = [
        # Each variable adds VARIABLE_FACTOR to the api
        # call weight factor for 1 year interval.
        "temperature_2m",
        "precipitation",
        "cloud_cover",
        "wind_speed_100m",
        "global_tilted_irradiance",
    ]
    """
    Maximum number of requests per minute is 600!
    """

    def __init__(self, variables: list[str] | None = None, retries: int = 0, cache_dir: str = '.cache'):
        cache_session = requests_cache.CachedSession(cache_dir, expire_after=-1)
        retry_session = retry(cache_session, retries=retries, backoff_factor=0.2)
        self.client = openmeteo_requests.Client(session=retry_session)
        self.api_url = 'https://archive-api.open-meteo.com/v1/archive'
        # API throttling
        self._minute_requests: deque[float] = deque()
        self._hour_requests: deque[float] = deque()

        self.variables = variables if variables else self.DEFAULT_VARIABLES
        self.api_call_factor = len(self.variables) * self.VARIABLE_FACTOR

    def _throttle(self) -> None:
        """
        Enforces API usage limits:
        - MAX_RPM (per 60s)
        - MAX_RPH (per 3600s)

        Each logical request costs `api_call_factor`.
        """
        now = time.time()

        minute_window = 60.0
        hour_window = 3600.0

        while True:
            # --- Evict expired entries ---
            while self._minute_requests and now - self._minute_requests[0] >= minute_window:
                self._minute_requests.popleft()

            while self._hour_requests and now - self._hour_requests[0] >= hour_window:
                self._hour_requests.popleft()

            used_minute = len(self._minute_requests) * self.api_call_factor
            used_hour = len(self._hour_requests) * self.api_call_factor

            # --- Check limits ---
            if (
                used_minute + self.api_call_factor <= self.MAX_RPM
                and used_hour + self.api_call_factor <= self.MAX_RPH
            ):
                break

            # --- Compute minimum sleep needed ---
            sleep_candidates = []

            if self._minute_requests:
                sleep_candidates.append(
                    minute_window - (now - self._minute_requests[0])
                )

            if self._hour_requests:
                sleep_candidates.append(
                    hour_window - (now - self._hour_requests[0])
                )

            sleep_for = max(0.0, min(sleep_candidates))
            time.sleep(sleep_for)
            now = time.time()

        # Record request in both windows
        ts = time.time()
        self._minute_requests.append(ts)
        self._hour_requests.append(ts)

    def fetch(
        self,
        lon: float,
        lat: float,
        start: datetime,
        end: datetime,
    ) -> dict[str, dict[str, float | None]]:
        self._throttle()

        responses = self.client.weather_api(
            url=self.api_url,
            params={
                'latitude': lat,
                'longitude': lon,
                'start_date': start.strftime('%Y-%m-%d'),
                'end_date': end.strftime('%Y-%m-%d'),
                'wind_speed_unit': 'ms',
                'timeformat': 'unixtime',
                'hourly': self.variables,
            },
        )

        hourly = responses[0].Hourly()

        start_ts = hourly.Time()
        step = hourly.Interval()
        n = hourly.Variables(0).ValuesAsNumpy().size

        timestamps = [datetime.fromtimestamp(start_ts + i * step).isoformat() for i in range(n)]

        values = {var: hourly.Variables(i).ValuesAsNumpy() for i, var in enumerate(self.variables)}

        def clean(v: float) -> float | None:
            v = float(v)
            return None if math.isnan(v) else round(v, 2)

        result = {}
        for i, ts in enumerate(timestamps):
            result[ts] = {var: clean(values[var][i]) for var in self.variables}

        return result
