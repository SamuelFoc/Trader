import asyncio
from datetime import datetime
from datetime import timedelta

import aiohttp
import pandas as pd


class ElectricityLoadDataProvider:
    """
    Async Electricity Load Data fetcher for EIA v2 API (EIA-930)
    with pagination and rate limiting.
    """

    BASE_URL = "https://api.eia.gov/v2/electricity/rto/region-sub-ba-data/data/"

    def __init__(
        self,
        api_key: str,
        region_ticker: str,
        max_concurrent: int = 5,
        requests_per_minute: int = 60,
    ):
        """
        :param api_key: Your EIA API key
        :param region_ticker: ISO/RTO parent ticker (e.g. CISO, ERCO, NYIS)
        :param max_concurrent: Max number of simultaneous requests
        :param requests_per_minute: Throttle rate to avoid API blocking
        """
        self.api_key = api_key
        self.region_ticker = region_ticker.upper()
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.min_delay = 60 / requests_per_minute  # seconds/request

    @staticmethod
    def _format_datetime(dt):
        if dt is None:
            return None
        if isinstance(dt, datetime):
            return dt.strftime("%Y-%m-%dT%H")
        if isinstance(dt, str):
            try:
                parsed = datetime.fromisoformat(dt.replace(" ", "T"))
                return parsed.strftime("%Y-%m-%dT%H")
            except ValueError:
                raise ValueError(f"Invalid datetime string format: {dt}")
        raise TypeError(f"Expected datetime or str, got {type(dt).__name__}")

    async def _fetch_page(self, session, params, offset):
        """
        Fetch one page of EIA data.
        """
        params = params.copy()
        params["offset"] = offset

        async with self.semaphore:
            await asyncio.sleep(self.min_delay)  # crude rate limiter
            async with session.get(self.BASE_URL, params=params, timeout=30) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"EIA API error {resp.status}: {text}")
                js = await resp.json()
                return js.get("response", {}).get("data", [])

    async def _fetch_all_pages(self, params):
        """
        Fetch all pages asynchronously.
        """
        async with aiohttp.ClientSession() as session:
            # Get first page to determine total size
            first_batch = await self._fetch_page(session, params, 0)
            all_data = list(first_batch)

            if not first_batch:
                return all_data

            # Estimate how many more pages might exist
            length = params["length"]
            next_offset = length

            tasks = []
            while len(first_batch) == length:
                tasks.append(self._fetch_page(session, params, next_offset))
                next_offset += length
                if len(tasks) >= 20:  # safety stop for insane loops
                    break

            # Gather concurrently
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in results:
                if isinstance(r, list):
                    all_data.extend(r)
                elif isinstance(r, Exception):
                    print(f"Warning: {r}")

            return all_data

    async def fetch_data(self, subba_ticker: str | None = None, start=None, end=None) -> pd.DataFrame:
        """
        Fetch hourly electricity demand for a region or optionally a sub-balancing area.
        """
        params = {
            "api_key": self.api_key,
            "frequency": "hourly",
            "data[0]": "value",
            "facets[parent][]": self.region_ticker,
            "sort[0][column]": "period",
            "sort[0][direction]": "desc",
            "offset": 0,
            "length": 5000,
        }

        if subba_ticker:
            params["facets[subba][]"] = subba_ticker.upper()

        if start:
            params["start"] = self._format_datetime(start)
        if end:
            params["end"] = self._format_datetime(end + timedelta(days=1))

        data = await self._fetch_all_pages(params)

        if not data:
            sub_label = f":{subba_ticker}" if subba_ticker else ""
            raise ValueError(f"No data returned for {self.region_ticker}{sub_label}")

        df = pd.DataFrame(data)

        rename_map = {
            "period": "timestamp",
            "subba": "subba_ticker",
            "subba-name": "subba_name",
            "value": "demand_mwh",
            "value-units": "units",
            "parent": "region_ticker",
            "parent-name": "region_name",
        }
        df.rename(columns=rename_map, inplace=True)

        keep = ["timestamp", "subba_ticker", "region_ticker", "demand_mwh"]
        df = df[[c for c in keep if c in df.columns]]

        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["demand_mwh"] = pd.to_numeric(df["demand_mwh"], errors="coerce")

        df = df.sort_values("timestamp").drop_duplicates(subset="timestamp")
        df = df.set_index("timestamp").asfreq("h")
        df["demand_mwh"] = df["demand_mwh"].interpolate()
        df.reset_index(inplace=True)

        return df