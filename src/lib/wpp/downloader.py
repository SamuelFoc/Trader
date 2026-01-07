from typing import Any

import pandas as pd
import requests


class WPPDataDownloader:
    """
    Fetches wind turbine or project data from the USGS USWTDB API.
    """
    def __init__(self):
        self.base_url = "https://energy.usgs.gov/api/uswtdb/v1/turbines"

    def _build_query(self, **params) -> str:
        """Build the query string for the API request."""
        query_parts = []
        for key, value in params.items():
            if value is not None:
                query_parts.append(f"{key}=eq.{value}")
        query = "&".join(query_parts)
        return f"?&{query}" if query else ""

    def fetch(self, state: str | None = None, verbose: bool = True, **filters: dict[str, Any]) -> pd.DataFrame:
        """
        Fetch turbine data from the USWTDB API with optional filters.
        Returns a pandas DataFrame.
        """
        query = self._build_query(t_state=state, **filters)
        url = f"{self.base_url}{query}"

        if verbose:
            print(f"Fetching: {url}")

        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        df = pd.DataFrame(data)
        df = df[['case_id', 't_state', 'p_name', 'xlong', 'ylat', 'p_tnum', 'p_cap', 't_cap', 't_hh', 't_rd', 't_rsa', 't_ttlh']]

        df = df.rename(columns={
            'case_id': 'id',
            't_state': 'state',
            'p_name': 'project_name',
            'long': 'xlong',
            'lat': 'ylat',
            'p_tnum': 'num_turbines',
            'p_cap': 'capacity',          # plant-level capacity
            't_cap': 'turbine_capacity',  # turbine-level, will map to Turbine.capacity
            't_hh': 'hub_height',
            't_rd': 'rotor_d',
            't_rsa': 'swept_area',
            't_ttlh': 'total_height',
        })

        if verbose:
            print(f"✅ Retrieved {len(df)} records.")

        return df
