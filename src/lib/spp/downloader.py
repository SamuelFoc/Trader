from typing import Any

import pandas as pd
import requests


class SPPDataDownloader:
    """
    Fetches solar power plants or project data from the USGS USWTDB API.
    """
    def __init__(self):
        self.base_url = "https://energy.usgs.gov/api/uswtdb/v1/projects"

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
        query = self._build_query(p_state=state, **filters)
        url = f"{self.base_url}{query}"

        if verbose:
            print(f"Fetching: {url}")

        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        df = pd.DataFrame(data)
        df = df[['case_id', 'p_state', 'p_name', 'xlong', 'ylat', 'p_area', 'p_azimuth', 'p_tilt', 'p_battery', 'p_cap_ac', 'p_cap_dc']]

        df = df.rename(columns={
            'case_id': 'id',
            'p_state': 'state',
            'p_name': 'project_name',
            'long': 'xlong',
            'lat': 'ylat',
            'p_area': 'area',
            'p_azimuth': 'azimuth',
            'p_tilt': 'tilt',
            'p_battery': 'has_battery',
            'p_cap_ac': 'cap_ac',
            'p_cap_dc': 'cap_dc',
        })

        if verbose:
            print(f"✅ Retrieved {len(df)} records.")

        return df
