import json
from dataclasses import asdict
from pathlib import Path
from typing import Self

import pandas as pd

from lib.geo.location import SolarPowerPlant


class SPPDataProvider:
    """Handles serialization/deserialization and construction of SolarPowerPlant data."""

    def __init__(self, plants: list[SolarPowerPlant]):
        self._plants = plants

    @property
    def data(self) -> list[SolarPowerPlant]:
        """Return the list of SolarPowerPlant objects."""
        return self._plants

    @classmethod
    def from_json(cls, json_path: str) -> Self:
        """Load SolarPowerPlant objects from a JSON file."""
        with open(json_path, "r") as f:
            data = json.load(f)

        plants = []
        for plant_data in data:
            plant = SolarPowerPlant(
                id=plant_data["id"],
                project_name=plant_data["project_name"],
                state=plant_data["state"],
                long=plant_data['long'],
                lat=plant_data['lat'],
                area=plant_data["area"],
                azimuth=plant_data["azimuth"],
                tilt=plant_data['tilt'],
                has_battery=bool(plant_data['has_battery']),
                cap_dc=plant_data['cap_dc'],
                cap_ac=plant_data['cap_ac'],
            )
            plants.append(plant)

        return cls(plants)

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> Self:
        """Build SolarPowerPlant objects from a pandas DataFrame."""
        return cls([
            SolarPowerPlant(
                id=row.id,
                project_name=row.project_name,
                state=row.state,
                long=row.xlong,
                lat=row.ylat,
                area=row.area,
                azimuth=row.azimuth,
                tilt=row.tilt,
                has_battery=bool(row.has_battery),
                cap_dc=row.cap_dc,
                cap_ac=row.cap_ac,
            )
            for _, row in df.iterrows()
        ])

    def to_json(self, out_path: str, indent: int | None = 2) -> None:
        """Serialize current WindPowerPlant list to JSON and write to a file."""
        path = Path(out_path)
        data = [asdict(p) for p in self._plants]
        with path.open('w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent)
