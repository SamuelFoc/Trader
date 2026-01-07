import json
import math
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from lib.geo.location import Turbine
from lib.geo.location import WindPowerPlant


class WPPDataProvider:
    """Handles serialization/deserialization and construction of WindPowerPlant data."""

    def __init__(self, plants: list[WindPowerPlant]):
        self._plants = plants

    @property
    def data(self) -> list[WindPowerPlant]:
        """Return the list of WindPowerPlant objects."""
        return self._plants

    @classmethod
    def from_json(cls, json_path: str) -> "WPPDataProvider":
        """Load WindPowerPlant objects from a JSON file."""
        with open(json_path, "r") as f:
            data = json.load(f)

        plants = []
        for plant_data in data:
            turbines = [
                Turbine(**t_data)
                for t_data in plant_data.get("turbines", [])
            ]
            plant = WindPowerPlant(
                project_name=plant_data["project_name"],
                state=plant_data["state"],
                long=round(sum(x.long for x in turbines) / len(turbines), 4),
                lat=round(sum(x.lat for x in turbines) / len(turbines), 4),
                num_turbines=plant_data["num_turbines"],
                capacity=plant_data["capacity"],
                turbines=turbines,
            )
            plants.append(plant)

        return cls(plants)

    @classmethod
    def from_df(cls, df: pd.DataFrame) -> "WPPDataProvider":
        """Build WindPowerPlant objects from a pandas DataFrame."""
        plants = []
        for (project_name, state), group in df.groupby(["project_name", "state"]):
            turbines = []
            for _, row in group.iterrows():
                turbines.append(
                    Turbine(
                        id=str(row["id"]),
                        long=float(row["xlong"]),
                        lat=float(row["ylat"]),
                        capacity=(
                            float(row["turbine_capacity"])
                            if not math.isnan(row["turbine_capacity"])
                            else None
                        ),
                        hub_height=(
                            float(row["hub_height"])
                            if not math.isnan(row["hub_height"])
                            else None
                        ),
                        rotor_d=(
                            float(row["rotor_d"])
                            if not math.isnan(row["rotor_d"])
                            else None
                        ),
                        swept_area=(
                            float(row["swept_area"])
                            if not math.isnan(row["swept_area"])
                            else None
                        ),
                        total_height=(
                            float(row["total_height"])
                            if not math.isnan(row["total_height"])
                            else None
                        ),
                    ),
                )

            plant = WindPowerPlant(
                project_name=project_name,
                state=state,
                long=round(sum(x.long for x in turbines) / len(turbines), 4),
                lat=round(sum(x.lat for x in turbines) / len(turbines), 4),
                num_turbines=int(group.iloc[0]["num_turbines"]),
                capacity=float(group.iloc[0]["capacity"]),
                turbines=turbines,
            )
            plants.append(plant)
        return cls(plants)

    def to_json(self, out_path: str, indent: int | None = 2) -> None:
        """Serialize current WindPowerPlant list to JSON and write to a file."""
        path = Path(out_path)
        data = [asdict(p) for p in self._plants]
        with path.open('w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent)
