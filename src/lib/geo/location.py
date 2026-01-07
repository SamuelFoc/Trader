from dataclasses import dataclass


@dataclass
class City:
    name: str
    long: float
    lat: float
    state: str
    eia_region: str
    population: int


@dataclass
class Turbine:
    id: str
    long: float
    lat: float
    capacity: float | None
    hub_height: float | None
    rotor_d: float | None
    swept_area: float | None
    total_height: float | None


@dataclass
class PowerPlant:
    id: str
    project_name: str
    state: str
    long: float
    lat: float


@dataclass
class WindPowerPlant(PowerPlant):
    num_turbines: int
    capacity: float
    turbines: list[Turbine]

@dataclass
class SolarPowerPlant(PowerPlant):
    area: float
    azimuth: float
    tilt: float
    cap_ac: float
    cap_dc: float
    has_battery: bool


@dataclass
class Region:
    code: str
    cities: list[City]
    wpp_list: list[WindPowerPlant]
