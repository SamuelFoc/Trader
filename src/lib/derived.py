from abc import ABC
from abc import abstractmethod

import numpy as np
import pandas as pd


class DerivedFeature(ABC):
    """Abstract base for all derived feature generators."""

    @abstractmethod
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Takes a DataFrame and returns it with new derived features."""


class DerivedFeatureAggregator:
    """Applies multiple derived feature generators to a DataFrame."""
    def __init__(self, features: list[DerivedFeature]):
        self.features = features

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        enriched_df = df.copy()
        for feature in self.features:
            enriched_df = feature.transform(enriched_df)
        return enriched_df


# -------------------------------------------------------------------------
# -     TIME FEATURES
# -------------------------------------------------------------------------


class LagFeatures(DerivedFeature):
    """Creates lag features for a target column."""
    def __init__(self, target_col: str, lags: list[int]):
        self.target_col = target_col
        self.lags = lags

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().sort_values("timestamp")
        for lag in self.lags:
            df[f"{self.target_col}_lag_{lag}h"] = df[self.target_col].shift(lag)
        return df


class RollingStatsFeature(DerivedFeature):
    """Creates rolling mean/std features for a target column."""
    def __init__(self, target_col: str, windows: list[int]):
        self.target_col = target_col
        self.windows = windows

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().sort_values("timestamp")
        for w in self.windows:
            df[f"{self.target_col}_roll_{w}h_mean"] = (
                df[self.target_col].shift(1).rolling(w).mean()
            )
            df[f"{self.target_col}_roll_{w}h_std"] = (
                df[self.target_col].shift(1).rolling(w).std()
            )
        return df


class DegreeDaysFeature(DerivedFeature):
    """Computes Heating and Cooling Degree Days from temperature."""
    def __init__(self, temp_col: str, base_temp: float = 18.0):
        self.temp_col = temp_col
        self.base_temp = base_temp

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["HDD"] = np.maximum(0, self.base_temp - df[self.temp_col])
        df["CDD"] = np.maximum(0, df[self.temp_col] - self.base_temp)
        return df


class RangeFeature(DerivedFeature):
    """
    Computes range (max - min) between two columns, e.g. temperature or wind.
    Often used to represent intra-day or intra-period variability.
    """
    def __init__(self, col_min: str, col_max: str, new_col_name: str | None = None):
        self.col_min = col_min
        self.col_max = col_max
        self.new_col_name = new_col_name or f"{col_max.replace('_max','')}_range"

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[self.new_col_name] = df[self.col_max] - df[self.col_min]
        return df


class TimeIndexFeature(DerivedFeature):
    """
    Adds a monotonically increasing time index feature.
    Useful to model long-term trend or drift.
    """
    def __init__(self, timestamp_col: str = "timestamp", new_col_name: str = "time_index"):
        self.timestamp_col = timestamp_col
        self.new_col_name = new_col_name

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy().sort_values(self.timestamp_col)
        df[self.new_col_name] = np.arange(len(df))
        return df


# -------------------------------------------------------------------------
# -     WIND FEATURES
# -------------------------------------------------------------------------

class WindShutdownFeature(DerivedFeature):
    """
    Computes only the storm-related shutdown probability.
    """

    def __init__(
        self,
        gust_col: str = "wind_gusts_10m",
        v_cut_out: float = 25.0,
        tau: float = 0.8,
    ):
        self.gust_col = gust_col
        self.v_cut_out = v_cut_out
        self.tau = tau

    def _shutdown_prob(self, v: np.ndarray | pd.Series) -> np.ndarray:
        v_np = np.asarray(v, dtype=float)
        return 1.0 / (1.0 + np.exp(-(v_np - self.v_cut_out) / self.tau))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["wind_shutdown_prob"] = self._shutdown_prob(df[self.gust_col])
        return df


class WindCapacityFeatures(DerivedFeature):
    """
    Computes turbine capacity factor and optionally expected generation (MW).
    """

    def __init__(
        self,
        wind_speed_col: str = "wind_speed_100m",
        capacity_col: str | None = None,  # optional per-plant capacity
        include_expected_gen: bool = False,
        v_cut_in: float = 3.0,
        v_rated: float = 12.0,
        v_cut_out: float = 25.0,
        delta: float = 2.0,
        tau: float = 0.8,
    ):
        self.wind_speed_col = wind_speed_col
        self.capacity_col = capacity_col
        self.include_expected_gen = include_expected_gen
        self.v_cut_in = v_cut_in
        self.v_rated = v_rated
        self.v_cut_out = v_cut_out
        self.delta = delta
        self.tau = tau

    def _capacity_factor(self, v: np.ndarray | pd.Series) -> np.ndarray:
        v_np = np.asarray(v, dtype=float)
        cf = np.zeros_like(v_np)

        mask_ramp = (v_np >= self.v_cut_in) & (v_np < self.v_rated)
        cf[mask_ramp] = ((v_np[mask_ramp] - self.v_cut_in)
                         / (self.v_rated - self.v_cut_in)) ** 3

        mask_flat = (v_np >= self.v_rated) & (v_np < (self.v_cut_out - self.delta))
        cf[mask_flat] = 1.0

        mask_soft = v_np >= (self.v_cut_out - self.delta)
        cf[mask_soft] = 1.0 / (1.0 + np.exp(
            (v_np[mask_soft] - (self.v_cut_out - self.delta)) / self.tau))

        cf[np.isnan(v_np)] = np.nan
        return cf

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["wind_capacity_factor"] = self._capacity_factor(df[self.wind_speed_col])

        if self.include_expected_gen:
            if self.capacity_col is None:
                raise ValueError("capacity_col must be provided when include_expected_gen=True")
            df["wind_expected_generation_mw"] = (
                df["wind_capacity_factor"] * df[self.capacity_col]
            )

        return df