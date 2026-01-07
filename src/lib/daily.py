import holidays
import numpy as np
import pandas as pd


class DailyDataProvider:
    """
    Generates structured temporal features from a datetime column
    within a DataFrame — includes calendar info, cyclical encodings,
    and holiday flags.
    """

    def __init__(self, country: str = "US", state: str | None = None, threshold: float = 1e-3):
        """
        Args:
            country: ISO 2-letter country code for holidays (default: US)
            state: Optional state/subdivision (e.g., 'CA' for California)
            threshold: Values of sin/cos smaller than this are set to 0
        """
        self.country = country
        self.state = state
        self.threshold = threshold
        self._holidays = holidays.country_holidays(country, subdiv=state)

    def transform(
        self,
        df: pd.DataFrame,
        datetime_col: str,
    ) -> pd.DataFrame:
        """
        Add temporal feature columns to the provided DataFrame.

        Args:
            df: DataFrame containing a datetime column
            datetime_col: Name of the column with datetime values

        Returns:
            pd.DataFrame with added time-based features
        """
        if datetime_col not in df.columns:
            raise ValueError(f"Column '{datetime_col}' not found in DataFrame")

        out_df = df.copy()
        out_df[datetime_col] = pd.to_datetime(out_df[datetime_col])

        dt = out_df[datetime_col]

        out_df["year"] = dt.dt.year
        out_df["month"] = dt.dt.month
        out_df["day"] = dt.dt.day
        out_df["hour"] = dt.dt.hour
        out_df["day_of_week"] = dt.dt.weekday
        out_df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
        out_df["is_weekend"] = dt.dt.weekday >= 5
        out_df["day_of_year"] = dt.dt.dayofyear
        out_df["is_holiday"] = dt.dt.date.isin(self._holidays)

        # Cyclical encodings for periodic features
        out_df["month_sin"] = np.sin(2 * np.pi * out_df["month"] / 12)
        out_df["month_cos"] = np.cos(2 * np.pi * out_df["month"] / 12)
        out_df["hour_sin"] = np.sin(2 * np.pi * out_df["hour"] / 24)
        out_df["hour_cos"] = np.cos(2 * np.pi * out_df["hour"] / 24)

        # Numerical cleanup: clamp near-zero values
        for col in ["month_sin", "month_cos", "hour_sin", "hour_cos"]:
            out_df.loc[out_df[col].abs() < self.threshold, col] = 0.0

        return out_df