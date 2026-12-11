"""Matplotlib visualization subpackage for NIDS alert analysis."""

from smart_network_sensor.plotting._diagnostics import (
    plot_anomalies,
    plot_conformal_pvalues,
    plot_forecast_benchmark,
)
from smart_network_sensor.plotting._episodes import plot_episodes_overview
from smart_network_sensor.plotting._theme import (
    DARK_THEME_COLORS,
    PLOT_RC,
    SERIES_PALETTE,
    THEME_COLORS,
    ThemeName,
    add_figure_header,
    apply_plot_style,
    plot_theme,
    style_ax,
)
from smart_network_sensor.plotting._timeseries import (
    plot_quantile_fan,
    plot_sid_timeseries,
    plot_training_history,
)

__all__ = [
    "DARK_THEME_COLORS",
    "PLOT_RC",
    "SERIES_PALETTE",
    "THEME_COLORS",
    "ThemeName",
    "add_figure_header",
    "apply_plot_style",
    "plot_anomalies",
    "plot_conformal_pvalues",
    "plot_episodes_overview",
    "plot_forecast_benchmark",
    "plot_quantile_fan",
    "plot_sid_timeseries",
    "plot_theme",
    "plot_training_history",
    "style_ax",
]
