from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from zoneinfo import ZoneInfo

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.conformal import ConformalConfig, detect_conformal_anomalies
from smart_network_sensor.correlation import correlate_episodes, score_alert_risk
from smart_network_sensor.model import LSTMForecaster, QuantileForecast, TrainingResult
from smart_network_sensor.plotting import (
    DARK_THEME_COLORS,
    PLOT_RC,
    SERIES_PALETTE,
    THEME_COLORS,
    add_figure_header,
    apply_plot_style,
    plot_anomalies,
    plot_conformal_pvalues,
    plot_episodes_overview,
    plot_forecast_benchmark,
    plot_quantile_fan,
    plot_sid_timeseries,
    plot_theme,
    plot_training_history,
    style_ax,
)
from smart_network_sensor.reporting import summarize_escalation


def _date_range(
    start: datetime,
    periods: int,
    *,
    tz: str | None = None,
) -> pl.Series:
    if periods == 0:
        return pl.Series("Date", [], dtype=pl.Datetime("us", time_zone=tz))
    if tz is not None:
        zone = ZoneInfo(tz)
        values = [start.replace(tzinfo=zone) + timedelta(hours=i) for i in range(periods)]
        return pl.Series("Date", values, dtype=pl.Datetime("us", time_zone=tz))
    return pl.Series(
        "Date",
        [start + timedelta(hours=i) for i in range(periods)],
        dtype=pl.Datetime("us"),
    )


@pytest.fixture(autouse=True)
def _headless_matplotlib() -> Iterator[None]:
    matplotlib.use("Agg")
    leaked: list[int] = []
    with plt.rc_context():
        try:
            yield
        finally:
            leaked = list(plt.get_fignums())
            plt.close("all")
    assert leaked == []


def _make_training_result(
    *,
    train_losses: list[float],
    val_losses: list[float],
    epochs_run: int | None = None,
) -> TrainingResult:
    resolved_epochs = len(train_losses) if epochs_run is None else epochs_run
    best_loss = min(val_losses) if val_losses else (min(train_losses) if train_losses else 0.0)
    return TrainingResult(
        model=LSTMForecaster(n_features=1, neurons=4),
        train_losses=train_losses,
        val_losses=val_losses,
        epochs_run=resolved_epochs,
        best_loss=best_loss,
    )


def _fig_texts(fig: Figure) -> list[str]:
    return [text.get_text() for text in fig.texts]


def test_apply_plot_style_applies_rc_params() -> None:
    assert len(SERIES_PALETTE) >= 5
    assert THEME_COLORS["canvas"] == "#FFFFFF"

    original_cycle = plt.rcParams["axes.prop_cycle"]
    original_dpi = plt.rcParams["figure.dpi"]
    original_top_spine = plt.rcParams["axes.spines.top"]

    with plt.rc_context():
        apply_plot_style()
        rc_view = cast(dict[str, Any], plt.rcParams)
        for key, expected_value in PLOT_RC.items():
            if key == "figure.figsize":
                assert list(rc_view[key]) == pytest.approx(list(expected_value))
            else:
                assert rc_view[key] == expected_value

    assert plt.rcParams["axes.prop_cycle"] == original_cycle
    assert plt.rcParams["figure.dpi"] == original_dpi
    assert plt.rcParams["axes.spines.top"] == original_top_spine

    with plot_theme("dark"):
        assert plt.rcParams["figure.facecolor"] == DARK_THEME_COLORS["canvas"]
        fig_dark, ax_dark = plt.subplots(constrained_layout=True)
        try:
            style_ax(ax_dark)
            add_figure_header(fig_dark, "Dark Title", "Dark subtitle", kicker="Dark", footer="Meta")
            fig_dark.canvas.draw()
            assert fig_dark.patch.get_facecolor()[:3] == pytest.approx(
                matplotlib.colors.to_rgb(DARK_THEME_COLORS["canvas"])
            )
        finally:
            plt.close(fig_dark)

    assert plt.rcParams["figure.facecolor"] != DARK_THEME_COLORS["canvas"]

    with pytest.raises(ValueError, match="theme"):
        apply_plot_style(cast(Any, "sepia"))
    with pytest.raises(ValueError, match="theme"), plot_theme(cast(Any, "sepia")):
        pass


def test_plot_sid_timeseries_log_and_linear_scales() -> None:
    dates = _date_range(datetime(2020, 1, 1), 5)
    df = pl.DataFrame(
        {
            "Date": dates,
            "100": [0.0, 2.0, 10.0, 4.0, 0.0],
            "200": [1.0, 0.0, 3.0, 0.0, 2.0],
        }
    )

    fig_log = plot_sid_timeseries(
        df,
        title="Timeseries per SID (logarithmic scale)",
        log_scale=True,
        figsize=(12.0, 3.5),
    )
    try:
        assert isinstance(fig_log, Figure)
        fig_log.canvas.draw()
        ax = fig_log.axes[0]
        assert "Timeseries per SID (logarithmic scale)" in _fig_texts(fig_log)
        assert ax.get_yscale() == "log"
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
        assert len(ax.lines) == 2
        assert not fig_log.legends
        assert tuple(fig_log.get_size_inches()) == pytest.approx((12.0, 3.5))
    finally:
        plt.close(fig_log)

    df_non_positive = pl.DataFrame({"Date": dates, "100": [-2.0, 0.0, 0.0, -1.0, 0.0]})
    fig_linear = plot_sid_timeseries(
        df_non_positive,
        title="Linear Series",
        log_scale=False,
    )
    try:
        assert isinstance(fig_linear, Figure)
        fig_linear.canvas.draw()
        ax = fig_linear.axes[0]
        assert "Linear Series" in _fig_texts(fig_linear)
        assert ax.get_yscale() == "linear"
        assert len(ax.lines) == 1
        assert tuple(fig_linear.get_size_inches()) == pytest.approx((11.6, 5.0))
    finally:
        plt.close(fig_linear)

    # Single-row Datetime column should render without Matplotlib singular xlim warning.
    single_row = pl.DataFrame({"Date": dates[:1], "100": [5.0]})
    fig_single = plot_sid_timeseries(single_row, title="Single Point", log_scale=True)
    try:
        assert isinstance(fig_single, Figure)
        fig_single.canvas.draw()
        assert fig_single.axes[0].get_yscale() == "log"
    finally:
        plt.close(fig_single)

    # Frame without a Date column falls back to a positional x-axis.
    no_date_df = pl.DataFrame({"100": [1.0, 2.0]})
    fig_no_date = plot_sid_timeseries(no_date_df, title="Positional", log_scale=False)
    try:
        fig_no_date.canvas.draw()
        assert len(fig_no_date.axes[0].lines) == 1
    finally:
        plt.close(fig_no_date)


def test_plot_sid_timeseries_rejects_empty_and_non_positive_log_data() -> None:
    empty_rows = pl.DataFrame(schema={"Date": pl.Datetime("us"), "100": pl.Float64})
    with pytest.raises(ValueError, match="df must not be empty"):
        plot_sid_timeseries(empty_rows, title="Empty")

    empty_cols = pl.DataFrame({"Date": _date_range(datetime(2020, 1, 1), 3)})
    with pytest.raises(ValueError, match="df must not be empty"):
        plot_sid_timeseries(empty_cols, title="No Columns")

    non_numeric = pl.DataFrame({"Date": _date_range(datetime(2020, 1, 1), 2), "100": ["a", "b"]})
    with pytest.raises(ValueError, match="numeric"):
        plot_sid_timeseries(non_numeric, title="Bad Dtype")

    dates = _date_range(datetime(2020, 1, 1), 3)
    for bad_values in (
        [0.0, 0.0, 0.0],
        [-5.0, -1.0, 0.0],
        [float("nan"), float("nan"), float("nan")],
        [float("inf"), 0.0, -1.0],
    ):
        bad_df = pl.DataFrame({"Date": dates, "100": bad_values})
        with pytest.raises(ValueError, match="log scale"):
            plot_sid_timeseries(bad_df, title="Non-positive", log_scale=True)

    null_dates = pl.Series(
        "Date",
        [datetime(2020, 1, 1, 0), None, datetime(2020, 1, 1, 2)],
        dtype=pl.Datetime("us"),
    )
    null_only_positive = pl.DataFrame({"Date": null_dates, "100": [0.0, 5.0, 0.0]})
    with pytest.raises(ValueError, match="log scale"):
        plot_sid_timeseries(null_only_positive, title="Null Date Positive", log_scale=True)

    inf_dates = pl.Series("Date", [0.0, float("inf"), float("-inf")], dtype=pl.Float64)
    inf_only_positive = pl.DataFrame({"Date": inf_dates, "100": [0.0, 5.0, 3.0]})
    with pytest.raises(ValueError, match="log scale"):
        plot_sid_timeseries(inf_only_positive, title="Inf Date Positive", log_scale=True)


def test_frame_plotters_reject_non_real_column_dtypes() -> None:
    dt_col = _date_range(datetime(2020, 1, 1), 2)
    bad_frames = [
        pl.DataFrame({"Date": dt_col, "100": _date_range(datetime(2020, 1, 1), 2)}),
        pl.DataFrame({"Date": dt_col, "100": _date_range(datetime(2020, 1, 1), 2, tz="UTC")}),
        pl.DataFrame({"Date": dt_col, "100": [timedelta(hours=1), timedelta(hours=2)]}),
    ]
    for bad_frame in bad_frames:
        with pytest.raises(ValueError, match="real numeric"):
            plot_sid_timeseries(bad_frame, title="Bad Column", log_scale=False)
        with pytest.raises(ValueError, match="real numeric"):
            plot_anomalies(bad_frame, {})


@pytest.mark.parametrize(
    "bad_figsize",
    [
        (0.0, 4.0),
        (16.0, 0.0),
        (-4.0, 4.0),
        (16.0, -1.0),
        (float("nan"), 4.0),
        (16.0, float("inf")),
        (float("-inf"), 4.0),
        (True, 4.0),
        (16.0, False),
        (16.0,),
        (16.0, 4.0, 2.0),
    ],
)
def test_plot_helpers_reject_invalid_figsize(bad_figsize: Any) -> None:
    dates = _date_range(datetime(2020, 1, 1), 3)
    actual = pl.DataFrame({"Date": dates, "100": [1.0, 2.0, 3.0]})
    result = _make_training_result(train_losses=[0.5, 0.3], val_losses=[])
    figsize_arg = cast(tuple[float, float], bad_figsize)

    with pytest.raises(ValueError, match="figsize"):
        plot_sid_timeseries(actual, title="Test", figsize=figsize_arg)
    with pytest.raises(ValueError, match="figsize"):
        plot_training_history(result, figsize=figsize_arg)
    with pytest.raises(ValueError, match="figsize"):
        plot_anomalies(actual, {}, figsize=figsize_arg)


def test_plot_training_history_with_and_without_validation_losses() -> None:
    result_with_val = _make_training_result(
        train_losses=[0.5, 0.3, 0.2],
        val_losses=[0.55, 0.35, 0.25],
        epochs_run=3,
    )
    fig_val = plot_training_history(result_with_val, figsize=(10.0, 3.0))
    try:
        assert isinstance(fig_val, Figure)
        fig_val.canvas.draw()
        ax = fig_val.axes[0]
        header_texts = _fig_texts(fig_val)
        assert "LSTM Training Loss" in header_texts
        assert any("epoch 3" in text for text in header_texts)
        assert ax.get_xlabel() == "Epoch"
        assert ax.get_ylabel() == "MAE Loss"
        assert all(float(tick).is_integer() for tick in ax.get_xticks())
        assert len(ax.lines) == 2
        np.testing.assert_allclose(np.asarray(ax.lines[0].get_xdata(), dtype=np.float64), [1, 2, 3])
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata(), dtype=np.float64), [0.5, 0.3, 0.2]
        )
        np.testing.assert_allclose(
            np.asarray(ax.lines[1].get_ydata(), dtype=np.float64), [0.55, 0.35, 0.25]
        )
        assert len(fig_val.legends) == 1
        assert [text.get_text() for text in fig_val.legends[0].get_texts()] == [
            "Train loss",
            "Validation loss",
        ]
        assert tuple(fig_val.get_size_inches()) == pytest.approx((10.0, 3.0))
    finally:
        plt.close(fig_val)

    result_train_only = _make_training_result(
        train_losses=[0.4, 0.25],
        val_losses=[],
        epochs_run=2,
    )
    fig_train = plot_training_history(result_train_only)
    try:
        assert isinstance(fig_train, Figure)
        fig_train.canvas.draw()
        ax = fig_train.axes[0]
        assert any("epoch 2" in text for text in _fig_texts(fig_train))
        assert all(float(tick).is_integer() for tick in ax.get_xticks())
        assert len(ax.lines) == 1
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata(), dtype=np.float64), [0.4, 0.25]
        )
        assert len(fig_train.legends) == 1
        assert [text.get_text() for text in fig_train.legends[0].get_texts()] == ["Train loss"]
    finally:
        plt.close(fig_train)


def test_plot_training_history_rejects_invalid_losses() -> None:
    empty_result = _make_training_result(train_losses=[], val_losses=[], epochs_run=0)
    with pytest.raises(ValueError, match="train_losses must not be empty"):
        plot_training_history(empty_result)

    nan_train = _make_training_result(train_losses=[0.4, float("nan")], val_losses=[])
    with pytest.raises(ValueError, match="finite"):
        plot_training_history(nan_train)

    inf_val = _make_training_result(train_losses=[0.4, 0.3], val_losses=[0.5, float("inf")])
    with pytest.raises(ValueError, match="finite"):
        plot_training_history(inf_val)

    mismatched_val = _make_training_result(train_losses=[0.4, 0.3, 0.2], val_losses=[0.5, 0.4])
    with pytest.raises(ValueError, match="Length mismatch"):
        plot_training_history(mismatched_val)


def test_plot_anomalies_draws_shaded_spans_and_supports_empty_mapping() -> None:
    dates = _date_range(datetime(2020, 1, 1), 6)
    actual = pl.DataFrame(
        {
            "Date": dates,
            "100": [1.0, 2.0, 9.0, 3.0, 1.0, 1.0],
            "200": [0.0, 1.0, 1.0, 1.0, 8.0, 2.0],
        }
    )
    window_a = AnomalyWindow(start=dates[2], end=dates[3])
    window_b = AnomalyWindow(start=dates[4], end=dates[5])
    anomalies = {"100": [window_a], "200": [window_b], "300": []}

    fig = plot_anomalies(actual, anomalies, figsize=(12.0, 4.0))
    try:
        assert isinstance(fig, Figure)
        fig.canvas.draw()
        ax = fig.axes[0]
        assert "Anomaly Detection on NIDS Alerts" in _fig_texts(fig)
        assert len(ax.lines) == 2
        assert len(ax.patches) == 2
        line_x = np.asarray(ax.convert_xunits(ax.lines[0].get_xdata()), dtype=np.float64)
        expected_pairs = [(window_a, 2, 3), (window_b, 4, 5)]
        for patch, (window, start_idx, end_idx) in zip(ax.patches, expected_pairs, strict=True):
            assert isinstance(patch, Rectangle)
            expected_start = float(mdates.date2num(window.start))
            expected_end = float(mdates.date2num(window.end))
            assert patch.get_x() == pytest.approx(expected_start)
            assert patch.get_x() + patch.get_width() == pytest.approx(expected_end)
            assert patch.get_x() == pytest.approx(float(line_x[start_idx]))
            assert patch.get_x() + patch.get_width() == pytest.approx(float(line_x[end_idx]))
            assert patch.get_alpha() == pytest.approx(0.12)
        assert tuple(fig.get_size_inches()) == pytest.approx((12.0, 4.0))
    finally:
        plt.close(fig)

    fig_empty = plot_anomalies(actual, {})
    try:
        assert isinstance(fig_empty, Figure)
        fig_empty.canvas.draw()
        ax = fig_empty.axes[0]
        assert "Anomaly Detection on NIDS Alerts" in _fig_texts(fig_empty)
        assert len(ax.lines) == 2
        assert len(ax.patches) == 0
    finally:
        plt.close(fig_empty)


def test_plot_anomalies_non_utc_timezone_aligns_line_and_spans() -> None:
    ny_dates = _date_range(datetime(2020, 1, 1), 5, tz="America/New_York")
    ny_actual = pl.DataFrame({"Date": ny_dates, "100": [1.0, 2.0, 8.0, 3.0, 1.0]})
    ny_window = AnomalyWindow(start=ny_dates[1], end=ny_dates[3])

    fig = plot_anomalies(ny_actual, {"100": [ny_window]})
    try:
        assert isinstance(fig, Figure)
        fig.canvas.draw()
        ax = fig.axes[0]
        assert len(ax.patches) == 1
        patch = ax.patches[0]
        assert isinstance(patch, Rectangle)
        line_x = np.asarray(ax.convert_xunits(ax.lines[0].get_xdata()), dtype=np.float64)
        assert patch.get_x() == pytest.approx(float(line_x[1]))
        assert patch.get_x() + patch.get_width() == pytest.approx(float(line_x[3]))
    finally:
        plt.close(fig)


def test_tz_aware_datetime_with_null_renders_across_frame_plotters() -> None:
    ny = ZoneInfo("America/New_York")
    tz_null_dates = pl.Series(
        "Date",
        [datetime(2020, 1, 1, 0, tzinfo=ny), None, datetime(2020, 1, 1, 2, tzinfo=ny)],
        dtype=pl.Datetime("us", time_zone="America/New_York"),
    )
    actual = pl.DataFrame({"Date": tz_null_dates, "100": [1.0, 2.0, 5.0]})
    window = AnomalyWindow(start=tz_null_dates[0], end=tz_null_dates[2])

    fig_ts = plot_sid_timeseries(actual, title="TZ Null Timeseries", log_scale=True)
    try:
        fig_ts.canvas.draw()
        assert fig_ts.axes[0].get_yscale() == "log"
    finally:
        plt.close(fig_ts)

    fig_anom = plot_anomalies(actual, {"100": [window]})
    try:
        fig_anom.canvas.draw()
        ax = fig_anom.axes[0]
        assert len(ax.patches) == 1
        patch = ax.patches[0]
        assert isinstance(patch, Rectangle)
        line_x = np.asarray(ax.convert_xunits(ax.lines[0].get_xdata()), dtype=np.float64)
        assert np.isnan(line_x[1])
        assert patch.get_x() == pytest.approx(float(line_x[0]))
        assert patch.get_x() + patch.get_width() == pytest.approx(float(line_x[2]))
    finally:
        plt.close(fig_anom)

    all_null_tz = pl.Series("Date", [None, None], dtype=pl.Datetime("us", time_zone="UTC"))
    all_null_df = pl.DataFrame({"Date": all_null_tz, "100": [1.0, 2.0]})
    fig_all_null = plot_sid_timeseries(all_null_df, title="All Null TZ", log_scale=False)
    try:
        fig_all_null.canvas.draw()
    finally:
        plt.close(fig_all_null)


def test_plot_anomalies_rejects_invalid_inputs() -> None:
    empty = pl.DataFrame(schema={"Date": pl.Datetime("us"), "100": pl.Float64})
    with pytest.raises(ValueError, match="actual must not be empty"):
        plot_anomalies(empty, {})

    non_dt = pl.DataFrame({"100": [1.0, 2.0, 3.0]})
    with pytest.raises(TypeError, match="Date"):
        plot_anomalies(non_dt, {})

    dates = _date_range(datetime(2020, 1, 1), 4)
    actual = pl.DataFrame({"Date": dates, "100": [1.0, 2.0, 3.0, 4.0]})

    with pytest.raises(ValueError, match="null/NaT"):
        plot_anomalies(
            actual,
            {"100": [AnomalyWindow(start=cast(datetime, None), end=dates[1])]},
        )

    with pytest.raises(ValueError, match="null/NaT"):
        plot_anomalies(
            actual,
            {"100": [AnomalyWindow(start=dates[0], end=cast(datetime, None))]},
        )

    with pytest.raises(ValueError, match="after start"):
        plot_anomalies(actual, {"100": [AnomalyWindow(start=dates[2], end=dates[2])]})

    with pytest.raises(ValueError, match="after start"):
        plot_anomalies(actual, {"100": [AnomalyWindow(start=dates[3], end=dates[1])]})

    aware_window = AnomalyWindow(
        start=datetime(2020, 1, 1, 1, 0, 0, tzinfo=UTC),
        end=datetime(2020, 1, 1, 2, 0, 0, tzinfo=UTC),
    )
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(actual, {"100": [aware_window]})

    mixed_window_a = AnomalyWindow(
        start=datetime(2020, 1, 1, 1, 0, 0, tzinfo=UTC),
        end=datetime(2020, 1, 1, 2, 0, 0),
    )
    mixed_window_b = AnomalyWindow(
        start=datetime(2020, 1, 1, 1, 0, 0),
        end=datetime(2020, 1, 1, 2, 0, 0, tzinfo=UTC),
    )
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(actual, {"100": [mixed_window_a]})
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(actual, {"100": [mixed_window_b]})

    aware_dates = _date_range(datetime(2020, 1, 1), 4, tz="UTC")
    aware_actual = pl.DataFrame({"Date": aware_dates, "100": [1.0, 2.0, 3.0, 4.0]})
    naive_window = AnomalyWindow(start=dates[1], end=dates[2])
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(aware_actual, {"100": [naive_window]})
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(aware_actual, {"100": [mixed_window_a]})
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(aware_actual, {"100": [mixed_window_b]})

    fig_aware = plot_anomalies(aware_actual, {"100": [aware_window]})
    try:
        assert isinstance(fig_aware, Figure)
        fig_aware.canvas.draw()
        ax = fig_aware.axes[0]
        assert len(ax.patches) == 1
        patch = ax.patches[0]
        assert isinstance(patch, Rectangle)
        line_x = np.asarray(ax.convert_xunits(ax.lines[0].get_xdata()), dtype=np.float64)
        assert patch.get_x() == pytest.approx(float(line_x[1]))
        assert patch.get_x() + patch.get_width() == pytest.approx(float(line_x[2]))
    finally:
        plt.close(fig_aware)


def test_plot_helpers_close_figure_on_post_subplots_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _raise_plot_error(*args: Any, **kwargs: Any) -> Any:
        msg = "simulated plot failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(Axes, "plot", _raise_plot_error)

    dates = _date_range(datetime(2020, 1, 1), 3)
    actual = pl.DataFrame({"Date": dates, "100": [1.0, 2.0, 3.0]})
    result = _make_training_result(train_losses=[0.5, 0.3], val_losses=[0.6, 0.4])

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_sid_timeseries(actual, title="Fail")
    assert plt.get_fignums() == []

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_training_history(result)
    assert plt.get_fignums() == []

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_anomalies(actual, {})
    assert plt.get_fignums() == []


def test_plot_sid_timeseries_highlights_and_overlays() -> None:
    dates = _date_range(datetime(2026, 1, 1), 12)
    df = pl.DataFrame(
        {
            "Date": dates,
            "100": [1.0, 2.0, 0.0, 0.0, 3.0, 5.0, 2.0, 4.0, 50.0, 3.0, 2.0, 1.0],
            "200": [1.0, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0],
            "300": [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        }
    )
    labels = {"100": "SID 100: Scan", "200": "SID 200: Exploit", "300": "SID 300: Ping"}

    fig_ts = plot_sid_timeseries(
        df,
        title="Highlighted SIDs",
        ylabel="Alerts / hour",
        highlight_top=2,
        sid_labels=labels,
        split_dates=[("Val", dates[6]), ("Test", dates[8])],
        outage_spans=[(dates[2], dates[3], "2h gap")],
    )
    try:
        fig_ts.canvas.draw()
        ax = fig_ts.axes[0]
        assert ax.get_ylabel() == "Alerts / hour"
        assert len(fig_ts.legends) == 1
        assert len(fig_ts.legends[0].get_texts()) == 2
    finally:
        plt.close(fig_ts)


def test_plot_training_history_marks_best_epoch() -> None:
    res = _make_training_result(train_losses=[0.5, 0.3, 0.25], val_losses=[0.6, 0.35, 0.4])
    fig_hist = plot_training_history(res, mark_best=True)
    try:
        fig_hist.canvas.draw()
        assert len(fig_hist.legends) == 1
        assert any("Best val" in t for t in _fig_texts(fig_hist))
        assert any("Best val" in t.get_text() for t in fig_hist.axes[0].texts)
    finally:
        plt.close(fig_hist)


def test_plot_quantile_fan_and_symlog_scaling() -> None:
    dates = _date_range(datetime(2026, 1, 1), 12)
    df = pl.DataFrame(
        {
            "Date": dates,
            "100": [1.0, 2.0, 0.0, 0.0, 3.0, 5.0, 2.0, 4.0, 50.0, 3.0, 2.0, 1.0],
            "200": [1.0, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0],
            "300": [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        }
    )
    labels = {"100": "SID 100: Scan", "200": "SID 200: Exploit", "300": "SID 300: Ping"}
    q50 = np.full((12, 3), 1.5, dtype=np.float64)
    q90 = np.full((12, 3), 3.0, dtype=np.float64)
    q99 = np.full((12, 3), 5.0, dtype=np.float64)
    q_forecast = QuantileForecast(
        median=q50,
        quantiles=np.stack([q50, q90, q99], axis=-1),
        levels=(0.5, 0.9, 0.99),
    )
    fig_fan = plot_quantile_fan(df, q_forecast, top_k=2, sid_labels=labels, ylabel="Alerts / hour")
    try:
        fig_fan.canvas.draw()
        assert len(fig_fan.axes) == 2
    finally:
        plt.close(fig_fan)

    # Bursty actual spike dwarfing q99 triggers symlog so bands stay visible
    burst_dates = _date_range(datetime(2026, 1, 1), 20)
    burst_df = pl.DataFrame({"Date": burst_dates, "999": [1.0] * 19 + [1500.0]})
    bq50 = np.full((20, 1), 1.0, dtype=np.float64)
    bq90 = np.full((20, 1), 3.0, dtype=np.float64)
    bq99 = np.full((20, 1), 6.0, dtype=np.float64)
    burst_q = QuantileForecast(
        median=bq50,
        quantiles=np.stack([bq50, bq90, bq99], axis=-1),
        levels=(0.5, 0.9, 0.99),
    )
    fig_burst_fan = plot_quantile_fan(
        burst_df,
        burst_q,
        top_k=1,
        sid_labels={"999": "SID 999: BLEEDING-EDGE Potential MySQL bot scanning for SQL server"},
    )
    try:
        fig_burst_fan.canvas.draw()
        ax_bf = fig_burst_fan.axes[0]
        assert ax_bf.get_yscale() == "symlog"
        assert "symlog" in ax_bf.get_title(loc="right")
        assert "MySQL" in ax_bf.get_title(loc="left")
    finally:
        plt.close(fig_burst_fan)


def test_plot_anomalies_global_pvalues_and_conformal_annotations() -> None:
    dates = _date_range(datetime(2026, 1, 1), 12)
    df = pl.DataFrame(
        {
            "Date": dates,
            "100": [1.0, 2.0, 0.0, 0.0, 3.0, 5.0, 2.0, 4.0, 50.0, 3.0, 2.0, 1.0],
            "200": [1.0, 1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 10.0, 1.0, 1.0, 1.0],
            "300": [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
        }
    )
    labels = {"100": "SID 100: Scan", "200": "SID 200: Exploit", "300": "SID 300: Ping"}
    q50 = np.full((12, 3), 1.5, dtype=np.float64)
    q90 = np.full((12, 3), 3.0, dtype=np.float64)
    q99 = np.full((12, 3), 5.0, dtype=np.float64)
    conformal = detect_conformal_anomalies(
        df.slice(6),
        QuantileForecast(
            median=q50[6:],
            quantiles=np.stack([q50[6:], q90[6:], q99[6:]], axis=-1),
            levels=(0.5, 0.9, 0.99),
        ),
        freq="h",
        cal_actual=df.slice(0, 6),
        cal_predicted=QuantileForecast(
            median=q50[:6],
            quantiles=np.stack([q50[:6], q90[:6], q99[:6]], axis=-1),
            levels=(0.5, 0.9, 0.99),
        ),
        config=ConformalConfig(alpha=0.05, regime_aware=False),
    )

    fig_anom = plot_anomalies(
        df.slice(6),
        conformal.anomalies,
        global_p_values=conformal.global_p_values,
        alpha=0.05,
        freq="h",
        log_scale=True,
        highlight_top=2,
        sid_labels=labels,
        ylabel="Alerts / hour",
    )
    try:
        fig_anom.canvas.draw()
        assert fig_anom.axes[0].get_yscale() == "symlog"
    finally:
        plt.close(fig_anom)

    fig_p = plot_conformal_pvalues(conformal, alpha=0.05, annotate_top=2, sid_labels=labels)
    try:
        fig_p.canvas.draw()
    finally:
        plt.close(fig_p)


def test_plot_episodes_overview_sparse_dense_and_empty() -> None:
    dates = _date_range(datetime(2026, 1, 1), 12)
    alerts = pl.DataFrame(
        [
            {
                "Date": dates[8],
                "GID": "1",
                "SID": "100",
                "Rev": "1",
                "Description": "Scan Burst",
                "Classification": "Recon",
                "Priority": "1",
                "IPsrc": "10.0.0.1",
                "Psrc": "50000",
                "IPdst": "192.168.1.10",
                "Pdst": "443",
            },
            {
                "Date": dates[9],
                "GID": "1",
                "SID": "200",
                "Rev": "1",
                "Description": "Routine Ping",
                "Classification": "Misc",
                "Priority": "3",
                "IPsrc": "10.0.0.2",
                "Psrc": None,
                "IPdst": "192.168.1.11",
                "Pdst": None,
            },
        ]
    )
    risk = score_alert_risk(alerts, freq="h")
    episodes = correlate_episodes(alerts, risk_scores=risk, test_start=dates[8])
    esc_tbl = summarize_escalation(alerts, risk_scores=risk, test_start=dates[8])

    fig_ep = plot_episodes_overview(
        episodes,
        risk_threshold=0.52,
        escalation_breakdown=esc_tbl,
        test_window=(dates[6], dates[-1]),
    )
    try:
        fig_ep.canvas.draw()
        assert len(fig_ep.axes) == 2
        x_lo, x_hi = fig_ep.axes[0].get_xlim()
        assert x_lo <= float(mdates.date2num(dates[6]))
        assert x_hi >= float(mdates.date2num(dates[-1]))
    finally:
        plt.close(fig_ep)

    with pytest.raises(ValueError, match="test_window"):
        plot_episodes_overview(episodes, test_window=(dates[8], dates[8]))

    dense_eps = pl.DataFrame(
        {
            "start_time": [datetime(2026, 1, 1) + timedelta(minutes=i * 10) for i in range(320)],
            "end_time": [datetime(2026, 1, 1) + timedelta(minutes=i * 10 + 5) for i in range(320)],
            "alert_count": [5 + (i % 20) for i in range(320)],
            "priority1_count": [1 for _ in range(320)],
            "max_risk": [0.95 - (i * 0.001) for i in range(320)],
            "min_priority": ["1" for _ in range(320)],
            "descriptions": [["ET CURRENT_EVENTS RedKit/Sakura Exploit"] for _ in range(320)],
        }
    )
    fig_ep_dense = plot_episodes_overview(dense_eps, risk_threshold=0.70)
    try:
        fig_ep_dense.canvas.draw()
        assert len(fig_ep_dense.axes[0].collections) >= 2
    finally:
        plt.close(fig_ep_dense)

    fig_ep_empty = plot_episodes_overview(episodes.head(0), risk_threshold=0.52)
    try:
        fig_ep_empty.canvas.draw()
    finally:
        plt.close(fig_ep_empty)

    # Custom priority values outside 1..4 (e.g., "5") must still be plotted and listed in legend
    custom_p5 = pl.DataFrame(
        {
            "start_time": [datetime(2026, 1, 1)],
            "end_time": [datetime(2026, 1, 1, 0, 5)],
            "alert_count": [3],
            "priority1_count": [0],
            "host_count": [2],
            "max_risk": [0.8],
            "min_priority": ["5"],
            "descriptions": [["Custom Priority 5 Event"]],
        }
    )
    fig_ep_p5 = plot_episodes_overview(custom_p5, risk_threshold=0.52)
    try:
        from matplotlib.collections import PathCollection

        fig_ep_p5.canvas.draw()
        filled = [
            col
            for col in fig_ep_p5.axes[0].collections
            if isinstance(col, PathCollection) and len(col.get_facecolor()) > 0
        ]
        assert len(filled) >= 1
        assert any("Min Priority 5" in t.get_text() for t in fig_ep_p5.legends[0].get_texts())
    finally:
        plt.close(fig_ep_p5)


def test_plot_forecast_benchmark_and_style_helpers() -> None:
    bench_df = pl.DataFrame(
        [
            {
                "Capture": "SotM34",
                "Freq": "h",
                "Quantile RMSE": 5.69,
                "Persistence RMSE": 7.07,
                "Train Median RMSE": 6.12,
                "LSTM RMSE": 5.81,
            },
            {
                "Capture": "Threatglass",
                "Freq": "D",
                "Quantile RMSE": 11.37,
                "Persistence RMSE": 14.13,
                "Train Median RMSE": 12.24,
                "LSTM RMSE": 13.44,
            },
        ]
    )
    fig_bench = plot_forecast_benchmark(bench_df)
    try:
        fig_bench.canvas.draw()
        assert len(fig_bench.axes) == 2
        assert not fig_bench.legends
        assert fig_bench.axes[0].get_title(loc="left") == "SotM34 (Hourly)"
        assert fig_bench.axes[1].get_title(loc="left") == "Threatglass (Daily)"
    finally:
        plt.close(fig_bench)

    with pytest.raises(ValueError, match="forecast_bench"):
        plot_forecast_benchmark(bench_df.head(0))

    fig_style, ax_style = plt.subplots(constrained_layout=True)
    try:
        style_ax(ax_style, grid_axis="x", hide_left=True, hide_bottom=True)
        add_figure_header(fig_style, "Custom Title", "Custom subtitle")
        fig_style.canvas.draw()
        assert not ax_style.spines["left"].get_visible()
        assert not ax_style.spines["bottom"].get_visible()
        assert "Custom Title" in _fig_texts(fig_style)
    finally:
        plt.close(fig_style)
