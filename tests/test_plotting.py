from collections.abc import Iterator
from typing import Any, cast

import matplotlib
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import smart_network_sensor as sns_pkg
from smart_network_sensor.anomalies import AnomalyWindow
from smart_network_sensor.model import LSTMForecaster, TrainingResult
from smart_network_sensor.plotting import (
    PLOT_STYLE,
    apply_plot_style,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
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


def test_apply_plot_style_applies_colorblind_theme_cleanly() -> None:
    assert PLOT_STYLE == "seaborn-v0_8-colorblind"
    assert PLOT_STYLE in plt.style.available

    original_cycle = plt.rcParams["axes.prop_cycle"]
    original_facecolor = plt.rcParams["patch.facecolor"]
    expected_style = plt.style.library[PLOT_STYLE]

    with plt.rc_context():
        apply_plot_style()
        for key, expected_value in expected_style.items():
            assert plt.rcParams[key] == expected_value

    assert plt.rcParams["axes.prop_cycle"] == original_cycle
    assert plt.rcParams["patch.facecolor"] == original_facecolor


def test_plot_sid_timeseries_log_and_linear_scales() -> None:
    index = pd.date_range("2020-01-01", periods=5, freq="h", name="Date")
    df = pd.DataFrame(
        {
            "100": [0.0, 2.0, 10.0, 4.0, 0.0],
            "200": [1.0, 0.0, 3.0, 0.0, 2.0],
        },
        index=index,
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
        assert ax.get_title() == "Timeseries per SID (logarithmic scale)"
        assert ax.get_yscale() == "log"
        assert ax.get_xlabel() == "Date"
        assert len(ax.lines) == 2
        assert ax.get_legend() is None
        assert tuple(fig_log.get_size_inches()) == pytest.approx((12.0, 3.5))
    finally:
        plt.close(fig_log)

    df_non_positive = pd.DataFrame({"100": [-2.0, 0.0, 0.0, -1.0, 0.0]}, index=index)
    fig_linear = plot_sid_timeseries(
        df_non_positive,
        title="Linear Series",
        log_scale=False,
    )
    try:
        assert isinstance(fig_linear, Figure)
        fig_linear.canvas.draw()
        ax = fig_linear.axes[0]
        assert ax.get_title() == "Linear Series"
        assert ax.get_yscale() == "linear"
        assert len(ax.lines) == 1
        assert tuple(fig_linear.get_size_inches()) == pytest.approx((16.0, 4.0))
    finally:
        plt.close(fig_linear)

    # Single-row DatetimeIndex should render without Matplotlib singular xlim warning.
    single_row = pd.DataFrame({"100": [5.0]}, index=index[:1])
    fig_single = plot_sid_timeseries(single_row, title="Single Point", log_scale=True)
    try:
        assert isinstance(fig_single, Figure)
        fig_single.canvas.draw()
        assert fig_single.axes[0].get_yscale() == "log"
    finally:
        plt.close(fig_single)

    # Falsy non-None index name (integer 0) should still populate xlabel.
    zero_named = pd.DataFrame({"100": [1.0, 2.0]}, index=pd.Index([0, 1], name=0))
    fig_zero_name = plot_sid_timeseries(zero_named, title="Zero Named", log_scale=False)
    try:
        fig_zero_name.canvas.draw()
        assert fig_zero_name.axes[0].get_xlabel() == "0"
    finally:
        plt.close(fig_zero_name)


def test_plot_sid_timeseries_rejects_empty_and_non_positive_log_data() -> None:
    empty_rows = pd.DataFrame({"100": pd.Series(dtype=np.float64)})
    with pytest.raises(ValueError, match="df must not be empty"):
        plot_sid_timeseries(empty_rows, title="Empty")

    empty_cols = pd.DataFrame(index=pd.date_range("2020-01-01", periods=3, freq="h"))
    with pytest.raises(ValueError, match="df must not be empty"):
        plot_sid_timeseries(empty_cols, title="No Columns")

    non_numeric = pd.DataFrame(
        {"100": ["a", "b"]},
        index=pd.date_range("2020-01-01", periods=2, freq="h"),
    )
    with pytest.raises(ValueError, match="numeric"):
        plot_sid_timeseries(non_numeric, title="Bad Dtype")

    index = pd.date_range("2020-01-01", periods=3, freq="h")
    for bad_values in (
        [0.0, 0.0, 0.0],
        [-5.0, -1.0, 0.0],
        [float("nan"), float("nan"), float("nan")],
        [float("inf"), 0.0, -1.0],
    ):
        bad_df = pd.DataFrame({"100": bad_values}, index=index)
        with pytest.raises(ValueError, match="log scale"):
            plot_sid_timeseries(bad_df, title="Non-positive", log_scale=True)

    nat_index = pd.DatetimeIndex(["2020-01-01 00:00", pd.NaT, "2020-01-01 02:00"])
    nat_only_positive = pd.DataFrame({"100": [0.0, 5.0, 0.0]}, index=nat_index)
    with pytest.raises(ValueError, match="log scale"):
        plot_sid_timeseries(nat_only_positive, title="NaT Positive", log_scale=True)

    inf_index = pd.Index([0.0, float("inf"), float("-inf")])
    inf_only_positive = pd.DataFrame({"100": [0.0, 5.0, 3.0]}, index=inf_index)
    with pytest.raises(ValueError, match="log scale"):
        plot_sid_timeseries(inf_only_positive, title="Inf Index Positive", log_scale=True)


def test_frame_plotters_reject_multiindex_and_non_real_column_dtypes() -> None:
    multi_index = pd.MultiIndex.from_tuples([("a", 1), ("a", 2)], names=["grp", "step"])
    multi_df = pd.DataFrame({"100": [1.0, 2.0]}, index=multi_index)

    with pytest.raises(TypeError, match="MultiIndex"):
        plot_sid_timeseries(multi_df, title="Multi")
    with pytest.raises(TypeError, match="MultiIndex"):
        plot_prediction_error(multi_df, multi_df)
    with pytest.raises(TypeError, match="MultiIndex"):
        plot_anomalies(multi_df, {})

    dt_index = pd.date_range("2020-01-01", periods=2, freq="h")
    bad_frames = [
        pd.DataFrame({"100": [1 + 2j, 3 + 4j]}, index=dt_index),
        pd.DataFrame({"100": pd.date_range("2020-01-01", periods=2, freq="h")}, index=dt_index),
        pd.DataFrame(
            {"100": pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC")},
            index=dt_index,
        ),
        pd.DataFrame({"100": pd.to_timedelta(["1h", "2h"])}, index=dt_index),
    ]
    for bad_frame in bad_frames:
        with pytest.raises(ValueError, match="real numeric"):
            plot_sid_timeseries(bad_frame, title="Bad Column", log_scale=False)
        with pytest.raises(ValueError, match="real numeric"):
            plot_prediction_error(bad_frame, bad_frame)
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
    index = pd.date_range("2020-01-01", periods=3, freq="h")
    actual = pd.DataFrame({"100": [1.0, 2.0, 3.0]}, index=index)
    predicted = pd.DataFrame({"100": [1.0, 1.5, 2.5]}, index=index)
    result = _make_training_result(train_losses=[0.5, 0.3], val_losses=[])
    figsize_arg = cast(tuple[float, float], bad_figsize)

    with pytest.raises(ValueError, match="figsize"):
        plot_sid_timeseries(actual, title="Test", figsize=figsize_arg)
    with pytest.raises(ValueError, match="figsize"):
        plot_training_history(result, figsize=figsize_arg)
    with pytest.raises(ValueError, match="figsize"):
        plot_prediction_error(actual, predicted, figsize=figsize_arg)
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
        assert "3" in ax.get_title()
        assert ax.get_title() == "LSTM Training Loss (stopped at epoch 3)"
        assert ax.get_xlabel() == "Epoch"
        assert ax.get_ylabel() == "MAE Loss"
        assert all(float(tick).is_integer() for tick in ax.get_xticks())
        assert len(ax.lines) == 2
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata(), dtype=np.float64), [0.5, 0.3, 0.2]
        )
        np.testing.assert_allclose(
            np.asarray(ax.lines[1].get_ydata(), dtype=np.float64), [0.55, 0.35, 0.25]
        )
        legend = ax.get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == ["train", "val"]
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
        assert "2" in ax.get_title()
        assert all(float(tick).is_integer() for tick in ax.get_xticks())
        assert len(ax.lines) == 1
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata(), dtype=np.float64), [0.4, 0.25]
        )
        legend = ax.get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == ["train"]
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


def test_plot_prediction_error_renders_absolute_residuals() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="h", name="Date")
    actual = pd.DataFrame(
        {"100": [1.0, 5.0, 2.0, 4.0], "200": [3.0, 1.0, 6.0, 2.0]},
        index=index,
    )
    predicted = pd.DataFrame(
        {"100": [1.5, 2.0, 3.0, 4.0], "200": [1.0, 4.0, 6.0, 5.0]},
        index=index,
    )

    fig = plot_prediction_error(actual, predicted, figsize=(14.0, 4.0))
    try:
        assert isinstance(fig, Figure)
        fig.canvas.draw()
        ax = fig.axes[0]
        assert ax.get_title() == "Prediction Error"
        assert ax.get_xlabel() == "Date"
        assert ax.get_legend() is None
        assert len(ax.lines) == 2
        np.testing.assert_allclose(
            np.asarray(ax.lines[0].get_ydata(), dtype=np.float64), [0.5, 3.0, 1.0, 0.0]
        )
        np.testing.assert_allclose(
            np.asarray(ax.lines[1].get_ydata(), dtype=np.float64), [2.0, 3.0, 0.0, 3.0]
        )
        assert tuple(fig.get_size_inches()) == pytest.approx((14.0, 4.0))
    finally:
        plt.close(fig)


def test_plot_prediction_error_rejects_mismatched_or_empty_frames() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="h")
    actual = pd.DataFrame({"100": [1.0, 2.0, 3.0, 4.0], "200": [2.0, 3.0, 4.0, 5.0]}, index=index)
    empty = pd.DataFrame({"100": pd.Series(dtype=np.float64), "200": pd.Series(dtype=np.float64)})

    with pytest.raises(ValueError, match="actual must not be empty"):
        plot_prediction_error(empty, actual)

    with pytest.raises(ValueError, match="predicted must not be empty"):
        plot_prediction_error(actual, empty)

    shorter = actual.iloc[:3]
    with pytest.raises(ValueError, match="Shape mismatch"):
        plot_prediction_error(actual, shorter)

    reordered_cols = actual[["200", "100"]]
    with pytest.raises(ValueError, match="Column mismatch"):
        plot_prediction_error(actual, reordered_cols)

    shifted_index = pd.DataFrame(
        actual.to_numpy(),
        columns=actual.columns,
        index=pd.date_range("2020-01-02", periods=4, freq="h"),
    )
    with pytest.raises(ValueError, match="Index mismatch"):
        plot_prediction_error(actual, shifted_index)

    non_numeric = pd.DataFrame({"100": ["x"] * 4, "200": ["y"] * 4}, index=index)
    with pytest.raises(ValueError, match="numeric"):
        plot_prediction_error(actual, non_numeric)


def test_plot_anomalies_draws_shaded_spans_and_supports_empty_mapping() -> None:
    index = pd.date_range("2020-01-01", periods=6, freq="h", name="Date")
    actual = pd.DataFrame(
        {"100": [1.0, 2.0, 9.0, 3.0, 1.0, 1.0], "200": [0.0, 1.0, 1.0, 1.0, 8.0, 2.0]},
        index=index,
    )
    window_a = AnomalyWindow(start=index[2], end=index[3])
    window_b = AnomalyWindow(start=index[4], end=index[5])
    anomalies = {"100": [window_a], "200": [window_b], "300": []}

    fig = plot_anomalies(actual, anomalies, figsize=(12.0, 4.0))
    try:
        assert isinstance(fig, Figure)
        fig.canvas.draw()
        ax = fig.axes[0]
        assert ax.get_title() == "Anomaly detection on NIDS alerts"
        assert ax.get_xlabel() == "Date"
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
            assert patch.get_alpha() == pytest.approx(0.1)
        assert tuple(fig.get_size_inches()) == pytest.approx((12.0, 4.0))
    finally:
        plt.close(fig)

    fig_empty = plot_anomalies(actual, {})
    try:
        assert isinstance(fig_empty, Figure)
        fig_empty.canvas.draw()
        ax = fig_empty.axes[0]
        assert ax.get_title() == "Anomaly detection on NIDS alerts"
        assert len(ax.lines) == 2
        assert len(ax.patches) == 0
    finally:
        plt.close(fig_empty)


def test_plot_anomalies_non_utc_timezone_aligns_line_and_spans() -> None:
    ny_index = pd.date_range("2020-01-01", periods=5, freq="h", tz="America/New_York", name="Date")
    ny_actual = pd.DataFrame({"100": [1.0, 2.0, 8.0, 3.0, 1.0]}, index=ny_index)
    ny_window = AnomalyWindow(start=ny_index[1], end=ny_index[3])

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


def test_tz_aware_datetime_index_with_nat_renders_across_frame_plotters() -> None:
    tz_nat_index = pd.DatetimeIndex(
        ["2020-01-01 00:00", pd.NaT, "2020-01-01 02:00"],
        tz="America/New_York",
        name="Date",
    )
    actual = pd.DataFrame({"100": [1.0, 2.0, 5.0]}, index=tz_nat_index)
    predicted = pd.DataFrame({"100": [1.0, 1.5, 2.0]}, index=tz_nat_index)
    window = AnomalyWindow(start=tz_nat_index[0], end=tz_nat_index[2])

    fig_ts = plot_sid_timeseries(actual, title="TZ NaT Timeseries", log_scale=True)
    try:
        fig_ts.canvas.draw()
        assert fig_ts.axes[0].get_yscale() == "log"
    finally:
        plt.close(fig_ts)

    fig_err = plot_prediction_error(actual, predicted)
    try:
        fig_err.canvas.draw()
        assert fig_err.axes[0].get_title() == "Prediction Error"
    finally:
        plt.close(fig_err)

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

    all_nat_tz = pd.DatetimeIndex([pd.NaT, pd.NaT], tz="UTC")
    all_nat_df = pd.DataFrame({"100": [1.0, 2.0]}, index=all_nat_tz)
    fig_all_nat = plot_sid_timeseries(all_nat_df, title="All NaT TZ", log_scale=False)
    try:
        fig_all_nat.canvas.draw()
    finally:
        plt.close(fig_all_nat)


def test_plot_anomalies_rejects_invalid_inputs() -> None:
    empty = pd.DataFrame(
        {"100": pd.Series(dtype=np.float64)},
        index=pd.DatetimeIndex([]),
    )
    with pytest.raises(ValueError, match="actual must not be empty"):
        plot_anomalies(empty, {})

    non_dt = pd.DataFrame({"100": [1.0, 2.0, 3.0]})
    with pytest.raises(TypeError, match="DatetimeIndex"):
        plot_anomalies(non_dt, {})

    index = pd.date_range("2020-01-01", periods=4, freq="h")
    actual = pd.DataFrame({"100": [1.0, 2.0, 3.0, 4.0]}, index=index)

    with pytest.raises(ValueError, match="NaT"):
        plot_anomalies(
            actual,
            {"100": [AnomalyWindow(start=cast(pd.Timestamp, pd.NaT), end=index[1])]},
        )

    with pytest.raises(ValueError, match="NaT"):
        plot_anomalies(
            actual,
            {"100": [AnomalyWindow(start=index[0], end=cast(pd.Timestamp, pd.NaT))]},
        )

    with pytest.raises(ValueError, match="after start"):
        plot_anomalies(actual, {"100": [AnomalyWindow(start=index[2], end=index[2])]})

    with pytest.raises(ValueError, match="after start"):
        plot_anomalies(actual, {"100": [AnomalyWindow(start=index[3], end=index[1])]})

    aware_window = AnomalyWindow(
        start=pd.Timestamp("2020-01-01 01:00:00", tz="UTC"),
        end=pd.Timestamp("2020-01-01 02:00:00", tz="UTC"),
    )
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(actual, {"100": [aware_window]})

    mixed_window_a = AnomalyWindow(
        start=pd.Timestamp("2020-01-01 01:00:00", tz="UTC"),
        end=pd.Timestamp("2020-01-01 02:00:00"),
    )
    mixed_window_b = AnomalyWindow(
        start=pd.Timestamp("2020-01-01 01:00:00"),
        end=pd.Timestamp("2020-01-01 02:00:00", tz="UTC"),
    )
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(actual, {"100": [mixed_window_a]})
    with pytest.raises(ValueError, match="timezone awareness"):
        plot_anomalies(actual, {"100": [mixed_window_b]})

    aware_index = pd.date_range("2020-01-01", periods=4, freq="h", tz="UTC")
    aware_actual = pd.DataFrame({"100": [1.0, 2.0, 3.0, 4.0]}, index=aware_index)
    naive_window = AnomalyWindow(start=index[1], end=index[2])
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

    index = pd.date_range("2020-01-01", periods=3, freq="h")
    actual = pd.DataFrame({"100": [1.0, 2.0, 3.0]}, index=index)
    predicted = pd.DataFrame({"100": [1.0, 1.5, 2.5]}, index=index)
    result = _make_training_result(train_losses=[0.5, 0.3], val_losses=[0.6, 0.4])

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_sid_timeseries(actual, title="Fail")
    assert plt.get_fignums() == []

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_training_history(result)
    assert plt.get_fignums() == []

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_prediction_error(actual, predicted)
    assert plt.get_fignums() == []

    with pytest.raises(RuntimeError, match="simulated plot failure"):
        plot_anomalies(actual, {})
    assert plt.get_fignums() == []


def test_public_package_exports() -> None:
    expected = {
        "ALERT_COLUMNS",
        "EPISODE_COLUMNS",
        "META_ALERT_COLUMNS",
        "PLOT_STYLE",
        "AlertSummary",
        "AnomalyWindow",
        "ArcsinhScaler",
        "ConformalConfig",
        "ConformalResult",
        "EpisodeSummary",
        "Frequency",
        "LSTMForecaster",
        "PValueCombination",
        "QuantileForecast",
        "QuantileForecaster",
        "QuantileTrainingConfig",
        "RiskWeights",
        "SupervisedSplit",
        "TrainingConfig",
        "TrainingResult",
        "aggregate_by_sid",
        "aggregate_meta_alerts",
        "apply_plot_style",
        "compute_rmse",
        "correlate_episodes",
        "detect_anomalies",
        "detect_conformal_anomalies",
        "parse_snort3_json",
        "parse_sotm34",
        "parse_suricata_eve",
        "parse_threatglass",
        "parse_usma_cdx",
        "plot_anomalies",
        "plot_conformal_pvalues",
        "plot_prediction_error",
        "plot_sid_timeseries",
        "plot_training_history",
        "predict_forecaster",
        "predict_quantile_forecaster",
        "prepare_forecast_split",
        "prepare_lstm_split",
        "scale_series",
        "score_alert_risk",
        "select_top_sids",
        "series_to_supervised",
        "split_train_test",
        "summarize_episodes",
        "summarize_meta_alerts",
        "train_forecaster",
        "train_quantile_forecaster",
    }

    assert len(expected) == 50
    assert len(sns_pkg.__all__) == len(set(sns_pkg.__all__))
    assert set(sns_pkg.__all__) == expected
    for name in expected:
        assert not name.startswith("_")
        assert hasattr(sns_pkg, name)
        assert getattr(sns_pkg, name) is not None

    assert sns_pkg.PLOT_STYLE == PLOT_STYLE
    assert sns_pkg.apply_plot_style is apply_plot_style
    assert sns_pkg.plot_sid_timeseries is plot_sid_timeseries
    assert sns_pkg.plot_training_history is plot_training_history
    assert sns_pkg.plot_prediction_error is plot_prediction_error
    assert sns_pkg.plot_anomalies is plot_anomalies
    assert sns_pkg.AnomalyWindow is AnomalyWindow
    assert sns_pkg.TrainingResult is TrainingResult
