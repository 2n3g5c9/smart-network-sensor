import math
from datetime import datetime, timedelta
from pathlib import Path

import jupytext
import jupytext.config
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.figure import Figure

from smart_network_sensor import (
    ConformalConfig,
    QuantileTrainingConfig,
    TrainingConfig,
    aggregate_by_sid,
    aggregate_meta_alerts,
    apply_plot_style,
    compute_rmse,
    correlate_episodes,
    detect_anomalies,
    detect_conformal_anomalies,
    parse_sotm34,
    plot_anomalies,
    plot_conformal_pvalues,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
    predict_forecaster,
    predict_quantile_forecaster,
    prepare_forecast_split,
    scale_series,
    score_alert_risk,
    select_top_sids,
    series_to_supervised,
    summarize_episodes,
    summarize_meta_alerts,
    train_forecaster,
    train_quantile_forecaster,
)

NOTEBOOKS_DIR = Path(__file__).resolve().parent.parent / "notebooks"
EXPECTED_NOTEBOOK_STEMS = ["SotM34", "Threatglass", "USMA_CDX_Network"]
_MONTH_NAMES = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _format_sotm34_line(
    timestamp: datetime,
    *,
    sid: str,
    description: str,
    classification: str,
    priority: int,
    ip_src: str,
    p_src: int,
    ip_dst: str,
    p_dst: int,
) -> str:
    month_name = _MONTH_NAMES[timestamp.month - 1]
    month_day = f"{month_name} {timestamp.day:02d} {timestamp:%H:%M:%S}"
    return (
        f"{month_day} bastion snort: [1:{sid}:1] {description} "
        f"[Classification: {classification}] [Priority: {priority}] "
        f"{{TCP}} {ip_src}:{p_src} -> {ip_dst}:{p_dst}"
    )


def _write_synthetic_sotm34_log(path: Path, *, total_hours: int = 40, burst_hour: int = 30) -> Path:
    start = datetime(2005, 3, 1, 0, 0, 0)
    lines: list[str] = []

    for hour in range(total_hours):
        hour_start = start + timedelta(hours=hour)
        sid_specs = [
            (
                "1001",
                "SCAN SYN FIN",
                "Attempted Information Leak",
                2,
                60 if hour == burst_hour else 2 + (hour % 2),
            ),
            (
                "1002",
                "WEB-MISC robots.txt access",
                "Web Application Attack",
                3,
                3 + (hour % 2),
            ),
            (
                "1003",
                "ICMP PING NMAP",
                "Attempted Information Leak",
                2,
                2,
            ),
        ]
        for sid, description, classification, priority, count in sid_specs:
            for idx in range(count):
                ts = hour_start + timedelta(minutes=idx % 58, seconds=5 + (idx % 50))
                ip_src = f"10.0.0.{(idx % 4) + 1}"
                ip_dst = f"192.168.1.{(idx % 3) + 10}"
                lines.append(
                    _format_sotm34_line(
                        ts,
                        sid=sid,
                        description=description,
                        classification=classification,
                        priority=priority,
                        ip_src=ip_src,
                        p_src=20000 + (idx % 50),
                        ip_dst=ip_dst,
                        p_dst=80 if sid != "1001" else 443,
                    )
                )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_end_to_end_synthetic_pipeline(tmp_path: Path) -> None:
    log_path = _write_synthetic_sotm34_log(tmp_path / "synthetic_sotm34.log")

    snort_df = parse_sotm34(log_path, default_year=2005)
    assert not snort_df.is_empty()
    assert snort_df["Date"].is_sorted()

    grouped_df, freq = aggregate_by_sid(snort_df)
    assert freq == "h"
    assert len(grouped_df) == 40

    top_df, top_sids = select_top_sids(snort_df, freq, n_sids=3)
    assert set(top_sids) == {"1001", "1002", "1003"}
    assert top_df.columns == ["Date", *top_sids]

    raw_arr = top_df.select(top_sids).to_numpy(order="c").astype(np.float64)
    split_idx = len(raw_arr) // 2
    scaler, _ = scale_series(raw_arr[:split_idx])
    reframed = series_to_supervised(scaler.transform(raw_arr), top_sids, n_in=1, n_out=1)
    vals = reframed.to_numpy(order="c").astype(np.float64)
    n_f = len(top_sids)
    train_x = np.ascontiguousarray(vals[:split_idx, :-n_f].reshape(-1, 1, n_f))
    train_y = np.ascontiguousarray(vals[:split_idx, -n_f:])
    test_x = np.ascontiguousarray(vals[split_idx:, :-n_f].reshape(-1, 1, n_f))
    test_y = np.ascontiguousarray(vals[split_idx:, -n_f:])
    test_index = top_df["Date"].slice(1 + split_idx)

    config = TrainingConfig(max_epochs=40, neurons=8, batch_size=16, patience=20, seed=42)
    result = train_forecaster(train_x, train_y, config=config)
    assert result.epochs_run >= 1

    y_hat_scaled = predict_forecaster(result.model, test_x)
    y_hat = np.asarray(scaler.inverse_transform(y_hat_scaled), dtype=np.float64)
    y_true = np.asarray(scaler.inverse_transform(test_y), dtype=np.float64)

    rmse = compute_rmse(y_true, y_hat)
    assert math.isfinite(rmse)
    assert rmse >= 0.0

    y_hat_df = pl.concat(
        [test_index.alias("Date").to_frame(), pl.from_numpy(y_hat, schema=top_sids)],
        how="horizontal",
    )
    y_df = pl.concat(
        [test_index.alias("Date").to_frame(), pl.from_numpy(y_true, schema=top_sids)],
        how="horizontal",
    )

    anomalies = detect_anomalies(y_df, y_hat_df, freq)
    assert anomalies
    assert "1001" in anomalies
    burst_ts = datetime(2005, 3, 2, 6, 0, 0)
    assert any(window.start <= burst_ts <= window.end for window in anomalies["1001"])

    meta_alerts = aggregate_meta_alerts(snort_df, anomalies)
    assert not meta_alerts.is_empty()
    assert (
        "SCAN SYN FIN",
        "2",
    ) in set(
        zip(meta_alerts["Description"].to_list(), meta_alerts["Priority"].to_list(), strict=True)
    )

    summary = summarize_meta_alerts(snort_df, meta_alerts)
    assert summary.raw_test_alerts == len(snort_df) // 2
    assert summary.meta_alert_count >= 1
    assert 0.0 < summary.compression_ratio <= 100.0
    assert summary.spotted_machines >= 2
    assert summary.spotted_ports >= 2
    assert summary.most_aggressive_machines
    assert summary.most_targeted_machines

    matplotlib.use("Agg")
    figs: list[Figure] = []
    leaked: list[int] = []
    with plt.rc_context():
        try:
            apply_plot_style()
            figs.append(
                plot_sid_timeseries(
                    grouped_df,
                    title="Synthetic Timeseries per SID (logarithmic scale)",
                )
            )
            figs.append(
                plot_sid_timeseries(
                    top_df,
                    title="Synthetic TOP 3 timeseries per SID (logarithmic scale)",
                )
            )
            figs.append(plot_training_history(result))
            figs.append(plot_prediction_error(y_df, y_hat_df))
            figs.append(plot_anomalies(y_df, anomalies))
            for fig in figs:
                assert isinstance(fig, Figure)
                fig.canvas.draw()
        finally:
            for fig in figs:
                plt.close(fig)
            leaked = list(plt.get_fignums())
            plt.close("all")
    assert leaked == []


def test_quantile_conformal_episode_pipeline(tmp_path: Path) -> None:
    log_path = _write_synthetic_sotm34_log(
        tmp_path / "synthetic_v3.log",
        total_hours=60,
        burst_hour=50,
    )
    snort_df = parse_sotm34(log_path, default_year=2005)
    grouped_df, freq = aggregate_by_sid(snort_df)
    assert freq == "h"
    assert len(grouped_df) == 60

    top_df, top_sids = select_top_sids(snort_df, freq, n_sids=3)
    scaler, split = prepare_forecast_split(
        top_df,
        top_sids,
        lookback=6,
        train_ratio=0.5,
        val_ratio=0.2,
    )
    assert split.val_x is not None
    assert split.val_y is not None
    assert split.val_index is not None

    q_cfg = QuantileTrainingConfig(max_epochs=80, patience=20, seed=42)
    q_res = train_quantile_forecaster(
        split.train_x,
        split.train_y,
        val_x=split.val_x,
        val_y=split.val_y,
        config=q_cfg,
    )
    q_val = predict_quantile_forecaster(q_res.model, split.val_x).inverse_transform(scaler)
    q_test = predict_quantile_forecaster(q_res.model, split.test_x).inverse_transform(scaler)

    val_true = scaler.inverse_transform(split.val_y)
    test_true = scaler.inverse_transform(split.test_y)
    val_df = pl.concat(
        [split.val_index.alias("Date").to_frame(), pl.from_numpy(val_true, schema=top_sids)],
        how="horizontal",
    )
    test_df = pl.concat(
        [split.test_index.alias("Date").to_frame(), pl.from_numpy(test_true, schema=top_sids)],
        how="horizontal",
    )
    pred_df = pl.concat(
        [split.test_index.alias("Date").to_frame(), pl.from_numpy(q_test.median, schema=top_sids)],
        how="horizontal",
    )

    rmse = compute_rmse(test_true, q_test.median)
    assert math.isfinite(rmse)
    assert rmse >= 0.0

    conformal = detect_conformal_anomalies(
        test_df,
        q_test,
        freq,
        cal_actual=val_df,
        cal_predicted=q_val,
        config=ConformalConfig(alpha=0.05, regime_aware=True),
    )
    assert "1001" in conformal.anomalies

    risk = score_alert_risk(snort_df, sid_p_values=conformal.sid_p_values, freq=freq)
    episodes = correlate_episodes(
        snort_df,
        risk_scores=risk,
        anomalies=conformal.anomalies,
        test_start=split.test_index[0],
    )
    assert not episodes.is_empty()

    ep_summary = summarize_episodes(snort_df, episodes, test_start=split.test_index[0])
    assert ep_summary.raw_test_alerts > 0
    assert ep_summary.episode_count == len(episodes)
    assert 0.0 < ep_summary.compression_ratio <= 100.0
    assert ep_summary.priority1_recall == 100.0

    matplotlib.use("Agg")
    figs: list[Figure] = []
    with plt.rc_context():
        try:
            apply_plot_style()
            figs.append(plot_training_history(q_res))
            figs.append(plot_prediction_error(test_df, pred_df))
            figs.append(plot_anomalies(test_df, conformal.anomalies))
            figs.append(plot_conformal_pvalues(conformal, alpha=0.05))
            for fig in figs:
                assert isinstance(fig, Figure)
                fig.canvas.draw()
        finally:
            for fig in figs:
                plt.close(fig)
            plt.close("all")


def test_notebooks_in_sync() -> None:
    py_files = sorted(NOTEBOOKS_DIR.glob("*.py"))
    ipynb_files = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))

    assert py_files, f"No paired .py notebooks found in {NOTEBOOKS_DIR}"
    assert ipynb_files, f"No .ipynb notebooks found in {NOTEBOOKS_DIR}"
    assert [path.stem for path in py_files] == EXPECTED_NOTEBOOK_STEMS
    assert [path.stem for path in ipynb_files] == EXPECTED_NOTEBOOK_STEMS

    for py_path, ipynb_path in zip(py_files, ipynb_files, strict=True):
        py_nb = jupytext.read(py_path)
        ipynb_nb = jupytext.read(ipynb_path)

        py_cells = [(cell["cell_type"], cell["source"]) for cell in py_nb["cells"]]
        ipynb_cells = [(cell["cell_type"], cell["source"]) for cell in ipynb_nb["cells"]]
        assert py_cells == ipynb_cells, (
            f"{py_path.name} and {ipynb_path.name} are out of sync; run `jupytext --sync`"
        )

        cfg = jupytext.config.load_jupytext_config(str(ipynb_path))
        py_text = py_path.read_text(encoding="utf-8")
        assert jupytext.writes(ipynb_nb, fmt="py:percent", config=cfg) == py_text, (
            f"{py_path.name} and {ipynb_path.name} failed Jupytext round-trip parity; "
            "run `jupytext --sync`"
        )

        ipynb_jupytext = ipynb_nb.get("metadata", {}).get("jupytext", {})
        py_jupytext = py_nb.get("metadata", {}).get("jupytext", {})
        assert ipynb_jupytext.get("formats") == "ipynb,py:percent"
        assert "jupytext_version" not in ipynb_jupytext
        assert "jupytext_version" not in py_jupytext
        assert "jupytext_version" not in ipynb_jupytext.get("text_representation", {})
        assert "jupytext_version" not in py_jupytext.get("text_representation", {})
        assert "jupytext_version:" not in py_text

        code_cells = [cell for cell in ipynb_nb["cells"] if cell["cell_type"] == "code"]
        assert code_cells, f"{ipynb_path.name} contains no code cells"
        assert [cell.get("execution_count") for cell in code_cells] == list(
            range(1, len(code_cells) + 1)
        ), f"{ipynb_path.name} code cells are not sequentially executed from 1"
        assert any(cell.get("outputs") for cell in code_cells), (
            f"{ipynb_path.name} has no executed code cell outputs"
        )

        error_outputs = [
            output
            for cell in code_cells
            for output in cell.get("outputs", [])
            if output.get("output_type") == "error"
        ]
        assert error_outputs == [], f"{ipynb_path.name} contains error outputs: {error_outputs}"

        stderr_outputs = [
            output
            for cell in code_cells
            for output in cell.get("outputs", [])
            if output.get("output_type") == "stream" and output.get("name") == "stderr"
        ]
        assert stderr_outputs == [], f"{ipynb_path.name} contains stderr outputs: {stderr_outputs}"

        for idx, cell in enumerate(code_cells, start=1):
            outputs = cell.get("outputs", [])
            png_count = sum(1 for output in outputs if "image/png" in output.get("data", {}))
            assert png_count <= 1, (
                f"{ipynb_path.name} code cell {idx} has {png_count} image/png outputs "
                "(expected <= 1)"
            )
            for output in outputs:
                if output.get("output_type") == "execute_result":
                    raw_plain = output.get("data", {}).get("text/plain", "")
                    plain = "".join(raw_plain) if isinstance(raw_plain, list) else str(raw_plain)
                    assert not plain.startswith("<Figure "), (
                        f"{ipynb_path.name} code cell {idx} leaked a Figure repr: {plain!r}"
                    )
