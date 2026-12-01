"""Smart Network Sensor: LSTM-based NIDS alert forecasting and meta-alert compression."""

from smart_network_sensor.anomalies import (
    META_ALERT_COLUMNS,
    AlertSummary,
    AnomalyWindow,
    aggregate_meta_alerts,
    detect_anomalies,
    summarize_meta_alerts,
)
from smart_network_sensor.model import (
    LSTMForecaster,
    TrainingConfig,
    TrainingResult,
    compute_rmse,
    predict_forecaster,
    train_forecaster,
)
from smart_network_sensor.parsers import (
    ALERT_COLUMNS,
    parse_sotm34,
    parse_threatglass,
    parse_usma_cdx,
)
from smart_network_sensor.plotting import (
    PLOT_STYLE,
    apply_plot_style,
    plot_anomalies,
    plot_prediction_error,
    plot_sid_timeseries,
    plot_training_history,
)
from smart_network_sensor.timeseries import (
    Frequency,
    SupervisedSplit,
    aggregate_by_sid,
    prepare_lstm_split,
    scale_series,
    select_top_sids,
    series_to_supervised,
    split_train_test,
)

__all__ = [
    "ALERT_COLUMNS",
    "META_ALERT_COLUMNS",
    "PLOT_STYLE",
    "AlertSummary",
    "AnomalyWindow",
    "Frequency",
    "LSTMForecaster",
    "SupervisedSplit",
    "TrainingConfig",
    "TrainingResult",
    "aggregate_by_sid",
    "aggregate_meta_alerts",
    "apply_plot_style",
    "compute_rmse",
    "detect_anomalies",
    "parse_sotm34",
    "parse_threatglass",
    "parse_usma_cdx",
    "plot_anomalies",
    "plot_prediction_error",
    "plot_sid_timeseries",
    "plot_training_history",
    "predict_forecaster",
    "prepare_lstm_split",
    "scale_series",
    "select_top_sids",
    "series_to_supervised",
    "split_train_test",
    "summarize_meta_alerts",
    "train_forecaster",
]
