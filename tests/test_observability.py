"""单元测试 — observability 模块（含日志工厂，原两个文件合并）"""

import gzip
import io
import json
import logging
import random
from pathlib import Path

from neurogenesis_lab.config import SCHEMA_VERSION
from neurogenesis_lab.encoding import Encoder
from neurogenesis_lab.logger import create_logger, log_tick
from neurogenesis_lab.network import Network
from neurogenesis_lab.neuron import IzhikevichNeuron, LIFNeuron
from neurogenesis_lab.observability import (
    JsonlWriter,
    NetworkObserver,
    ObservabilityLogger,
    create_experiment_logger,
)


class TestJsonlWriter:
    def test_write_and_read(self, tmp_path: Path) -> None:
        path = tmp_path / "test.jsonl"
        writer = JsonlWriter(path)
        writer.write([{"a": 1}, {"b": 2}])
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        assert json.loads(lines[0]) == {"a": 1}

    def test_append(self, tmp_path: Path) -> None:
        path = tmp_path / "test.jsonl"
        writer = JsonlWriter(path)
        writer.append({"x": 1})
        writer.append({"y": 2})
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2

    def test_creates_parent_dirs(self, tmp_path: Path) -> None:
        path = tmp_path / "sub" / "dir" / "test.jsonl"
        writer = JsonlWriter(path)
        writer.append({"test": True})
        assert path.exists()


class TestNetworkObserver:
    def _setup(self, ring_network_factory) -> tuple[Network, list[LIFNeuron], NetworkObserver]:
        net = ring_network_factory(n=3, min_neurons=0)
        neurons = list(net.neurons.values())
        observer = NetworkObserver(net, debug_neuron_ids=[neurons[0].id])
        return net, neurons, observer

    def test_get_network_metrics(self, ring_network_factory) -> None:
        net, neurons, observer = self._setup(ring_network_factory)
        metrics = observer.get_network_metrics(1)
        assert metrics["tick"] == 1
        assert metrics["total_neurons"] == 3
        assert metrics["alive_neurons"] == 3
        assert "mean_energy" in metrics
        assert "avg_entropy" in metrics
        assert "active_ratio" in metrics

    def test_get_neuron_metrics(self, ring_network_factory) -> None:
        net, neurons, observer = self._setup(ring_network_factory)
        detail = observer.get_neuron_metrics(neurons[0].id)
        assert detail is not None
        assert detail["neuron_id"] == neurons[0].id
        assert "type" in detail
        assert "spike_count" in detail
        assert "v" in detail

    def test_get_neuron_metrics_unknown(self, ring_network_factory) -> None:
        _, _, observer = self._setup(ring_network_factory)
        assert observer.get_neuron_metrics("nonexistent") is None

    def test_get_learning_metrics(self, ring_network_factory) -> None:
        _, _, observer = self._setup(ring_network_factory)
        metrics = observer.get_learning_metrics()
        assert "total_spikes" in metrics
        assert "pe_moving_avg" in metrics

    def test_get_trend_metrics(self, ring_network_factory) -> None:
        _, _, observer = self._setup(ring_network_factory)
        snapshot = {"prediction_error": 0.5, "births": 1, "deaths": 0}
        trends = observer.get_trend_metrics(1, snapshot)
        assert "pe_moving_avg" in trends
        assert "birth_rate" in trends
        assert "death_rate" in trends

    def test_generate_report_has_schema_version(self, ring_network_factory) -> None:
        _, _, observer = self._setup(ring_network_factory)
        report = observer.generate_report(1)
        assert report["schema_version"] == SCHEMA_VERSION

    def test_debug_with_filter(self) -> None:
        neurons = [LIFNeuron(), IzhikevichNeuron()]
        net = Network(neurons={n.id: n for n in neurons})
        # 过滤追踪 IzhikevichNeuron
        observer = NetworkObserver(
            net,
            neuron_filter=lambda n: type(n).__name__ == "IzhikevichNeuron",
        )
        debug = observer.get_debug_info(1)
        tracked_types = [n["type"] for n in debug["tracked_neurons"]]
        assert "IzhikevichNeuron" in tracked_types

    def test_backward_compat_get_tick_metrics(self, ring_network_factory) -> None:
        _, _, observer = self._setup(ring_network_factory)
        metrics = observer.get_tick_metrics(1)
        assert "tick" in metrics


class TestObservabilityLogger:
    def test_log_tick_and_summary(self, tmp_path: Path, ring_network_factory) -> None:
        path = tmp_path / "run.jsonl"
        net = ring_network_factory(n=1, min_neurons=0)
        observer = NetworkObserver(net)
        logger = ObservabilityLogger(path, debug_mode=False)

        logger.log_tick(observer, 1)
        logger.log_summary(1, observer.get_network_metrics(1))

        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 2
        record = json.loads(lines[0])
        assert "metrics" in record
        summary = json.loads(lines[1])
        assert summary["type"] == "summary"
        assert summary["schema_version"] == SCHEMA_VERSION

    def test_log_config(self, tmp_path: Path) -> None:
        path = tmp_path / "run.jsonl"
        logger = ObservabilityLogger(path)
        logger.log_config({"seed": 42, "ticks": 100})
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        record = json.loads(lines[0])
        assert record["type"] == "config"
        assert record["schema_version"] == SCHEMA_VERSION

    def test_experiment_id_creates_subdir(self, tmp_path: Path) -> None:
        logger = ObservabilityLogger(
            tmp_path / "run.jsonl",
            experiment_id="exp_001",
        )
        assert "exp_001" in str(logger.get_output_path())

    def test_log_interval_sampling(self, tmp_path: Path, ring_network_factory) -> None:
        path = tmp_path / "sampled.jsonl"
        net = ring_network_factory(n=1, min_neurons=0)
        observer = NetworkObserver(net)
        logger = ObservabilityLogger(path, log_interval=2)

        for tick in range(1, 6):
            snapshot = net.tick(tick)
            logger.log_tick(observer, tick, snapshot)
        logger.log_summary(5, observer.get_network_metrics(5))

        lines = path.read_text(encoding="utf-8").strip().split("\n")
        # 仅记录 tick=2,4 + summary
        assert len(lines) == 3
        assert json.loads(lines[0])["metrics"]["tick"] == 2
        assert json.loads(lines[1])["metrics"]["tick"] == 4
        assert json.loads(lines[2])["type"] == "summary"

    def test_gzip_output(self, tmp_path: Path, ring_network_factory) -> None:
        path = tmp_path / "run.jsonl.gz"
        net = ring_network_factory(n=1, min_neurons=0)
        observer = NetworkObserver(net)
        logger = ObservabilityLogger(path)

        snapshot = net.tick(1)
        logger.log_tick(observer, 1, snapshot)
        logger.log_summary(1, observer.get_network_metrics(1))

        with gzip.open(path, "rt", encoding="utf-8") as handle:
            lines = [line.strip() for line in handle.readlines() if line.strip()]
        assert len(lines) == 2
        assert "metrics" in json.loads(lines[0])
        assert json.loads(lines[1])["type"] == "summary"

    def test_output_rotation_by_max_file_size(
        self, tmp_path: Path, ring_network_factory
    ) -> None:
        path = tmp_path / "run.jsonl"
        net = ring_network_factory(n=2, min_neurons=0)
        observer = NetworkObserver(net)
        logger = ObservabilityLogger(path, max_file_size=200)

        logger.log_config({"seed": 42, "ticks": 12})
        for tick in range(1, 13):
            snapshot = net.tick(tick)
            logger.log_tick(observer, tick, snapshot)
        logger.log_summary(12, observer.get_network_metrics(12))

        rotated = sorted(tmp_path.glob("run*.jsonl"))
        assert len(rotated) >= 2, "启用 max_file_size 后应产生轮转文件"

    def test_async_double_buffer_logging(
        self, tmp_path: Path, ring_network_factory
    ) -> None:
        path = tmp_path / "async.jsonl"
        net = ring_network_factory(n=1, min_neurons=0)
        observer = NetworkObserver(net)
        logger = ObservabilityLogger(path, async_mode=True, log_buffer_size=2)

        for tick in range(1, 6):
            snapshot = net.tick(tick)
            logger.log_tick(observer, tick, snapshot)
        logger.log_summary(5, observer.get_network_metrics(5))
        logger.close()

        lines = path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 6
        assert json.loads(lines[-1])["type"] == "summary"


class TestCreateExperimentLogger:
    def test_creates_timestamped_dir(self, tmp_path: Path) -> None:
        logger = create_experiment_logger(tmp_path, "test_exp")
        path = logger.get_output_path()
        assert "test_exp" in str(path)
        assert path.name == "run.jsonl"

    def test_create_experiment_logger_gzip(self, tmp_path: Path) -> None:
        logger = create_experiment_logger(tmp_path, "test_exp", gzip_output=True)
        assert logger.get_output_path().name == "run.jsonl.gz"


class TestRegressionRun:
    """回归测试 — 固定输入校验 jsonl 字段"""

    def test_standard_run_output(self, tmp_path: Path) -> None:
        random.seed(42)
        encoder = Encoder()
        a = LIFNeuron(tau_m=1.0, r_m=30.0, v_th=-64.0)
        b = LIFNeuron()
        net = Network(
            neurons={a.id: a, b.id: b},
            input_current_scale=5.0,
        )
        net.connect(a.id, b.id, weight=1.0, delay=1)

        tokens = encoder.encode_expr("1+1=2")
        events = encoder.to_events(tokens, src_id=a.id)
        net.enqueue(events)

        output_path = tmp_path / "regression.jsonl"
        observer = NetworkObserver(net)
        logger = ObservabilityLogger(output_path)

        for t in range(1, 11):
            snapshot = net.tick(t)
            logger.log_tick(observer, t, snapshot)

        logger.log_summary(10, observer.get_network_metrics(10))

        lines = output_path.read_text(encoding="utf-8").strip().split("\n")
        assert len(lines) == 11, f"应有 10 tick + 1 summary，实际 {len(lines)} 行"

        # 校验每条记录的关键字段
        for line in lines[:-1]:
            record = json.loads(line)
            assert "schema_version" in record, "每条记录应含 schema_version"
            assert "metrics" in record, "每条记录应含 metrics"
            assert "learning" in record, "每条记录应含 learning"
            assert "trends" in record, "每条记录应含 trends"

        summary = json.loads(lines[-1])
        assert summary["type"] == "summary"
        assert summary["schema_version"] == SCHEMA_VERSION


# ======================================================================
# 合并自 test_logger.py：单元测试 — 基础日志模块
# ======================================================================


def test_create_logger_reuses_existing_handler() -> None:
    name = "neurogenesis_test_logger_reuse"

    # 清理同名 logger 的历史 handler，避免外部环境污染
    existing = logging.getLogger(name)
    for handler in list(existing.handlers):
        existing.removeHandler(handler)

    logger1 = create_logger(name)
    handler_count_1 = len(logger1.handlers)

    logger2 = create_logger(name)
    handler_count_2 = len(logger2.handlers)

    assert logger1 is logger2
    assert handler_count_1 == 1
    assert handler_count_2 == 1


def test_log_tick_writes_json_payload() -> None:
    stream = io.StringIO()
    logger = logging.getLogger("neurogenesis_test_logger_payload")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)

    log_tick(logger, tick=7, module="network", message="step done", alive=3, spikes=5)

    raw = stream.getvalue().strip()
    payload = json.loads(raw)
    assert payload["tick"] == 7
    assert payload["module"] == "network"
    assert payload["message"] == "step done"
    assert payload["alive"] == 3
    assert payload["spikes"] == 5


def test_learning_metrics_persisted_to_jsonl(tmp_path, ring_network_factory) -> None:
    """snapshot 中的学习指标写入 run.jsonl 的 auto_learning 与 summary 的 learning_summary。"""
    net = ring_network_factory(n=4, max_neurons=20, energy_cap=5.0)
    observer = NetworkObserver(net)
    path = tmp_path / "run.jsonl"
    logger = ObservabilityLogger(path)

    snapshot = net.tick(1)
    snapshot["rule_count"] = 7
    snapshot["prediction_accuracy"] = 0.5
    snapshot["rule_accuracy"] = 0.25
    snapshot["rule_coverage"] = 0.5
    snapshot["prior_accuracy"] = 1.0
    snapshot["combined_accuracy"] = 1.0
    logger.log_tick(observer, 1, snapshot)
    learn_summary = {"rule_count": 7, "rule_accuracy": 0.25, "prior_accuracy": 1.0}
    logger.log_summary(1, observer.get_network_metrics(1), learn_summary=learn_summary)
    logger.close()

    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["auto_learning"]["rule_accuracy"] == 0.25
    assert lines[0]["auto_learning"]["prior_accuracy"] == 1.0
    assert lines[0]["auto_learning"]["rule_count"] == 7
    assert lines[1]["learning_summary"] == learn_summary
