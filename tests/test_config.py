"""单元测试 — config 模块与常量契约（原两个文件合并）"""


import pytest

from neurogenesis_lab.config import (
    DECAY_HIGH_MULTIPLIER,
    DECAY_LOW_MULTIPLIER,
    DENSITY_HIGH_THRESHOLD,
    DENSITY_LOW_THRESHOLD,
    HERITABLE_ATTRS,
    HERITABLE_DYNAMICS_ATTRS,
    HERITABLE_SUBCLASS_ATTRS,
    MOVE_JITTER_RANGE,
    POPULATION_HIGH_THRESHOLD,
    POPULATION_LOW_THRESHOLD,
    REPRO_SHARE_HIGH_MULTIPLIER,
    REPRO_SHARE_LOW_MULTIPLIER,
    REPRO_SHARE_MAX,
    REPRO_SHARE_MIN,
    RESCUED_NEURON_ENERGY,
    SCHEMA_VERSION,
    SPAWN_POSITION_JITTER,
    Config,
    EvolutionParams,
    NetworkParams,
    NeuronParams,
    SimConfig,
    default_config,
    default_sim_config,
    seed_all,
    sim_config_from_dict,
)


class TestConfig:
    def test_default_config(self) -> None:
        cfg = default_config()
        assert cfg.ticks == 10
        assert cfg.seed == 42

    def test_config_frozen(self) -> None:
        cfg = Config()
        with pytest.raises(AttributeError):
            cfg.ticks = 100  # type: ignore


class TestNeuronParams:
    def test_valid(self) -> None:
        params = NeuronParams()
        errors = params.validate()
        assert errors == [], f"默认参数不应有错误: {errors}"

    def test_invalid_tau_m(self) -> None:
        params = NeuronParams(tau_m=-1.0)
        errors = params.validate()
        assert any("tau_m" in e for e in errors)

    def test_invalid_nan(self) -> None:
        params = NeuronParams(v_rest=float("nan"))
        errors = params.validate()
        assert any("v_rest" in e for e in errors)


class TestNetworkParams:
    def test_valid(self) -> None:
        params = NetworkParams()
        errors = params.validate()
        assert errors == []

    def test_invalid_share(self) -> None:
        params = NetworkParams(reproduction_share=1.5)
        errors = params.validate()
        assert any("reproduction_share" in e for e in errors)

    def test_invalid_negative_decay(self) -> None:
        params = NetworkParams(energy_decay=-0.1)
        errors = params.validate()
        assert any("energy_decay" in e for e in errors)

    def test_invalid_non_positive_corpse_ttl(self) -> None:
        params = NetworkParams(corpse_ttl=0)
        errors = params.validate()
        assert any("corpse_ttl" in e for e in errors)

    def test_invalid_negative_scavenger_radius(self) -> None:
        params = NetworkParams(scavenger_radius=-1.0)
        errors = params.validate()
        assert any("scavenger_radius" in e for e in errors)

    def test_invalid_negative_background_current(self) -> None:
        params = NetworkParams(background_current=-0.1)
        errors = params.validate()
        assert any("background_current" in e for e in errors)

    def test_invalid_spontaneous_spike_rate_out_of_range(self) -> None:
        params = NetworkParams(spontaneous_spike_rate=1.2)
        errors = params.validate()
        assert any("spontaneous_spike_rate" in e for e in errors)

    def test_invalid_negative_low_activation_threshold(self) -> None:
        params = NetworkParams(low_activation_threshold=-1)
        errors = params.validate()
        assert any("low_activation_threshold" in e for e in errors)


class TestEvolutionParams:
    def test_valid(self) -> None:
        params = EvolutionParams()
        errors = params.validate()
        assert errors == []

    def test_invalid_amplitude(self) -> None:
        params = EvolutionParams(mutation_amplitude=-0.1)
        errors = params.validate()
        assert any("mutation_amplitude" in e for e in errors)

    def test_min_neurons_zero_is_valid(self) -> None:
        params = EvolutionParams(min_neurons=0)
        errors = params.validate()
        assert errors == []


class TestSimConfig:
    def test_default_sim_config(self) -> None:
        cfg = default_sim_config()
        assert cfg.ticks == 100
        assert cfg.seed == 42
        assert cfg.schema_version == SCHEMA_VERSION

    def test_validate_all_good(self) -> None:
        cfg = SimConfig()
        errors = cfg.validate()
        assert errors == [], f"默认 SimConfig 不应有错误: {errors}"

    def test_validate_invalid_ticks(self) -> None:
        cfg = SimConfig(ticks=-1)
        errors = cfg.validate()
        assert any("ticks" in e for e in errors)

    def test_validate_invalid_dt(self) -> None:
        cfg = SimConfig(dt=0.0)
        errors = cfg.validate()
        assert any("dt" in e for e in errors)

    def test_to_dict(self) -> None:
        cfg = SimConfig()
        d = cfg.to_dict()
        assert d["schema_version"] == SCHEMA_VERSION
        assert d["seed"] == 42
        assert "neuron" in d
        assert "network" in d
        assert "evolution" in d
        assert "corpse_ttl" in d["network"]
        assert "scavenger_radius" in d["network"]
        assert "background_current" in d["network"]
        assert "spontaneous_spike_rate" in d["network"]
        assert "low_activation_threshold" in d["network"]

    def test_sim_config_from_dict_asdict_format(self) -> None:
        """asdict 格式（SimConfig.to_dict() 输出）重建配置。"""
        cfg = sim_config_from_dict(
            {
                "ticks": 200,
                "seed": 7,
                "neuron": {"tau_m": 15.0, "mem_size": 32},
                "network": {"energy_decay": 0.01, "unknown_key": 1},
                "evolution": {"min_neurons": 4},
                "unknown_field": "ignored",
            }
        )
        assert cfg.ticks == 200
        assert cfg.seed == 7
        assert cfg.neuron.tau_m == 15.0
        assert cfg.neuron.mem_size == 32
        assert cfg.network.energy_decay == 0.01
        assert cfg.evolution.min_neurons == 4
        # 未知字段被安全忽略，默认值保持
        assert cfg.dt == 1.0
        assert cfg.network.max_neurons == 50

    def test_sim_config_from_dict_group_format(self) -> None:
        """分组格式（配置编辑器输出）重建配置。"""
        cfg = sim_config_from_dict(
            {
                "simulation": {"ticks": 150, "seed": 9},
                "neuron": {"v_th": -50.0},
            }
        )
        assert cfg.ticks == 150
        assert cfg.seed == 9
        assert cfg.neuron.v_th == -50.0

    def test_sim_config_from_dict_empty(self) -> None:
        """空字典返回默认配置。"""
        cfg = sim_config_from_dict({})
        assert cfg == SimConfig()

    def test_sim_config_from_dict_string_values(self) -> None:
        """字符串值（HTML 表单提交形态）自动转换为数值类型。"""
        cfg = sim_config_from_dict(
            {
                "simulation": {"ticks": "150", "seed": "7", "dt": "0.5"},
                "neuron": {"tau_m": "15.0", "mem_size": "32"},
                "network": {"adaptive_decay": "true", "energy_decay": "0.01"},
            }
        )
        assert cfg.ticks == 150
        assert cfg.seed == 7
        assert cfg.dt == 0.5
        assert cfg.neuron.tau_m == 15.0
        assert cfg.neuron.mem_size == 32
        assert cfg.network.adaptive_decay is True
        assert cfg.network.energy_decay == 0.01
        assert cfg.validate() == []

    def test_sim_config_from_dict_dict_field_string_fallback(self) -> None:
        """dict 字段收到字符串（如表单误提交）时忽略，使用默认值兜底。"""
        cfg = sim_config_from_dict({"evolution": {"fitness_weights": "[object Object]"}})
        assert isinstance(cfg.evolution.fitness_weights, dict)
        assert cfg.evolution.fitness_weights["propagation"] == 1.0
        assert cfg.validate() == []


class TestSeedAll:
    def test_seed_reproducibility(self) -> None:
        import random

        seed_all(123)
        a = random.random()
        seed_all(123)
        b = random.random()
        assert a == b, "同一 seed 应产生相同随机数"


# ======================================================================
# 合并自 test_constants.py：P3 常量正确性测试
# ======================================================================


class TestConstantValues:
    """常量值正确性"""

    def test_density_thresholds(self) -> None:
        assert DENSITY_HIGH_THRESHOLD == 0.8
        assert DENSITY_LOW_THRESHOLD == 0.3

    def test_decay_multipliers(self) -> None:
        assert DECAY_HIGH_MULTIPLIER == 1.2
        assert DECAY_LOW_MULTIPLIER == 0.7

    def test_population_thresholds(self) -> None:
        assert POPULATION_HIGH_THRESHOLD == 0.8
        assert POPULATION_LOW_THRESHOLD == 0.3

    def test_repro_share_multipliers(self) -> None:
        assert REPRO_SHARE_HIGH_MULTIPLIER == 1.3
        assert REPRO_SHARE_LOW_MULTIPLIER == 0.7

    def test_repro_share_bounds(self) -> None:
        assert REPRO_SHARE_MAX == 0.6
        assert REPRO_SHARE_MIN == 0.2

    def test_rescued_neuron_energy(self) -> None:
        assert RESCUED_NEURON_ENERGY == 0.1

    def test_spawn_position_jitter(self) -> None:
        assert SPAWN_POSITION_JITTER == 0.5

    def test_move_jitter_range(self) -> None:
        assert MOVE_JITTER_RANGE == 1.0


class TestHeritableAttrs:
    """遗传属性常量完整性"""

    def test_dynamics_attrs_content(self) -> None:
        expected = ("tau_m", "r_m", "v_th", "v_rest", "v_reset",
                    "spike_cost", "input_gain", "move_cost")
        assert HERITABLE_DYNAMICS_ATTRS == expected

    def test_subclass_attrs_content(self) -> None:
        expected = ("a", "b", "c", "d", "v_peak", "delta_t", "tau_w")
        assert HERITABLE_SUBCLASS_ATTRS == expected

    def test_heritable_attrs_is_concatenation(self) -> None:
        assert HERITABLE_ATTRS == HERITABLE_DYNAMICS_ATTRS + HERITABLE_SUBCLASS_ATTRS

    def test_no_duplicates(self) -> None:
        assert len(set(HERITABLE_ATTRS)) == len(HERITABLE_ATTRS)


class TestAdaptiveDecayUsesConstants:
    """自适应衰减/繁殖使用常量验证"""

    def test_adaptive_decay_high_density(self) -> None:
        from neurogenesis_lab.network import Network
        from neurogenesis_lab.neuron import LIFNeuron

        neurons = {f"n{i}": LIFNeuron(energy=2.0) for i in range(45)}
        net = Network(neurons=neurons, max_neurons=50, adaptive_decay=True)
        # 45/50 = 0.9 > DENSITY_HIGH_THRESHOLD
        result = net._calculate_adaptive_decay(45)
        assert result == net.energy_decay * DECAY_HIGH_MULTIPLIER

    def test_adaptive_decay_low_density(self) -> None:
        from neurogenesis_lab.network import Network
        from neurogenesis_lab.neuron import LIFNeuron

        neurons = {f"n{i}": LIFNeuron(energy=2.0) for i in range(5)}
        net = Network(neurons=neurons, max_neurons=50, adaptive_decay=True)
        # 5/50 = 0.1 < DENSITY_LOW_THRESHOLD
        result = net._calculate_adaptive_decay(5)
        assert result == net.energy_decay * DECAY_LOW_MULTIPLIER

    def test_adaptive_reproduction_high_population(self) -> None:
        from neurogenesis_lab.network import Network
        from neurogenesis_lab.neuron import LIFNeuron

        neurons = {f"n{i}": LIFNeuron(energy=2.0) for i in range(45)}
        net = Network(neurons=neurons, max_neurons=50, adaptive_reproduction=True)
        result = net._calculate_adaptive_reproduction_share(45)
        expected = min(REPRO_SHARE_MAX, net.reproduction_share * REPRO_SHARE_HIGH_MULTIPLIER)
        assert result == expected

    def test_adaptive_reproduction_low_population(self) -> None:
        from neurogenesis_lab.network import Network
        from neurogenesis_lab.neuron import LIFNeuron

        neurons = {f"n{i}": LIFNeuron(energy=2.0) for i in range(5)}
        net = Network(neurons=neurons, max_neurons=50, adaptive_reproduction=True)
        result = net._calculate_adaptive_reproduction_share(5)
        expected = max(REPRO_SHARE_MIN, net.reproduction_share * REPRO_SHARE_LOW_MULTIPLIER)
        assert result == expected


class TestLearningParamsConfig:
    """[learning] TOML 配置加载、校验与序列化往返测试"""

    def test_toml_learning_section_consumed_by_config_builder(self, tmp_path) -> None:
        from argparse import Namespace

        from neurogenesis_lab.cli.config_builder import build_sim_config

        toml_file = tmp_path / "exp.toml"
        toml_file.write_text(
            "[simulation]\nticks = 300\nseed = 42\n\n"
            "[learning]\n"
            "auto_learn_interval = 5\n"
            "min_support = 3\n"
            "max_rules = 1000\n"
            "prediction_reward = 0.2\n"
            "prediction_penalty = 0.05\n"
            "use_arithmetic_prior = false\n",
            encoding="utf-8",
        )
        cfg = build_sim_config(Namespace(config=str(toml_file), ticks=None, seed=None, dt=None))

        assert cfg.learning.auto_learn_interval == 5
        assert cfg.learning.min_support == 3
        assert cfg.learning.max_rules == 1000
        assert cfg.learning.prediction_reward == pytest.approx(0.2)
        assert cfg.learning.prediction_penalty == pytest.approx(0.05)
        assert cfg.learning.use_arithmetic_prior is False
        assert cfg.validate() == []
        assert sim_config_from_dict(cfg.to_dict()).learning == cfg.learning

    def test_experiment_learning_toml_values_applied(self) -> None:
        from argparse import Namespace
        from pathlib import Path

        from neurogenesis_lab.cli.config_builder import build_sim_config

        repo_cfg = Path(__file__).resolve().parents[1] / "experiments" / "experiment_learning.toml"
        cfg = build_sim_config(Namespace(config=str(repo_cfg), ticks=None, seed=None, dt=None))
        assert cfg.learning.auto_learn_interval == 5
        assert cfg.learning.max_rules == 1000
        assert cfg.learning.prediction_reward == pytest.approx(0.2)
        assert cfg.learning.prediction_penalty == pytest.approx(0.05)

    def test_learning_params_validation_rejects_invalid_values(self) -> None:
        from neurogenesis_lab.config import LearningParams

        assert LearningParams(auto_learn_interval=0).validate() != []
        assert LearningParams(min_support=0).validate() != []
        assert LearningParams(max_rules=0).validate() != []
        assert LearningParams(prediction_reward=-0.1).validate() != []
        assert LearningParams(prediction_penalty=-0.1).validate() != []
        cfg = SimConfig(learning=LearningParams(max_rules=0))
        assert any("max_rules" in err for err in cfg.validate())
