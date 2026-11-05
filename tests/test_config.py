"""
tests/test_config.py
Tests that config constants are present and sane.
"""

import config


def test_datasets_defined():
    assert isinstance(config.DATASETS, list)
    assert len(config.DATASETS) == 3
    assert "dblp" in config.DATASETS


def test_models_defined():
    assert len(config.MODELS) == 9
    # all three families present
    assert set(config.HOMOGENEOUS_MODELS).issubset(set(config.MODELS))
    assert set(config.RELATIONAL_MODELS).issubset(set(config.MODELS))
    assert set(config.KGE_MODELS).issubset(set(config.MODELS))


def test_every_dataset_has_target_and_classes():
    for ds in config.DATASETS:
        assert ds in config.DATASET_TARGET_NODE, f"{ds} missing target node"
        assert ds in config.DATASET_NUM_CLASSES, f"{ds} missing num classes"
        assert config.DATASET_NUM_CLASSES[ds] > 0


def test_seeds_are_list_of_ints():
    assert isinstance(config.SEEDS, list)
    assert len(config.SEEDS) >= 1
    assert all(isinstance(s, int) for s in config.SEEDS)


def test_split_ratios_sum_to_one():
    assert abs(sum(config.SPLIT_RATIOS) - 1.0) < 1e-6


def test_search_strategies():
    assert "grid" in config.SEARCH_STRATEGIES
    assert "random" in config.SEARCH_STRATEGIES
    assert "bayesian" in config.SEARCH_STRATEGIES


def test_carbon_intensity_positive():
    assert config.EU_CARBON_INTENSITY_GCO2_PER_WH > 0
    assert config.US_CARBON_INTENSITY_GCO2_PER_WH > 0


def test_environments_structure():
    assert isinstance(config.ENVIRONMENTS, dict)
    assert config.ENV_LABEL in config.ENVIRONMENTS, \
        "ENV_LABEL must be a key in ENVIRONMENTS"
    for name, env in config.ENVIRONMENTS.items():
        assert "pue" in env, f"{name} missing pue"
        assert "carbon_intensity" in env, f"{name} missing carbon_intensity"
        assert env["pue"] >= 1.0, f"{name} pue must be >= 1.0"
        assert env["carbon_intensity"] > 0, f"{name} carbon_intensity must be positive"


def test_environments_are_vsc5_and_local():
    """Experiments run on VSC-5 only; local is kept for development."""
    assert set(config.ENVIRONMENTS) == {"vsc5", "local"}


def test_profiler_sample_interval_positive():
    assert config.PROFILER_SAMPLE_INTERVAL_S > 0


def test_training_constants_sane():
    assert config.MAX_EPOCHS > 0
    assert config.EARLY_STOPPING_PATIENCE > 0
    assert config.MIN_EPOCHS <= config.MAX_EPOCHS
    assert config.INFERENCE_RUNS > 0


def test_gnn_search_space_structure():
    space = config.GNN_SEARCH_SPACE
    assert "lr" in space
    assert "hidden_dim" in space
    assert "dropout" in space
    # all values are lists of options
    assert all(isinstance(v, list) for v in space.values())