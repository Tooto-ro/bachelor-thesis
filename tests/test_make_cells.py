"""
tests/test_make_cells.py
The campaign cell lists: right counts, no duplicates, every line is a valid
`main.py run` call, and the design rules (KGE without feature ablations,
Tier 2 = all models on one ablation) hold.
"""

import shlex
import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parent.parent / "slurm"))

import config
import main
from experiments.ablations import parse_spec
from make_cells import main_cells, tier1_cells, tier2_cells, cpu_cells, write_all


def _parse(line):
    return main.build_parser().parse_args(["run", *shlex.split(line)])


@pytest.mark.parametrize("cells, expected", [
    (main_cells,  9 * 3 * 3 * 3),                       # 243
    # (3 + 4 + 3 edge pairs + 2 sparsify) x 9 models x 3 seeds
    # + 3 feature levels x 3 datasets x 6 non-KGE models x 3 seeds
    (tier1_cells, (10 + 2 * 3) * 9 * 3 + 3 * 3 * 6 * 3),  # 594
    (tier2_cells, 9 * 3),                               # 27
    (cpu_cells,   9 * 3 * len(config.CPU_SEEDS)),       # 81 with 3 seeds
])
def test_counts_and_unique(cells, expected):
    lines = cells()
    assert len(lines) == expected
    assert len(set(lines)) == len(lines)


@pytest.mark.parametrize("cells", [main_cells, tier1_cells, tier2_cells,
                                   cpu_cells])
def test_every_line_is_a_valid_run_call(cells):
    for line in cells():
        args = _parse(line)
        if args.ablation:
            parse_spec(args.ablation)


def test_main_cells_are_clean_searches():
    for line in main_cells():
        args = _parse(line)
        assert args.ablation is None
        assert args.strategy in config.SEARCH_STRATEGIES


def test_tier1_uses_reuse_and_skips_feature_ablations_for_kge():
    for line in tier1_cells():
        args = _parse(line)
        assert args.strategy == "reuse"
        if args.model in config.KGE_MODELS:
            assert not args.ablation.startswith(("feature_noise", "feature_zero"))


def test_tier1_edge_pairs_match_dataset():
    for line in tier1_cells():
        args = _parse(line)
        if args.ablation.startswith("remove_edge_type:"):
            pair = args.ablation.split(":", 1)[1]
            assert pair in config.ABLATION_EDGE_PAIRS[args.dataset]


def test_tier2_all_models_one_ablation():
    args = [_parse(l) for l in tier2_cells()]
    assert {a.model for a in args} == set(config.MODELS)
    assert {a.ablation for a in args} == {config.TIER2_ABLATION}
    assert {a.dataset for a in args} == {config.TIER2_DATASET}
    assert {a.strategy for a in args} == {config.TIER2_STRATEGY}


def test_cpu_cells_are_clean_reuse_on_cpu():
    for line in cpu_cells():
        args = _parse(line)
        assert args.device == "cpu"
        assert args.strategy == "reuse" and args.ablation is None


def test_gpu_lists_use_default_device():
    for cells in (main_cells, tier1_cells, tier2_cells):
        assert all(_parse(l).device == "auto" for l in cells())


def test_write_all(tmp_path):
    counts = write_all(tmp_path)
    for name, n in counts.items():
        lines = (tmp_path / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == n