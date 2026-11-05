# All 9 models x 3 datasets, seed 42 only, minimal budgets
$ErrorActionPreference = "Continue"
$models   = "gcn","graphsage","gat","rgcn","hgt","simplehgn","transe","distmult","complex"
$datasets = "dblp","acm","imdb"
$edge     = @{ "dblp"="remove_edge_type:author-paper"
               "acm" ="remove_edge_type:paper-author"
               "imdb"="remove_edge_type:movie-actor" }

foreach ($d in $datasets) { foreach ($m in $models) {
    # clean: random + bayesian (2 trials each)
    python main.py run --model $m --dataset $d --strategy random   --seed 42
    python main.py run --model $m --dataset $d --strategy bayesian --seed 42
    # Tier 1: reuse, one edge removal + one sparsify
    python main.py run --model $m --dataset $d --strategy reuse --seed 42 --ablation $edge[$d]
    python main.py run --model $m --dataset $d --strategy reuse --seed 42 --ablation "sparsify:0.5"
} }

# one grid search (full 48) so the strategy plots have a grid point
python main.py run --model gcn --dataset dblp --strategy grid --seed 42
# one Tier-2 re-search so the T2 path is exercised
python main.py run --model gcn --dataset dblp --strategy bayesian --seed 42 --ablation "sparsify:0.5"

python main.py status
python analysis/report.py