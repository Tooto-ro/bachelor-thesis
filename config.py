import os
from dotenv import load_dotenv

load_dotenv()

# environment
# Which environment this process is running in. Set via .env per machine.
# Must be a key in ENVIRONMENTS below. Experiments run on VSC-5 only;
# "local" is for development / smoke tests on the laptop.
ENV_LABEL = os.getenv("ENV_LABEL", "local")

# Per-environment energy accounting.
#   pue              — Power Usage Effectiveness (facility overhead multiplier).
#                      1.0 = no datacenter cooling overhead (e.g. a laptop).
#                      Datacenters are typically 1.4-1.6; efficient ones lower.
#   carbon_intensity — gCO2eq per Wh of the electricity supplying this machine.
#
# co2 is DERIVED at analysis time, not measured:
#   co2_grams = energy_wh * pue * carbon_intensity
# Because energy_wh is the ground-truth stored measurement, CO2 can always be
# recomputed when better PUE / carbon figures arrive — no re-runs needed.
#
# NOTE: vsc5 values are placeholders pending real figures from the operators.
ENVIRONMENTS = {
    "local": {
        # development only: laptop, no datacenter cooling, Austrian grid.
        "pue":              1.00,
        "carbon_intensity": 0.110,   # gCO2/Wh, Austria grid avg (hydro-heavy) — verify
        "description":      "Local Windows machine, RTX 5070 (whole-GPU power, incl. background)",
    },
    "vsc5": {
        # VSC-5 HPC, hot-water cooled (expected low PUE). Exclusive node per job.
        "pue":              1.10,    # placeholder — request actual figure from VSC-5
        "carbon_intensity": 0.110,   # placeholder — request sourcing from VSC-5
        "description":      "VSC-5 HPC, NVIDIA A40, exclusive SLURM node",
    },
}

# datasets
DATASETS = ["dblp", "acm", "imdb"]

# Target node type per dataset — classify target
DATASET_TARGET_NODE = {
    "dblp":    "author",
    "acm":     "paper",
    "imdb":    "movie",
}

# Number of classes per dataset
DATASET_NUM_CLASSES = {
    "dblp":    4,
    "acm":     3,
    "imdb":    3,
}

# models
# Grouped by family for analysis layer
HOMOGENEOUS_MODELS  = ["gcn", "graphsage", "gat"]
RELATIONAL_MODELS   = ["rgcn"]
HETERO_MODELS       = ["hgt", "simplehgn"] # native HeteroData input (no padding)
KGE_MODELS          = ["transe", "distmult", "complex"]
MODELS              = (HOMOGENEOUS_MODELS + RELATIONAL_MODELS
                       + HETERO_MODELS + KGE_MODELS)

# search strategies
SEARCH_STRATEGIES = ["grid", "random", "bayesian"]
# 'reuse' = no search: borrow the best-val clean winner's config (Tier-1
# ablation studies). Valid for train, but not itself a search strategy.
ALL_STRATEGIES = SEARCH_STRATEGIES + ["reuse"]

# seeds
SEEDS = [42, 123, 456]

# train / val / test split ratios
SPLIT_RATIOS = (0.6, 0.2, 0.2)

# hyperparameter search spaces
# TODO: implement proper search and replace the values below

# Shared GNN space (homogeneous + relational models)
GNN_SEARCH_SPACE = {
    "lr":          [1e-3, 1e-4],           # learning rate
    "hidden_dim":  [64, 128, 256],         # hidden layer width
    "num_layers":  [2, 3],                 # message passing depth
    "dropout":     [0.3, 0.5],             # dropout rate
    "weight_decay":[0.0, 1e-5],            # L2 regularisation
}

# model-specific searchable hyperparameters, merged into GNN_SEARCH_SPACE
# by the search for the model at hand. Add e.g. "rgcn": {"num_bases": [...]}
# here to make further architecture knobs searchable.
MODEL_SEARCH_EXTRAS = {
    "gat": {"heads": [2, 4, 8]},           # attention heads
    "hgt": {"heads": [2, 4, 8]},           # matches GAT for family symmetry
    "simplehgn": {"heads": [2, 4, 8]},     # attention heads (hidden layers)
}

# KGE search: one trial = phase 1 (embeddings) + phase 2 (MLP classifier),
# searched jointly. Grid size 2*3*2*2*2 = 48 — same as the GNN grid.
KGE_SEARCH_SPACE = {
    "lr":            [1e-3, 1e-4],         # phase-1 embedding lr
    "embedding_dim": [64, 128, 256],
    "mlp_lr":        [1e-3, 1e-4],         # phase-2 classifier lr
    "mlp_hidden":    [64, 128],
    "mlp_dropout":   [0.3, 0.5],
}

# fixed KGE constants (not searched — kept comparable across models;
# make searchable later via the KGE space if needed)
KGE_BATCH_SIZE  = 1024                     # phase-1 minibatch size
KGE_NEG_PER_POS = 1                        # negatives per positive triple
KGE_MARGIN      = 1.0                      # TransE margin ranking loss

# Number of trials for random and Bayesian search
RANDOM_SEARCH_TRIALS  = 30 #30
BAYESIAN_SEARCH_TRIALS = 40 #40

# training
MAX_EPOCHS              = 500          # hard safety ceiling (protocol normally stops via LR decay)
EARLY_STOPPING_PATIENCE = 20           # legacy fallback if lr_decay disabled
MIN_EPOCHS              = 10           # don't stop before this regardless

# learning-rate decay protocol (Dwivedi et al., 2022):
# ReduceLROnPlateau — halve the LR when val loss stalls for LR_DECAY_PATIENCE
# epochs; stop training once the LR falls below LR_MIN.
LR_DECAY_FACTOR   = 0.5
LR_DECAY_PATIENCE = 10                 # epochs without val improvement before halving
LR_MIN            = 1e-6               # training stops when LR decays below this

# inference
INFERENCE_RUNS = 1000                  # forward passes per trained model
INFERENCE_MIN_DURATION_S = 60            # minimum length of the energy window (s)

# ablation campaign (read by slurm/make_cells.py)
# Tier 1: every ablation below, all models, all datasets, all seeds, with the
#         best clean config (strategy "reuse"). Feature ablations are skipped
#         for KGE models: they never see node features, so the run would be
#         identical to the clean one.
ABLATION_EDGE_PAIRS = {                # remove_edge_type, one relation at a time
    "dblp": ["author-paper", "paper-term", "paper-conference"],
    "acm":  ["paper-paper", "paper-author", "paper-subject", "paper-term"],
    "imdb": ["movie-director", "movie-actor", "movie-keyword"],
}
ABLATION_STRUCTURE_LEVELS = ["sparsify:0.25", "sparsify:0.5"]
ABLATION_FEATURE_LEVELS   = ["feature_noise:0.1", "feature_noise:0.5",
                             "feature_zero:0.3"]
# Tier 2: re-tuned ablation — full search on the ablated graph, all models
TIER2_DATASET  = "dblp"
TIER2_ABLATION = "sparsify:0.5"
TIER2_STRATEGY = "bayesian"
# CPU comparison: each model's best clean GPU config (strategy "reuse"),
# retrained and run for inference on the CPU of the same node type
CPU_SEEDS = SEEDS

# smoke-test mode (set by slurm/smoke.slurm): tiny budgets that only prove
# the cluster path works end to end — never used for thesis results
if os.getenv("THESIS_SMOKE") == "1":
    RANDOM_SEARCH_TRIALS = 2
    BAYESIAN_SEARCH_TRIALS = 2
    MAX_EPOCHS = 5
    INFERENCE_MIN_DURATION_S = 2

# paths
# DATA_ROOT is the base for everything a run reads or writes. Default "."
# (project root) keeps the laptop behaviour; on VSC set it in .env to an
# absolute path on $DATA, e.g. /gpfs/data/fs12345/<user>/thesis
DATA_ROOT       = os.getenv("DATA_ROOT", ".")
DATA_RAW_DIR    = os.path.join(DATA_ROOT, "data", "raw")     # dataset downloads
DATA_CACHE_DIR  = os.path.join(DATA_ROOT, "data", "cache")   # cached splits
CHECKPOINT_DIR  = os.path.join(DATA_ROOT, "checkpoints")     # model checkpoints
LOG_DIR         = os.path.join(DATA_ROOT, "logs")            # log events (local backend)
RESULTS_DIR     = os.path.join(DATA_ROOT, "results")         # run records (files backend)

# green AI constants
EU_CARBON_INTENSITY_GCO2_PER_WH = 0.276   # gCO2eq per Wh, EU grid average
US_CARBON_INTENSITY_GCO2_PER_WH = 0.386   # gCO2eq per Wh, US grid average (for comparison)

# profiler
PROFILER_SAMPLE_INTERVAL_S = 0.2      # background thread sampling interval in seconds

# database
# DB_BACKEND: "postgres" (laptop analysis) or "files" (cluster — one JSON per
# run under RESULTS_DIR, loaded into Postgres later with sync.py)
DB_BACKEND   = os.getenv("DB_BACKEND", "postgres")
DATABASE_URL = os.getenv("DATABASE_URL")

# s3 / logging
# LOG_BACKEND: "local" (JSON files under LOG_DIR — cluster default) or "s3"
LOG_BACKEND     = os.getenv("LOG_BACKEND", "local")
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", None)   # None = real AWS
S3_BUCKET       = os.getenv("S3_BUCKET", "thesis-logs")
AWS_REGION      = os.getenv("AWS_REGION", "us-east-1")