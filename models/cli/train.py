"""Command-line interface for sequence-model training."""

import argparse
import math
from pathlib import Path

from models.cli.arguments import positive_int
from models.feature_engineering import FEATURE_CALLBACKS
from models.loss import LOSS_FUNCTIONS
from models.model_factory import MODELS, validate_model_options
from models.resume import resume_arguments
from models.training import fit


def add_data_arguments(parser):
    """Add dataset and run-output options."""
    parser.add_argument("--loader-workers", type=int, default=1,
                        help="PyArrow column-read threads (default: 1; 0 disables Arrow threading); "
                        "one background thread prefetches the next batch")
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("experiments/gru"))
    parser.add_argument(
        "--resume", type=Path, help="run directory or complete-epoch checkpoint"
    )
    parser.add_argument(
        "--additional-epochs",
        type=positive_int,
        help="resume for this many more epochs with a fresh LR schedule and patience counter",
    )
    parser.add_argument(
        "--train-sequences", type=positive_int, help="default: all sequences"
    )
    parser.add_argument(
        "--valid-sequences", type=positive_int, help="default: all sequences"
    )


def add_baseline_arguments(parser):
    """Configure fixed random EMA features and echo-state reservoirs."""
    parser.add_argument("--ema-features", type=positive_int, default=1024)
    parser.add_argument("--ema-min-half-life", type=float, default=1.0)
    parser.add_argument("--ema-max-half-life", type=float, default=4096.0)
    parser.add_argument("--spectral-radius", type=float, default=0.9)
    parser.add_argument("--leak-rate", type=float, default=0.3)
    parser.add_argument("--input-scale", type=float, default=1.0)
    parser.add_argument(
        "--ema-spans",
        type=positive_int,
        nargs="+",
        help="EMA spans for ewma, ema_std, temporal, adaptive_ema, lag_profile, or gru_local "
        "(default: 64; lag_profile: 16 256, at least two distinct spans >= 2; "
        "gru_local takes one span >= 2). lag_profile uses shortest/longest for "
        "relative volatility and longest for standardized level",
    )
    parser.add_argument(
        "--volatility-span",
        type=positive_int,
        help="EW span for adaptive_ema's lagged input-change volatility (default: 256)",
    )
    parser.add_argument(
        "--signed-differences-volatility",
        type=positive_int,
        default=64,
        help="EMA variance span for signed_differences (default: 64, minimum: 2); "
        "independent of --ema-spans",
    )
    parser.add_argument(
        "--lags",
        type=positive_int,
        nargs="+",
        help="past-row offsets for lags/temporal features; first row pads missing history "
        "(default: 1 for lags, none for temporal)",
    )


def add_model_arguments(parser):
    """Add model, normalization, and feature options."""
    add_baseline_arguments(parser)
    parser.add_argument(
        "--hidden-size",
        type=positive_int,
        help="model width, per branch for gru_split "
        "(default: 112 Transformer, 256 ESN, 128 recurrent/MLP)",
    )
    parser.add_argument(
        "--head-size",
        type=positive_int,
        help="nonlinear GRU/LSTM readout width (default: 64 for gru_split, 32 otherwise)",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="gru",
        help="model architecture: GRU (default), auxiliary-conditioned GRU (gru_film), "
        "GRU with causal readout attention (gru_attention), "
        "GRU with learned TCN features (gru_tcn), "
        "separate i0+a and i1+a GRUs with a joint MLP head (gru_split), "
        "locally standardized GRU (gru_local), "
        "GRU with interlayer LayerNorm "
        "and a linear head (gru_layer_norm), LSTM, TCN, Transformer, linear, ESN, or MLP",
    )
    parser.add_argument(
        "--features",
        dest="feature_engineering",
        choices=("none", *(name for name in FEATURE_CALLBACKS if name != "combined")),
        nargs="+",
        default="none",
        help="causal GRU/LSTM/linear/MLP/TCN features; temporal appends EMA means, "
        "EMA standard deviations, and optional lags; ema_std appends only standard deviations; "
        "gru_split applies the same settings independently to both instrument branches",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="standardize inputs using all training rows, including warm-up "
        "(gru, gru_tcn, gru_split, gru_film, lstm, linear, esn, mlp; default: disabled)",
    )
    parser.add_argument(
        "--normalization-cache",
        type=Path,
        help="JSON normalization cache; requires --normalize "
        "(default: <training-file-stem>.normalization.json beside --train)",
    )
    parser.add_argument(
        "--layers",
        type=positive_int,
        default=2,
        help="recurrent layers, Transformer blocks, or MLP hidden layers (default: 2)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="model dropout probability (default: 0.1)",
    )
    parser.add_argument(
        "--attention-heads",
        type=positive_int,
        default=2,
        help="Transformer/GRU attention heads; must divide model width (default: 2)",
    )
    parser.add_argument(
        "--attention-window",
        type=positive_int,
        default=32,
        help="Transformer/GRU attention window including the current row (default: 32)",
    )
    parser.add_argument(
        "--tcn-features",
        type=positive_int,
        default=32,
        help="learned TCN feature dimension k for gru_tcn (default: 32)",
    )
    parser.add_argument(
        "--tcn-channels",
        type=positive_int,
        default=64,
        help="TCN hidden channels (default: 64)",
    )
    parser.add_argument(
        "--tcn-blocks",
        type=positive_int,
        default=4,
        help="TCN residual blocks with exponentially increasing dilation (default: 4)",
    )
    parser.add_argument(
        "--tcn-kernel-size",
        type=positive_int,
        default=3,
        help="TCN convolution kernel size (default: 3)",
    )


def add_training_arguments(parser):
    """Add optimization, batching, and runtime options."""
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=128,
        help="complete sequences per batch",
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=256,
        help="backpropagation window in rows",
    )
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument(
        "--weight-averaging", action="store_true",
        help="save best.pt with 20/60/20 percent weights from epochs k-1/k/k+1; "
        "missing neighbors use epoch k; resume training from last.pt",
    )
    parser.add_argument(
        "--time-limit-seconds",
        type=float,
        default=None,
        help="wall-clock budget for training and validation (default: unlimited); "
        "excludes setup; checked between chunks, with cleanup and saving afterward",
    )
    parser.add_argument(
        "--patience",
        type=positive_int,
        default=5,
        help="early-stopping patience; set equal to --epochs to allow the full cosine schedule",
    )
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--monitor", choices=["wp", "mse"], default="wp")
    parser.add_argument(
        "--loss",
        choices=LOSS_FUNCTIONS,
        default="weighted_clipped_mse",
        help="training objective: raw MSE, target-clipped MSE "
        "([-2, 2]), weighted clipped MSE (default), or Smooth L1 (beta=1)",
    )
    parser.add_argument(
        "--loss-alpha", type=float, default=1.0,
        help="nonnegative exponent for weighted clipped MSE (default: 1; 0 gives clipped MSE)",
    )
    parser.add_argument(
        "--loss-alpha-final", type=float,
        help="enable epoch-based cosine interpolation from --loss-alpha to this exponent",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="AdamW weight decay (default: 1e-3)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-6,
        help="cosine schedule endpoint after --epochs epochs (default: 1e-6)",
    )
    parser.add_argument(
        "--no-lr-scheduler",
        action="store_true",
        help="keep the learning rate constant; early stopping still applies",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-progress", action="store_true")


def validate_training_options(args):
    """Validate numeric optimization settings."""
    if args.loader_workers < 0:
        raise ValueError("--loader-workers must be nonnegative")
    for name in ("loss_alpha", "loss_alpha_final"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.loss != "weighted_clipped_mse" and (
        args.loss_alpha != 1.0 or args.loss_alpha_final is not None
    ):
        raise ValueError("Loss alpha options require --loss weighted_clipped_mse")
    time_limit = getattr(args, "time_limit_seconds", None)
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("--time-limit-seconds must be finite and positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be finite and positive")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        raise ValueError("--min-delta must be finite and nonnegative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("--weight-decay must be finite and nonnegative")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be finite and in [0, 1)")
    if not math.isfinite(args.min_lr) or not 0 < args.min_lr <= args.learning_rate:
        raise ValueError(
            "--min-lr must be positive and no greater than --learning-rate"
        )


def parse_args(argv=None):
    """Parse the CLI without starting a training run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_model_arguments(parser)
    add_training_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.resume is not None:
            args = resume_arguments(parser, argv, args)
        elif args.additional_epochs is not None:
            raise ValueError("--additional-epochs requires --resume")
        validate_model_options(args)
        validate_training_options(args)
    except ValueError as error:
        parser.error(str(error))
    return args


def main():
    fit(parse_args())


if __name__ == "__main__":
    main()
