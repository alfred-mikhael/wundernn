"""Model selection, architecture options, and feature metadata for training."""

from models.feature_engineering import FEATURE_CALLBACKS
from models.architectures.gru import GRURegressor
from models.architectures.linear_regression import LinearRegressor
from models.architectures.esn import ESNRegressor
from models.architectures.mlp import MLPRegressor
from models.architectures.gru_layer_norm import LayerNormGRURegressor
from models.architectures.lstm import LSTMRegressor
from models.architectures.tcn import TCNRegressor
from models.architectures.transformer import TransformerRegressor

from utils import FEATURE_COLUMNS, calculate_normalization_constants

MODELS = {
    "mlp": MLPRegressor,
    "linear": LinearRegressor,
    "esn": ESNRegressor,
    "gru": GRURegressor,
    "gru_layer_norm": LayerNormGRURegressor,
    "lstm": LSTMRegressor,
    "tcn": TCNRegressor,
    "transformer": TransformerRegressor,
}


def validate_model_options(args):
    """Apply the default width and reject incompatible architecture options."""
    if args.hidden_size is None:
        args.hidden_size = {"transformer": len(FEATURE_COLUMNS), "esn": 256}.get(args.model, 128)
    if args.model == "transformer" and args.hidden_size % args.attention_heads:
        raise ValueError("--hidden-size must be divisible by --attention-heads")
    if args.normalization_cache is not None and not args.normalize:
        raise ValueError("--normalization-cache requires --normalize")
    if args.normalize and args.model not in ("gru", "lstm", "linear", "esn", "mlp"):
        raise ValueError("--normalize requires gru, lstm, linear, esn, or mlp")
    if args.feature_engineering != "none" and args.model not in ("gru", "lstm", "linear", "mlp"):
        raise ValueError("--features requires gru, lstm, linear, or mlp")
    if getattr(args, "ema_spans", None) is not None:
        if args.feature_engineering not in ("ewma", "ema_std", "temporal"):
            raise ValueError("--ema-spans requires --features ewma, ema_std, or temporal")
        if args.feature_engineering == "ewma" and len(args.ema_spans) != 1:
            raise ValueError("--features ewma accepts one span; use temporal for multiple spans")
        if len(set(args.ema_spans)) != len(args.ema_spans):
            raise ValueError("--ema-spans must not contain duplicates")
    if getattr(args, "lags", None) is not None:
        if args.feature_engineering not in ("lags", "temporal"):
            raise ValueError("--lags requires --features lags or temporal")
        if len(set(args.lags)) != len(args.lags):
            raise ValueError("--lags must not contain duplicates")
    if args.tcn_kernel_size < 2:
        raise ValueError("--tcn-kernel-size must be at least 2")


def feature_metadata(name, compute_features):
    """Describe augmented inputs, retaining metadata used by older checkpoints."""
    metadata = {
        "model_input_count": (
            len(FEATURE_COLUMNS)
            if compute_features is None
            else compute_features.output_size
        ),
        "feature_parameters": {},
    }
    if name == "ewma":
        metadata.update(
            feature_parameters={"span": compute_features.span},
            ewma_features=list(FEATURE_COLUMNS),
            ewma_span=compute_features.span,
            ewma_feature_definition="x_t - EWMA_t; current row included",
        )
    if name == "random_ema":
        metadata["feature_parameters"] = {
            key: getattr(compute_features, key)
            for key in ("num_features", "min_half_life", "max_half_life", "seed")
        }
    if name in ("ema_std", "temporal"):
        metadata["feature_parameters"]["spans"] = list(compute_features.spans)
    if name in ("lags", "temporal"):
        metadata["feature_parameters"]["lags"] = list(compute_features.lags)
    return metadata


def model_kwargs(args, compute_features):
    """Translate architecture options into model constructor arguments."""
    if args.model == "linear":
        return dict(compute_features=compute_features)
    if args.model == "esn":
        return dict(hidden_size=args.hidden_size, spectral_radius=args.spectral_radius,
                    leak_rate=args.leak_rate, input_scale=args.input_scale, seed=args.seed)
    if args.model == "tcn":
        return dict(
            channels=args.tcn_channels,
            num_blocks=args.tcn_blocks,
            kernel_size=args.tcn_kernel_size,
            dropout=args.dropout,
        )
    kwargs = dict(
        hidden_size=args.hidden_size,
        num_layers=args.layers,
        dropout=args.dropout,
    )
    if args.model in ("gru", "lstm", "mlp"):
        kwargs["compute_features"] = compute_features
    elif args.model == "transformer":
        kwargs.update(
            num_heads=args.attention_heads,
            window_size=args.attention_window,
        )
    return kwargs


def build_model(args, *, compute_features=None):
    """Build a CPU model with registered or injected features and metadata."""
    if compute_features is None and args.feature_engineering != "none":
        parameters = {}
        if args.feature_engineering == "ewma":
            parameters["span"] = (getattr(args, "ema_spans", None) or [64])[0]
        if args.feature_engineering in ("ema_std", "temporal"):
            parameters["spans"] = getattr(args, "ema_spans", None) or [64]
        if args.feature_engineering in ("lags", "temporal"):
            default_lags = [1] if args.feature_engineering == "lags" else []
            parameters["lags"] = getattr(args, "lags", None) or default_lags
        if args.feature_engineering == "random_ema":
            parameters = dict(num_features=args.ema_features, min_half_life=args.ema_min_half_life,
                              max_half_life=args.ema_max_half_life, seed=args.seed)
        compute_features = FEATURE_CALLBACKS[args.feature_engineering](**parameters)
    kwargs = model_kwargs(args, compute_features)
    if args.normalize:
        print(
            f"Loading or calculating normalization constants: {args.normalization_cache}",
            flush=True,
        )
        kwargs["normalization_constants"] = calculate_normalization_constants(
            args.train, cache_path=args.normalization_cache
        )
    return MODELS[args.model](**kwargs), feature_metadata(
        args.feature_engineering, compute_features
    )
