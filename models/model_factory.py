"""Model selection, architecture options, and feature metadata for training."""

from models.feature_engineering import FEATURE_CALLBACKS
from models.adaptive_ema import calibrate_adaptive_ema
from models.architectures.gru import GRURegressor
from models.architectures.gru_film import FiLMGRURegressor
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
    "gru_film": FiLMGRURegressor,
    "gru_layer_norm": LayerNormGRURegressor,
    "lstm": LSTMRegressor,
    "tcn": TCNRegressor,
    "transformer": TransformerRegressor,
}


def validate_model_options(args):
    """Apply the default width and reject incompatible architecture options."""
    names = args.feature_engineering
    names = [names] if isinstance(names, str) else names
    if len(set(names)) != len(names):
        raise ValueError("--features must not contain duplicates")
    if "none" in names and len(names) > 1:
        raise ValueError("--features none cannot be combined with other features")
    args.feature_engineering = names[0] if len(names) == 1 else names
    if args.hidden_size is None:
        args.hidden_size = {"transformer": len(FEATURE_COLUMNS), "esn": 256}.get(args.model, 128)
    if args.model == "transformer" and args.hidden_size % args.attention_heads:
        raise ValueError("--hidden-size must be divisible by --attention-heads")
    if args.normalization_cache is not None and not args.normalize:
        raise ValueError("--normalization-cache requires --normalize")
    if args.normalize and args.model not in ("gru", "gru_film", "lstm", "linear", "esn", "mlp"):
        raise ValueError("--normalize requires gru, gru_film, lstm, linear, esn, or mlp")
    if args.feature_engineering != "none" and args.model not in ("gru", "gru_film", "lstm", "linear", "mlp", "tcn"):
        raise ValueError("--features requires gru, gru_film, lstm, linear, mlp, or tcn")
    if getattr(args, "ema_spans", None) is not None:
        if not set(names).intersection(("ewma", "ema_std", "temporal", "adaptive_ema")):
            raise ValueError("--ema-spans requires --features ewma, ema_std, temporal, or adaptive_ema")
        if len(set(args.ema_spans)) != len(args.ema_spans):
            raise ValueError("--ema-spans must not contain duplicates")
        if "adaptive_ema" in names and min(args.ema_spans) < 2:
            raise ValueError("Adaptive EMA spans must be at least 2")
    if getattr(args, "volatility_span", None) is not None and "adaptive_ema" not in names:
        raise ValueError("--volatility-span requires --features adaptive_ema")
    if getattr(args, "lags", None) is not None:
        if not set(names).intersection(("lags", "temporal")):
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
    if isinstance(name, (list, tuple)) or name == "combined":
        metadata.update(
            feature_engineering="combined",
            feature_parameters={"components": compute_features.components},
        )
        return metadata
    if name == "ewma":
        metadata.update(
            feature_parameters={"spans": list(compute_features.spans)},
            ewma_features=list(FEATURE_COLUMNS),
            ewma_spans=list(compute_features.spans),
            ewma_feature_definition="x_t - EWMA_t; current row included",
        )
        if len(compute_features.spans) == 1:
            metadata["ewma_span"] = compute_features.span
    if name == "random_ema":
        metadata["feature_parameters"] = {
            key: getattr(compute_features, key)
            for key in ("num_features", "min_half_life", "max_half_life", "seed")
        }
    if name == "adaptive_ema":
        metadata["feature_parameters"] = dict(
            spans=list(compute_features.spans), calibration=compute_features.calibration,
        )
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
            compute_features=compute_features,
        )
    kwargs = dict(
        hidden_size=args.hidden_size,
        num_layers=args.layers,
        dropout=args.dropout,
    )
    if args.model in ("gru", "gru_film", "lstm", "mlp"):
        kwargs["compute_features"] = compute_features
    elif args.model == "transformer":
        kwargs.update(
            num_heads=args.attention_heads,
            window_size=args.attention_window,
        )
    return kwargs


def build_features(args, name, *, train_groups=None, normalization_constants=None):
    """Build one callback or combine independent callbacks in CLI order."""
    if isinstance(name, (list, tuple)):
        components = []
        for item in name:
            callback = build_features(args, item, train_groups=train_groups,
                                      normalization_constants=normalization_constants)
            components.append(dict(name=item, parameters=feature_metadata(item, callback)["feature_parameters"]))
        return FEATURE_CALLBACKS["combined"](components)
    parameters = {}
    if name in ("ewma", "ema_std", "temporal", "adaptive_ema"):
        parameters["spans"] = getattr(args, "ema_spans", None) or [64]
    if name == "adaptive_ema":
        if train_groups is None and getattr(args, "train_sequences", None) is not None:
            raise ValueError("Adaptive EMA calibration requires the selected training groups")
        parameters["calibration"] = calibrate_adaptive_ema(
            args.train, train_groups, seed=args.seed,
            volatility_span=getattr(args, "volatility_span", None) or 256,
            normalization_constants=normalization_constants,
        )
    if name in ("lags", "temporal"):
        parameters["lags"] = getattr(args, "lags", None) or ([1] if name == "lags" else [])
    if name == "random_ema":
        parameters = dict(num_features=args.ema_features, min_half_life=args.ema_min_half_life,
                          max_half_life=args.ema_max_half_life, seed=args.seed)
    return FEATURE_CALLBACKS[name](**parameters)


def build_model(args, *, compute_features=None, train_groups=None):
    """Build a CPU model with registered or injected features and metadata."""
    normalization = None
    if args.normalize:
        print(
            f"Loading or calculating normalization constants: {args.normalization_cache}",
            flush=True,
        )
        normalization = calculate_normalization_constants(
            args.train, cache_path=args.normalization_cache
        )
    if compute_features is None and args.feature_engineering != "none":
        compute_features = build_features(args, args.feature_engineering, train_groups=train_groups,
                                          normalization_constants=normalization)
    kwargs = model_kwargs(args, compute_features)
    if normalization is not None:
        kwargs["normalization_constants"] = normalization
    return MODELS[args.model](**kwargs), feature_metadata(
        args.feature_engineering, compute_features
    )
