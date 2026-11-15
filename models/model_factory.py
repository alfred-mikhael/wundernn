"""Model selection, architecture options, and feature metadata for training."""

from models.config import MODELS_WITH_CONFIGURABLE_HEAD
from models.feature_engineering import (
    calibrate_adaptive_ema,
    create_feature_engineering,
)
from models.architectures.gru import GRURegressor
from models.architectures.gru_attention import AttentionGRURegressor
from models.architectures.gru_film import FiLMGRURegressor
from models.architectures.gru_local import LocalStandardGRURegressor
from models.architectures.gru_tcn import GRUWithTCNFeatures
from models.architectures.gru_split import BRANCH_COLUMNS, SplitGRURegressor
from models.architectures.linear_regression import LinearRegressor
from models.architectures.esn import ESNRegressor
from models.architectures.mlp import MLPRegressor
from models.architectures.gru_layer_norm import LayerNormGRURegressor
from models.architectures.lstm import LSTMRegressor
from models.architectures.tcn import TCNRegressor
from models.architectures.transformer import TransformerRegressor

from utils import FEATURE_COLUMNS, calculate_normalization_constants

MODELS = {
    "gru_attention": AttentionGRURegressor,
    "gru_local": LocalStandardGRURegressor,
    "mlp": MLPRegressor,
    "linear": LinearRegressor,
    "esn": ESNRegressor,
    "gru": GRURegressor,
    "gru_tcn": GRUWithTCNFeatures,
    "gru_split": SplitGRURegressor,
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
    if args.model == "gru_local":
        if names not in (["none"], ["local_standard"]):
            raise ValueError("gru_local uses its own local_standard features")
        names = ["local_standard"]
    elif "local_standard" in names and args.model != "gru_split":
        raise ValueError("local_standard features require --model gru_local or gru_split")
    if len(set(names)) != len(names):
        raise ValueError("--features must not contain duplicates")
    if "none" in names and len(names) > 1:
        raise ValueError("--features none cannot be combined with other features")
    args.feature_engineering = names[0] if len(names) == 1 else names
    if args.hidden_size is None:
        args.hidden_size = {"transformer": len(FEATURE_COLUMNS), "esn": 256}.get(args.model, 128)
    head_size = getattr(args, "head_size", None)
    if head_size is not None and args.model not in MODELS_WITH_CONFIGURABLE_HEAD:
        raise ValueError(f"--head-size is not supported by --model {args.model}")
    if head_size is None and args.model in MODELS_WITH_CONFIGURABLE_HEAD:
        args.head_size = 64 if args.model == "gru_split" else 32
    if args.model in ("transformer", "gru_attention") and args.hidden_size % args.attention_heads:
        raise ValueError("--hidden-size must be divisible by --attention-heads")
    if args.normalization_cache is not None and not args.normalize:
        raise ValueError("--normalization-cache requires --normalize")
    if args.normalize and args.model not in ("gru", "gru_tcn", "gru_split", "gru_attention", "gru_film", "lstm", "linear", "esn", "mlp"):
        raise ValueError("--normalize requires gru, gru_tcn, gru_split, gru_film, lstm, linear, esn, or mlp")
    if args.feature_engineering != "none" and args.model not in ("gru", "gru_tcn", "gru_split", "gru_attention", "gru_film", "gru_local", "lstm", "linear", "mlp", "tcn"):
        raise ValueError("--features requires gru, gru_tcn, gru_split, gru_film, gru_local, lstm, linear, mlp, or tcn")
    if getattr(args, "ema_spans", None) is not None:
        if not set(names).intersection(("ewma", "ema_std", "temporal", "adaptive_ema", "local_standard", "lag_profile")):
            raise ValueError("--ema-spans requires ewma, ema_std, temporal, adaptive_ema, lag_profile, or --model gru_local")
        if len(set(args.ema_spans)) != len(args.ema_spans):
            raise ValueError("--ema-spans must not contain duplicates")
        if "lag_profile" in names and (len(args.ema_spans) < 2 or min(args.ema_spans) < 2):
            raise ValueError("lag_profile requires at least two distinct EMA spans >= 2")
        if "adaptive_ema" in names and min(args.ema_spans) < 2:
            raise ValueError("Adaptive EMA spans must be at least 2")
        if "local_standard" in names and (len(args.ema_spans) != 1 or args.ema_spans[0] < 2):
            raise ValueError("local_standard requires one EMA span of at least 2")
    if getattr(args, "volatility_span", None) is not None and "adaptive_ema" not in names:
        raise ValueError("--volatility-span requires --features adaptive_ema")
    if getattr(args, "signed_differences_volatility", 64) < 2:
        raise ValueError("--signed-differences-volatility must be at least 2")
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
    if name == "lag_profile":
        metadata["feature_parameters"] = dict(
            spans=list(compute_features.spans),
            selected_columns=list(compute_features.selected_columns),
            epsilon=compute_features.epsilon,
        )
    if name == "adaptive_ema":
        metadata["feature_parameters"] = dict(
            spans=list(compute_features.spans), calibration=compute_features.calibration,
        )
    if name == "local_standard":
        metadata.update(
            feature_parameters=dict(span=compute_features.span, calibration=compute_features.calibration),
            model_input_count=compute_features.market_size,
            readout_context_count=len(FEATURE_COLUMNS) + compute_features.market_size,
        )
    if name in ("ema_std", "temporal"):
        metadata["feature_parameters"]["spans"] = list(compute_features.spans)
    if name in ("lags", "temporal"):
        metadata["feature_parameters"]["lags"] = list(compute_features.lags)
    if name == "signed_differences":
        metadata["feature_parameters"]["span"] = compute_features.span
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
    if args.model in MODELS_WITH_CONFIGURABLE_HEAD:
        head_size = getattr(args, "head_size", None)
        kwargs["head_size"] = (
            64 if args.model == "gru_split" else 32
        ) if head_size is None else head_size
    if args.model in ("gru", "gru_tcn", "gru_attention", "gru_film", "gru_local", "lstm", "mlp"):
        kwargs["compute_features"] = compute_features
    if args.model == "gru_split" and compute_features is not None:
        metadata = feature_metadata(args.feature_engineering, compute_features)
        name = metadata.get("feature_engineering", args.feature_engineering)
        kwargs["compute_features"] = tuple(
            create_feature_engineering(
                name, metadata["feature_parameters"], feature_columns=columns,
            )
            for columns in BRANCH_COLUMNS
        )
    if args.model == "gru_tcn":
        kwargs.update(k=args.tcn_features, tcn_channels=args.tcn_channels,
                      tcn_blocks=args.tcn_blocks, tcn_kernel_size=args.tcn_kernel_size)
    if args.model in ("transformer", "gru_attention"):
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
        return create_feature_engineering("combined", {"components": components})
    parameters = {}
    if name == "signed_differences":
        parameters["span"] = getattr(args, "signed_differences_volatility", 64)
    if name == "local_standard":
        if train_groups is None and getattr(args, "train_sequences", None) is not None:
            raise ValueError("Local standardization calibration requires selected training groups")
        parameters = dict(
            span=(getattr(args, "ema_spans", None) or [64])[0],
            calibration=calibrate_adaptive_ema(
                args.train, train_groups, seed=args.seed,
                normalization_constants=normalization_constants,
            ),
        )
    if name in ("ewma", "ema_std", "temporal", "adaptive_ema"):
        parameters["spans"] = getattr(args, "ema_spans", None) or [64]
    if name == "lag_profile":
        parameters["spans"] = getattr(args, "ema_spans", None) or [16, 256]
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
    return create_feature_engineering(name, parameters)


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
    model = MODELS[args.model](**kwargs)
    metadata = feature_metadata(args.feature_engineering, compute_features)
    if args.model == "gru_tcn":
        metadata["tcn_input_count"] = metadata["model_input_count"]
        metadata["model_input_count"] = model.gru.input_size
    if args.model == "gru_split":
        metadata.pop("readout_context_count", None)
        metadata["branch_input_counts"] = [branch.gru.input_size for branch in model.branches]
        metadata["model_input_count"] = sum(metadata["branch_input_counts"])
        metadata["branch_features"] = [list(columns) for columns in BRANCH_COLUMNS]
    if hasattr(model, "head1"):
        metadata["head_size"] = model.head1.out_features
    return model, metadata
