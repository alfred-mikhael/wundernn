"""Version identifiers for persisted training artifacts."""

CONFIG_SCHEMA_VERSION = 2
MODELS_WITH_CONFIGURABLE_HEAD = frozenset(
    {
        "gru",
        "gru_attention",
        "gru_film",
        "gru_local",
        "gru_split",
        "gru_tcn",
        "lstm",
    }
)
