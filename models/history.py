"""CSV reports, training histories, learning curves, and experiment plots."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def epoch_metrics(epoch, training, validation, learning_rate, next_learning_rate):
    """Describe an epoch using the stable history/checkpoint column names."""
    return dict(
        epoch=epoch,
        train_loss=training["loss"],
        train_mse=training["mse"],
        valid_mse=validation["mse"],
        valid_wp=validation["weighted_pearson"],
        valid_unscored_wp=validation.get("unscored_weighted_pearson", float("nan")),
        valid_all_wp=validation.get("all_weighted_pearson", float("nan")),
        valid_t0_wp=validation["t0"],
        valid_t1_wp=validation["t1"],
        learning_rate=learning_rate,
        next_learning_rate=next_learning_rate,
    )


def write_csv(path, rows):
    """Write all columns, including metrics introduced after a resumed epoch."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_history(output, history):
    """Save all completed epochs and refresh their learning curves."""
    write_csv(output / "history.csv", history)
    plot_history(output / "learning_curves.png", history)


def plot_history(path, history):
    """Plot raw MSE, global validation WP, and the learning rate used."""
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [r["train_mse"] for r in history], "o-", label="Training")
    axes[0].plot(
        epochs,
        [r["valid_mse"] for r in history],
        "o-",
        label="Validation (scored rows)",
    )
    axes[0].set(ylabel="MSE", xlabel="Epoch", title="Loss")
    axes[0].legend()
    for key, label in (
        ("valid_wp", "Scored rows"),
        ("valid_unscored_wp", "Unscored rows"),
        ("valid_all_wp", "All eligible rows"),
    ):
        axes[1].plot(
            epochs, [r.get(key, float("nan")) for r in history], "o-", label=label,
        )
    axes[1].legend()
    axes[1].set(
        ylabel="Global Weighted Pearson",
        xlabel="Epoch",
        title="Validation score",
    )
    axes[2].step(epochs, [r["learning_rate"] for r in history], where="post")
    axes[2].set(
        ylabel="Learning rate",
        xlabel="Epoch",
        title="Learning rate used",
        yscale="log",
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_timescale_results(probes, grus, path):
    """Plot EMA horizon comparisons and GRU confirmation across seeds."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for adaptive in (False, True):
        selected = sorted(
            (
                p
                for p in probes
                if p["slots"][0] is not None and p["slots"][0]["adaptive"] == adaptive
            ),
            key=lambda p: p["slots"][0]["span"],
        )
        axes[0].plot(
            [p["slots"][0]["span"] for p in selected],
            [p["development"]["weighted_pearson"] for p in selected],
            "o-",
            label="volatility-scaled" if adaptive else "fixed",
        )
    baseline = next(
        p["development"]["weighted_pearson"] for p in probes if p["name"] == "raw"
    )
    axes[0].axhline(baseline, linestyle="--", label="raw only", color="gray")
    axes[0].set(
        xscale="log",
        xlabel="Base EMA span (rows)",
        ylabel="Development global WP",
        title="MLP screening",
    )
    axes[0].legend()
    if grus:
        names = list(grus)
        values = [grus[name]["mean"]["weighted_pearson"] for name in names]
        errors = [grus[name]["seed_std"]["weighted_pearson"] or 0.0 for name in names]
        axes[1].errorbar(range(len(names)), values, yerr=errors, fmt="o")
        axes[1].set_xticks(range(len(names)), names, rotation=75, ha="right")
    axes[1].set(
        ylabel="Development global WP",
        title="GRU confirmation (seed standard deviation)",
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def report_epoch(row, loss_name, stale, patience, time_remaining):
    """Print the learning-rate transition and completed epoch metrics."""
    learning_rate = row["learning_rate"]
    if row["next_learning_rate"] < learning_rate:
        print(
            f"Cosine annealing: learning rate {learning_rate:g} -> "
            f"{row['next_learning_rate']:g}",
            flush=True,
        )
    print(
        f"Train loss ({loss_name}) {row['train_loss']:.6f}; "
        f"train MSE {row['train_mse']:.6f}; validation MSE {row['valid_mse']:.6f}; "
        f"Global WP (scored) {row['valid_wp']:.6f}; "
        f"WP (unscored) {row.get('valid_unscored_wp', float('nan')):.6f}; "
        f"WP (all eligible) {row.get('valid_all_wp', float('nan')):.6f}; "
        f"LR {learning_rate:g}; "
        f"patience {stale}/{patience}; experiment remaining time {time_remaining if time_remaining else 'N/A'}",
        flush=True,
    )
