"""Charts for the MVP outputs, saved as PNG files for the log and Presentation 1."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREY, LIGHTBLUE = "#1F4E79", "#E07B39", "#8C8C8C", "#7FA7CF"


def _style(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, fontsize=12, loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def weekly_sales_trend(sales, path):
    weekly = sales.set_index("Date")["Sales"].resample("W").sum() / 1e6
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(weekly.index, weekly.values, color=BLUE, linewidth=1.5)
    _style(ax, "Total weekly sales, all stores (cleaned data)", "", "Sales (millions)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def actual_vs_predicted(valid, pred_col, path, n_stores=3):
    stores = valid.groupby("Store")["Sales"].sum().nlargest(n_stores).index
    fig, axes = plt.subplots(n_stores, 1, figsize=(10, 2.6 * n_stores), sharex=True)
    for ax, s in zip(axes, stores):
        d = valid[valid["Store"] == s].sort_values("Date")
        ax.plot(d["Date"], d["Sales"], color=BLUE, label="Actual", linewidth=1.6)
        ax.plot(d["Date"], d[pred_col], color=ORANGE, label="Forecast", linewidth=1.6, linestyle="--")
        _style(ax, f"Store {s}", "", "Daily sales")
    axes[0].legend(loc="upper right", frameon=False)
    fig.suptitle("Actual vs forecast sales, 6-week validation period", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def error_by_store_type(table, path):
    """table: DataFrame with StoreType, model, rmspe."""
    pivot = table.pivot(index="StoreType", columns="model", values="rmspe")
    fig, ax = plt.subplots(figsize=(7, 4))
    pivot = pivot[[c for c in ["Naive median", "Random forest", "Gradient boosting (calibrated)"] if c in pivot.columns]]
    pivot.plot(kind="bar", ax=ax, color=[GREY, LIGHTBLUE, BLUE][: pivot.shape[1]], width=0.75)
    _style(ax, "Validation RMSPE by store type (lower is better)", "Store type", "RMSPE")
    ax.tick_params(axis="x", rotation=0)
    ax.set_ylim(0, pivot.values.max() * 1.3)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def feature_importance(importance, path, top=12):
    df = pd.DataFrame(importance, columns=["feature", "importance"]).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(df["feature"], df["importance"], color=BLUE)
    _style(ax, f"Random forest: top {top} features", "Importance", "")
    ax.grid(axis="x", alpha=0.3)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def store_forecast_chart(history, forecast, store, path, weeks_history=8):
    h = history[(history["Store"] == store) & (history["Date"] > history["Date"].max() - pd.Timedelta(weeks=weeks_history))]
    f = forecast[(forecast["Store"] == store)].sort_values("Date")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(h["Date"], h["Sales"], color=BLUE, linewidth=1.6, label="Actual sales (last 8 weeks)")
    ax.plot(f["Date"], f["Forecast"], color=ORANGE, linewidth=1.6, linestyle="--", label="Forecast (next 6 weeks)")
    _style(ax, f"Store {store}: recent sales and six-week forecast", "", "Daily sales")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
