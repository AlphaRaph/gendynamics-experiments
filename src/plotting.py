import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

LABEL_FONTSIZE = 11
TITLE_FONTSIZE = 12
SUPTITLE_FONTSIZE = 13
GRID_STYLE = dict(linestyle="--", alpha=0.6)
DPI = 300


def plot_learning_curve(input_file, output_file, cfg=None):
    """Reads results from input_file CSV and creates a PDF plot."""
    # Load CSV with pandas, ignoring malformed lines if the script crashed mid-write
    try:
        df = pd.read_csv(input_file, on_bad_lines="skip")
    except pd.errors.EmptyDataError:
        print(f"[WARN] No valid data to plot in {input_file}.")
        return

    required_cols = ["n_samples", "wasserstein_dist", "kl_div", "tce"]
    if not all(col in df.columns for col in required_cols):
        print(f"[WARN] Missing expected columns in {input_file}.")
        return

    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=required_cols)

    if df.empty:
        print(f"[WARN] No valid data to plot in {input_file}.")
        return

    df = df.sort_values("n_samples")
    n_samples_list = df["n_samples"]
    dists = df["wasserstein_dist"]
    kls = df["kl_div"]
    tces = df["tce"]

    # --- Plot and save figure ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # 1st plot: Wasserstein distance
    ax1.plot(n_samples_list, dists, marker="o", linestyle="-", color="royalblue", linewidth=2, markersize=6)
    ax1.set_xlabel("$n_{samples}$", fontsize=LABEL_FONTSIZE)
    ax1.set_ylabel("Sliced Wasserstein distance", fontsize=LABEL_FONTSIZE)
    ax1.set_title("Sliced Wasserstein vs. $n_{samples}$", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax1.set_ylim(bottom=0)
    ax1.grid(True, **GRID_STYLE)

    # 2nd plot: KL divergence
    kl_label = f"KL divergence (bins={cfg['kl_bins']})" if cfg and "kl_bins" in cfg else "KL divergence"
    ax2.plot(n_samples_list, kls, marker="s", linestyle="-", color="crimson", linewidth=2, markersize=6)
    ax2.set_xlabel("$n_{samples}$", fontsize=LABEL_FONTSIZE)
    ax2.set_ylabel(kl_label, fontsize=LABEL_FONTSIZE)
    ax2.set_title("KL divergence vs. $n_{samples}$", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax2.set_ylim(bottom=0)
    ax2.grid(True, **GRID_STYLE)

    # 3rd plot: TCE
    ax3.plot(n_samples_list, tces, marker="^", linestyle="-", color="seagreen", linewidth=2, markersize=6)
    ax3.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax3.set_xlabel("$n_{samples}$", fontsize=LABEL_FONTSIZE)
    ax3.set_ylabel("TCE (upper tail, log)", fontsize=LABEL_FONTSIZE)
    ax3.set_title("TCE vs. $n_{samples}$", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax3.grid(True, **GRID_STYLE)

    if cfg:
        fig.suptitle(
            f"{cfg['model']} on {cfg['data']} (dim={cfg['dim']}, n_test={cfg['n_test_samples']}, "
            f"epochs={cfg['n_epochs']}, steps={cfg['n_steps']}, bs={cfg['batch_size']}, seed={cfg['seed']})",
            fontsize=SUPTITLE_FONTSIZE, fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_file, dpi=DPI)
    plt.close(fig)


def plot_kl(kl, kl_scipy, h_ref, h_gen, edges, output_file="kl_plot.pdf", n_samples=None, bins=None):

    dim = h_ref.ndim
    ctx = []
    if n_samples is not None:
        ctx.append(f"n_samples={n_samples}")
    if bins is not None:
        ctx.append(f"bins={bins}")
    ctx_str = f" | {', '.join(ctx)}" if ctx else ""
    title = f"KL divergence = {kl:.4f} (scipy: {kl_scipy:.4f}){ctx_str}"

    # 1D
    if dim == 1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

        ax1.stairs(h_ref, edges[0], fill=True)
        ax1.set_xlabel("$x_1$", fontsize=LABEL_FONTSIZE)
        ax1.set_ylabel("Count", fontsize=LABEL_FONTSIZE)
        ax1.set_title("$x_{ref}$", fontsize=TITLE_FONTSIZE, fontweight="bold")

        ax2.stairs(h_gen, edges[0], fill=True)
        ax2.set_xlabel("$x_1$", fontsize=LABEL_FONTSIZE)
        ax2.set_ylabel("Count", fontsize=LABEL_FONTSIZE)
        ax2.set_title("$x_{gen}$", fontsize=TITLE_FONTSIZE, fontweight="bold")

        fig.suptitle(title, fontsize=SUPTITLE_FONTSIZE, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_file, dpi=DPI)
        plt.close(fig)

        print(f"[INFO] KL plot saved to {output_file}")

    # 2D (colored 2D histogram on top, 3D histogram on bottom)
    if dim == 2:
        x_1, x_2 = edges[0], edges[1]
        X_1, X_2 = np.meshgrid(x_1, x_2)

        xpos, ypos = np.meshgrid(x_1[:-1], x_2[:-1], indexing="ij")
        xpos, ypos = xpos.ravel(), ypos.ravel()
        zpos = np.zeros_like(xpos)
        dx, dy = x_1[1] - x_1[0], x_2[1] - x_2[0]

        z_max = max(h_ref.max(), h_gen.max())
        fig = plt.figure(figsize=(12, 10))

        for idx, (h_data, label) in enumerate([(h_ref, "$x_{ref}$"), (h_gen, "$x_{gen}$")], start=1):
            ax_top = fig.add_subplot(2, 2, idx)
            mesh = ax_top.pcolormesh(X_1, X_2, h_data.T, vmin=0, vmax=z_max)
            fig.colorbar(mesh, ax=ax_top, label="Count")
            ax_top.set_aspect("equal")
            ax_top.set_xlabel("$x_1$", fontsize=LABEL_FONTSIZE)
            ax_top.set_ylabel("$x_2$", fontsize=LABEL_FONTSIZE)
            ax_top.set_title(label, fontsize=TITLE_FONTSIZE, fontweight="bold")

        cmap = plt.cm.viridis
        norm = plt.Normalize(vmin=0, vmax=z_max)

        for ax_bot, h_data, label in [
            (fig.add_subplot(2, 2, 3, projection="3d"), h_ref, "$x_{ref}$ (3D)"),
            (fig.add_subplot(2, 2, 4, projection="3d"), h_gen, "$x_{gen}$ (3D)"),
        ]:
            dz = h_data.ravel()
            mask = dz > 0
            if np.any(mask):
                colors = cmap(norm(dz[mask]))
                ax_bot.bar3d(xpos[mask], ypos[mask], zpos[mask], 0.85 * dx, 0.85 * dy, dz[mask],
                             color=colors, edgecolor="black", linewidth=0.2, shade=True)
            ax_bot.set_zlim(0, z_max)
            ax_bot.view_init(elev=60, azim=-45)
            ax_bot.set_xlabel("$x_1$", fontsize=LABEL_FONTSIZE)
            ax_bot.set_ylabel("$x_2$", fontsize=LABEL_FONTSIZE)
            ax_bot.set_zlabel("Count", fontsize=LABEL_FONTSIZE)
            ax_bot.set_title(label, fontsize=TITLE_FONTSIZE, fontweight="bold")

        fig.suptitle(title, fontsize=SUPTITLE_FONTSIZE, fontweight="bold")
        plt.tight_layout()
        plt.savefig(output_file, dpi=DPI)
        plt.close(fig)

        print(f"[INFO] KL plot saved to {output_file}")

    # 3D
    if dim >= 3:
        print("Plotting is not available for dimension >= 3.")


def plot_tce(tce, probs: np.array, curve: np.array, output_file, n_samples=None):

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(probs, curve, marker="o", linestyle="-", color="seagreen", linewidth=2, markersize=6)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel("Exceedance probability $p = 1 - q$ (log scale)", fontsize=LABEL_FONTSIZE)
    ax.set_ylabel("Coordinate TCE $C(q)$", fontsize=LABEL_FONTSIZE)
    ctx_str = f", n_samples={n_samples}" if n_samples is not None else ""
    ax.set_title(f"TCE curve (mean = {tce:.4f}{ctx_str})", fontsize=TITLE_FONTSIZE, fontweight="bold")
    ax.grid(True, which="both", **GRID_STYLE)
    plt.tight_layout()
    plt.savefig(output_file, dpi=DPI)
    plt.close(fig)

    print(f"[INFO] TCE plot saved to {output_file}")






