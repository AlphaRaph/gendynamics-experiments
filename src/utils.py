import numpy as np
import matplotlib.pyplot as plt
import scipy.stats
import torch
import gendynamics.metrics

def KL_divergence(x_ref : np.array, x_gen : np.array, bins : int, plot = False, 
                  output_file = "kl_plot.pdf") -> float:
    """Compute the Kullback Leibler divergence between reference and generated samples."""
    epsilon = 1e-12
    assert(x_ref.shape[1] == x_gen.shape[1])
    dim = x_ref.shape[1]

    # Compute the histograms
    mins = np.minimum(x_ref.min(axis=0), x_gen.min(axis=0)) - epsilon
    maxs = np.maximum(x_ref.max(axis=0), x_gen.max(axis=0)) + epsilon

    h_ref, _ = np.histogramdd(x_ref, bins=bins, range=list(zip(mins, maxs)))
    h_gen, _ = np.histogramdd(x_gen, bins=bins, range=list(zip(mins, maxs)))


    # Compute the KL divergence
    ref_size = np.size(x_ref, 0)
    gen_size = np.size(x_gen, 0)

    if np.any(h_ref == 0):
        print("[WARNING] ref_cnt = 0 in one cell of the histogram.")
    if np.any(h_gen == 0):
        print("[WARNING] gen_cnt = 0 in one cell of the histogram.")

    P_dist = (h_ref.ravel() / ref_size) + epsilon   # P distribution
    Q_dist = (h_gen.ravel() / gen_size) + epsilon   # Q distribution
    KL = float(np.sum(P_dist * np.log(P_dist / Q_dist)))


    # Plotting 
    if (plot == True):
        KL_scipy = scipy.stats.entropy(P_dist, Q_dist)
        title = f"KL divergence = {KL:.4f} (scipy: {KL_scipy:.4f})"

        # 1D
        if (dim == 1):
            edges = np.linspace(mins[0], maxs[0], bins + 1)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

            ax1.stairs(h_ref, edges, fill=True)
            ax1.set_title("x_ref")

            ax2.stairs(h_gen, edges, fill=True)
            ax2.set_title("x_gen")

            fig.suptitle(title)
            plt.tight_layout()
            plt.savefig(output_file, dpi=300)
            plt.close(fig)

            print(f"[INFO] KL plot saved to {output_file}")

        # 2D (colored 2D histogram on top, 3D histogram on bottom)
        if (dim == 2):
            x_1 = np.linspace(mins[0], maxs[0], bins + 1)
            x_2 = np.linspace(mins[1], maxs[1], bins + 1)
            X_1, X_2 = np.meshgrid(x_1, x_2)

            xpos, ypos = np.meshgrid(x_1[:-1], x_2[:-1], indexing="ij")
            xpos = xpos.ravel()
            ypos = ypos.ravel()
            zpos = np.zeros_like(xpos)
            dx = (maxs[0] - mins[0]) / bins
            dy = (maxs[1] - mins[1]) / bins

            z_max = max(h_ref.max(), h_gen.max())
            fig = plt.figure(figsize=(12, 10))

            ax_top_ref = fig.add_subplot(2, 2, 1)
            mesh_ref = ax_top_ref.pcolormesh(X_1, X_2, h_ref.T, vmin=0, vmax=z_max)
            fig.colorbar(mesh_ref, ax=ax_top_ref)
            ax_top_ref.set_title("x_ref")

            ax_top_gen = fig.add_subplot(2, 2, 2)
            mesh_gen = ax_top_gen.pcolormesh(X_1, X_2, h_gen.T, vmin=0, vmax=z_max)
            fig.colorbar(mesh_gen, ax=ax_top_gen)
            ax_top_gen.set_title("x_gen")

            z_max = max(h_ref.max(), h_gen.max())
            cmap = plt.cm.viridis
            norm = plt.Normalize(vmin=0, vmax=z_max)

            for ax_bot, h_data, label in [
                (fig.add_subplot(2, 2, 3, projection="3d"), h_ref, "x_ref (3D)"),
                (fig.add_subplot(2, 2, 4, projection="3d"), h_gen, "x_gen (3D)"),
            ]:
                dz = h_data.ravel()
                mask = dz > 0
                if np.any(mask):
                    colors = cmap(norm(dz[mask]))
                    ax_bot.bar3d(
                        xpos[mask], ypos[mask], zpos[mask],
                        0.85 * dx, 0.85 * dy, dz[mask],
                        color=colors, edgecolor="black", linewidth=0.2, shade=True,
                    )
                ax_bot.set_zlim(0, z_max)
                ax_bot.view_init(elev=60, azim=-45)
                ax_bot.set_xlabel("$x_1$")
                ax_bot.set_ylabel("$x_2$")
                ax_bot.set_zlabel("Count")
                ax_bot.set_title(label)

            fig.suptitle(title)
            plt.tight_layout()
            plt.savefig(output_file, dpi=300)
            plt.close(fig)

            print(f"[INFO] KL plot saved to {output_file}")

        # 3D
        if (dim >= 3):
            print("Plotting is not available for dimension >= 3.")


    return KL


def TCE(x_ref: np.array, x_gen: np.array, plot: bool = False, output_file: str = "tce_plot.pdf") -> float:
    """Compute the Tail Coverage Error (TCE) between reference and generated samples."""
    assert x_ref.shape[1] == x_gen.shape[1]
    tce = float(gendynamics.metrics.tail_coverage_error(x_ref, x_gen))

    n = min(len(x_ref), len(x_gen))
    probs = gendynamics.metrics._default_tail_probs(n, device="cpu", dtype=torch.float64)
    cache = gendynamics.metrics.tail_coverage_reference(x_ref, probs, tail="upper")

    if any(torch.any(ref_mass == 0) for _, ref_mass in cache):
        print("[WARNING] ref_mass = 0 in tail for some quantile/feature.")

    if plot:
        curve = gendynamics.metrics.tail_coverage_curve(
            x_gen, cache, mode="log", reduction="features", tail="upper"
        )
        probs_np = probs.cpu().numpy()
        curve_np = curve.cpu().numpy()

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(probs_np, curve_np, marker="o", linestyle="-", color="seagreen", linewidth=2, markersize=6)
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel("Exceedance probability $p = 1 - q$ (log scale)")
        ax.set_ylabel("Coordinate TCE $C(q)$")
        ax.set_title(f"TCE curve (mean = {tce:.4f})")
        ax.grid(True, which="both", linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(output_file, dpi=300)
        plt.close(fig)

        print(f"[INFO] TCE plot saved to {output_file}")

    return tce





