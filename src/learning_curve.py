"""Trains GaussianFlowDDPM on various training set sizes, saves results to CSV, and plots a PDF learning curve."""

import time
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

from gendynamics import GaussianFlowDDPM
from gendynamics.datasets import fetch_synthetic_data
from gendynamics.metrics import sliced_wasserstein
from gendynamics.nn import MLPModel
from gendynamics.training import train
import utils
import gc  # Garbage collector to avoid saturating memory

torch.set_num_threads(2)  # Limit threads to prevent the computer from freezing


def plot(input_file, output_file):
    """Reads results from input_file CSV and creates a PDF plot."""
    n_samples_list = []
    dists = []
    kls = []
    tces = []

    # Read CSV line by line
    with open(input_file, "r") as f:
        lines = f.readlines()

        # Skip header
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            try:
                parts = line.split(",")
                if len(parts) >= 4:
                    n_samples_list.append(float(parts[0]))
                    dists.append(float(parts[1]))
                    kls.append(float(parts[2]))
                    tces.append(float(parts[3]))
            except ValueError:
                # Ignore malformed lines if the script crashed mid-write
                continue

    if not n_samples_list:
        print(f"[WARN] No valid data to plot in {input_file}.")
        return

    # --- Plot and save figure ---
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))
    
    # 1st plot: Wasserstein distance
    ax1.plot(
        n_samples_list,
        dists,
        marker="o",
        linestyle="-",
        color="royalblue",
        linewidth=2,
        markersize=6,
    )
    ax1.set_xlabel("$n_{samples}$", fontsize=11)
    ax1.set_ylabel("Wasserstein distance", fontsize=11)
    ax1.set_title(
        "Wasserstein distance vs. $n_{samples}$",
        fontsize=12,
        fontweight="bold",
    )
    ax1.grid(True, linestyle="--", alpha=0.6)

    # 2nd plot: KL divergence
    ax2.plot(
        n_samples_list,
        kls,
        marker="s",
        linestyle="-",
        color="crimson",
        linewidth=2,
        markersize=6,
    )
    ax2.set_xlabel("$n_{samples}$", fontsize=11)
    ax2.set_ylabel("KL divergence", fontsize=11)
    ax2.set_title(
        "KL divergence vs. $n_{samples}$",
        fontsize=12,
        fontweight="bold",
    )
    ax2.grid(True, linestyle="--", alpha=0.6)

    # 3rd plot: TCE
    ax3.plot(
        n_samples_list,
        tces,
        marker="^",
        linestyle="-",
        color="seagreen",
        linewidth=2,
        markersize=6,
    )
    ax3.set_xlabel("$n_{samples}$", fontsize=11)
    ax3.set_ylabel("Tail Coverage Error (TCE)", fontsize=11)
    ax3.set_title(
        "TCE vs. $n_{samples}$",
        fontsize=12,
        fontweight="bold",
    )
    ax3.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close(fig)


####################################################################################################
# Main
if __name__ == "__main__":

    t0 = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, default="learning_curve.csv",
                        help="CSV file name in results to save the results")
    parser.add_argument("--plot", type=str, default="learning_curve.pdf",
                        help="PDF file name in results to plot the results")
    parser.add_argument("--start", type=int, default=5000, help="First n_samples")
    parser.add_argument("--stop", type=int, default=50000, help="Last n_samples")
    parser.add_argument("--step", type=int, default=5000, help="Step between two n_samples")
    parser.add_argument("--plot-kl", action="store_true",
                        help="Save KL divergence histogram plots for each n_samples in results/KL_plots")
    parser.add_argument("--plot-tce", action="store_true",
                        help="Save TCE curve plots for each n_samples in results/TCE_plots")
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    kl_plots_dir = results_dir / "KL_plots"
    if args.plot_kl:
        kl_plots_dir.mkdir(parents=True, exist_ok=True)
    tce_plots_dir = results_dir / "TCE_plots"
    if args.plot_tce:
        tce_plots_dir.mkdir(parents=True, exist_ok=True)

    # --- SAVE FILE AND RESUME HANDLING ---
    results_file = results_dir / args.file

    # Set of already processed n_samples
    completed_samples = set()

    if results_file.exists():
        print(f"[INFO] Existing file detected: {results_file}. Checking already processed data...")
        with open(results_file, "r") as f:
            lines = f.readlines()
            for line in lines[1:]:  # Skip header
                line = line.strip()
                if line:
                    try:
                        n_val = int(float(line.split(",")[0]))
                        completed_samples.add(n_val)
                    except ValueError:
                        continue
        print(f"[INFO] Found {len(completed_samples)} already computed samples. They will be skipped.")
    else:
        # Create file and write header if it does not exist
        with open(results_file, "w") as f:
            f.write("n_samples,wasserstein_dist,kl_div,tce\n")
        print(f"[INFO] Creating new save file: {results_file}")


    dim = 2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_samples_list = np.arange(args.start, args.stop + 1, args.step)  # Training set sizes
    n_test_samples = 5000  # Test set size
    n_steps = 512
    # Process training data in batches for faster gradient descent (default: 1024)
    batch_size = 512
    # Number of full passes over the training dataset
    n_epochs = 256
    lr = 5e-4  # Learning rate: step size for each update
    width = 128  # MLP hidden layer width (default: 256)
    depth = 4  # MLP depth / number of layers (default: 5)
    fdtype = torch.float32
    idtype = torch.int32
    num_workers = 0

    # Select GaussianFlowDDPM model
    model = GaussianFlowDDPM

    # Use default "checker" dataset
    data = "checker"

    for n_samples in n_samples_list:
        # --- RESUME CHECK ---
        if n_samples in completed_samples:
            print(f"[INFO] n_samples={n_samples} already processed. Skipping.")
            continue


        print(f"[INFO] 2D sample test | dataset={data} | device={device} | n_samples={n_samples}"
              f" | n_steps={n_steps} | batch_size={batch_size} | n_epochs={n_epochs}")

        # x_ref = target points from the original dataset kept for evaluation
        x_train, _, x_ref = fetch_synthetic_data(data, n_samples=n_samples, dim=dim, device=device, dtype=fdtype)
        x_ref = x_ref[:n_test_samples]
        train_kwargs = dict(target_data=x_train, batch_size=batch_size, n_epochs=n_epochs, lr=lr, device=device, num_workers=num_workers)

        print(f"[INFO] Train {model.__name__} | dataset={data}"
              f" | epochs={n_epochs} | batch_size={batch_size} | lr={lr:.1e}")

        net = MLPModel(input_dim=dim, width=width, depth=depth).to(device=device, dtype=fdtype)  # MLP neural network
        generator = model(net=net, dim=dim, fdtype=fdtype, idtype=idtype, device=device, n_steps=n_steps)  # Diffusion model
        train(generative_model=generator, **train_kwargs)
        x_gen = generator.sample(n_samples=n_test_samples)

        # Evaluate the model
        w_dist = sliced_wasserstein(x_ref, x_gen)
        kl_plot_file = kl_plots_dir / f"kl_n_samples_{n_samples}.pdf"
        kl_div = utils.KL_divergence(
            x_ref.detach().cpu().numpy(),
            x_gen.detach().cpu().numpy(),
            bins=8,
            plot=args.plot_kl,
            output_file=kl_plot_file,
        )
        tce_plot_file = tce_plots_dir / f"tce_n_samples_{n_samples}.pdf"
        tce = utils.TCE(
            x_ref.detach().cpu().numpy(),
            x_gen.detach().cpu().numpy(),
            plot=args.plot_tce,
            output_file=tce_plot_file,
        )
        print(f"[INFO] Eval {model.__name__} | Wasserstein-dist={w_dist:.2e} | KL-div={kl_div:.4f} | TCE={tce:.4f}")


        # --- IMMEDIATE APPEND SAVE ---
        with open(results_file, "a") as f:
            f.write(f"{n_samples},{w_dist},{kl_div},{tce}\n")
        print(f"[INFO] Data saved to {results_file}")

        del net, generator, x_train, x_ref, x_gen
        gc.collect()  # Free memory

    print(f"[INFO] total={time.time() - t0:.1f}s")
    print(f"[INFO] saved={results_file}")


    plot_file = results_dir / args.plot

    plot(results_file, plot_file)

    print(f"[INFO] saved={plot_file}")





