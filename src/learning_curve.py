"""Trains GaussianFlowDDPM on various training set sizes, saves results to CSV, and plots a PDF learning curve."""

import time
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml

from gendynamics import GaussianFlowDDPM
from gendynamics.datasets import fetch_synthetic_data
from gendynamics.metrics import sliced_wasserstein
from gendynamics.nn import MLPModel
from gendynamics.training import train
from utils import kl_divergence, tce
from plotting import plot_learning_curve, plot_kl, plot_tce
import gc  # Garbage collector to avoid saturating memory

torch.set_num_threads(2)  # Limit threads to prevent the computer from freezing



####################################################################################################
# Main
if __name__ == "__main__":

    t0 = time.time()

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/learning_curve.yaml", help="Path to YAML config file")
    parser.add_argument("--seed", type=int, default=None, help="Random seed (overrides config)")
    parser.add_argument("--file", type=str, default="learning_curve.csv", help="CSV file name in results to save the results")
    parser.add_argument("--plot", type=str, default="learning_curve.pdf", help="PDF file name in results to plot the results")
    parser.add_argument("--start", type=int, default=None, help="First n_samples (overrides config)")
    parser.add_argument("--stop", type=int, default=None, help="Last n_samples (overrides config)")
    parser.add_argument("--step", type=int, default=None, help="Step between two n_samples (overrides config)")
    parser.add_argument("--plot-kl", action="store_true", help="Save KL divergence histogram plots in results/KL_plots")
    parser.add_argument("--plot-tce", action="store_true", help="Save TCE curve plots in results/TCE_plots")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.start is not None:
        cfg["start"] = args.start
    if args.stop is not None:
        cfg["stop"] = args.stop
    if args.step is not None:
        cfg["step"] = args.step

    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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
        try:
            df = pd.read_csv(results_file, usecols=["n_samples"], on_bad_lines="skip")
            n_vals = pd.to_numeric(df["n_samples"], errors="coerce").dropna().astype(int)
            completed_samples.update(n_vals)
        except (pd.errors.EmptyDataError, ValueError):
            pass
        print(f"[INFO] Found {len(completed_samples)} already computed samples. They will be skipped.")
    else:
        # Create file and write header if it does not exist
        with open(results_file, "w") as f:
            f.write("n_samples,wasserstein_dist,kl_div,tce\n")
        print(f"[INFO] Creating new save file: {results_file}")


    dim = int(cfg["dim"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_samples_list = np.arange(cfg["start"], cfg["stop"] + 1, cfg["step"])
    n_test_samples = int(cfg["n_test_samples"])
    n_steps = int(cfg["n_steps"])
    batch_size = int(cfg["batch_size"])
    n_epochs = int(cfg["n_epochs"])
    lr = float(cfg["lr"])
    width = int(cfg["width"])
    depth = int(cfg["depth"])
    kl_bins = int(cfg["kl_bins"])
    fdtype = torch.float32
    idtype = torch.int32
    num_workers = int(cfg["num_workers"])

    cfg["device"] = device
    with open(results_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    model = GaussianFlowDDPM
    data = cfg["data"]

    # Fixed training pool (growing prefix) and fixed test set
    max_n_samples = int(n_samples_list.max())
    total_pool = max(math.ceil(max_n_samples / 0.7), math.ceil(n_test_samples / 0.15)) + 100
    x_train_pool, _, x_test_pool = fetch_synthetic_data(data, n_samples=total_pool, dim=dim, device=device, dtype=fdtype, random_state=seed)
    x_train_full = x_train_pool[:max_n_samples]
    x_ref = x_test_pool[:n_test_samples]
    assert(x_ref.size(0) == n_test_samples)

    for n_samples in n_samples_list:
        # --- RESUME CHECK ---
        if n_samples in completed_samples:
            print(f"[INFO] n_samples={n_samples} already processed. Skipping.")
            continue

        print(f"[INFO] 2D sample test | dataset={data} | device={device} | n_samples={n_samples}"
              f" | n_steps={n_steps} | batch_size={batch_size} | n_epochs={n_epochs} | seed={seed}")

        x_train = x_train_full[:n_samples]
        train_kwargs = dict(target_data=x_train, batch_size=batch_size, n_epochs=n_epochs, lr=lr, device=device, num_workers=num_workers)

        print(f"[INFO] Train {model.__name__} | dataset={data} | epochs={n_epochs} | batch_size={batch_size} | lr={lr:.1e}")

        net = MLPModel(input_dim=dim, width=width, depth=depth).to(device=device, dtype=fdtype)  # MLP neural network
        generator = model(net=net, dim=dim, fdtype=fdtype, idtype=idtype, device=device, n_steps=n_steps)  # Diffusion model
        train(generative_model=generator, **train_kwargs)
        x_gen = generator.sample(n_samples=n_test_samples)

        # Evaluate the model
        w_dist = sliced_wasserstein(x_ref, x_gen)
        kl_plot_file = kl_plots_dir / f"kl_n_samples_{n_samples}.pdf"
        kl_div, kl_scipy, h_ref, h_gen, edges = kl_divergence(
            x_ref.detach().cpu().numpy(), x_gen.detach().cpu().numpy(), 
            bins=kl_bins)
        if args.plot_kl:
            plot_kl(kl_div, kl_scipy, h_ref, h_gen, edges, kl_plot_file, n_samples=n_samples, bins=kl_bins)
        tce_plot_file = tce_plots_dir / f"tce_n_samples_{n_samples}.pdf"
        tce_val, probs, curve = tce(x_ref.detach().cpu().numpy(), x_gen.detach().cpu().numpy())
        if args.plot_tce:
            plot_tce(tce_val, probs, curve, tce_plot_file, n_samples=n_samples)
        print(f"[INFO] Eval {model.__name__} | Wasserstein-dist={w_dist:.2e} | KL-div={kl_div:.4f} | TCE={tce_val:.4f}")

        # --- IMMEDIATE APPEND SAVE ---
        with open(results_file, "a") as f:
            f.write(f"{n_samples},{w_dist},{kl_div},{tce_val}\n")
        print(f"[INFO] Data saved to {results_file}")

        del net, generator, x_train, x_gen
        gc.collect()

    print(f"[INFO] total={time.time() - t0:.1f}s")
    print(f"[INFO] saved={results_file}")


    plot_file = results_dir / args.plot
    plot_learning_curve(results_file, plot_file, cfg=cfg)
    print(f"[INFO] saved={plot_file}")





