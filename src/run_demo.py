"""Entry point: lookahead window sweep for a toy online batching model.

Toy illustration on synthetic data only. Inspired by Christou et al.,
Online Batching with Lookahead: Adversarial Limits and Stochastic Gains
(arXiv:2610.16013). It does not reproduce or test anything in that paper.

Run from the repo root:  python3 src/run_demo.py
Writes results/results.json and results/figure.png.

All computation uses the Python standard library. matplotlib is used for the
figure when it is installed; otherwise a pure standard-library PNG writer
(src/plot_fallback.py) draws the same two panels.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from batching import (gaussian_noise, offline_plan, poisson_arrivals,  # noqa: E402
                      simulate_lookahead)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

# All of these values are this toy's own choices.
CAP = 4                       # batch capacity
N_JOBS = 2000                 # jobs per run
LOADS = {"rho50": 0.5, "rho80": 0.8}   # arrival rate = load * CAP per batch time
WINDOWS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]   # in batch times
NOISE_WINDOW = 1.5
NOISE_SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0]        # std of timing error
FLOOR = 1e-4                  # plotting floor for gaps on a log axis

TITLE1 = "Gap vs window, exact arrival times"
TITLE2 = "Gap vs prediction noise, load 0.8"
XLABEL1 = "lookahead window (batch times)"
XLABEL2 = "std of predicted arrival time error"
YLABEL = "relative gap to offline optimum"


def plot_matplotlib(path, gaps, noise_gaps, suptitle):
    """Figure with matplotlib: black and white friendly, 900 x 480 px."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 4.0), dpi=120)
    styles = {"rho50": ("o-", "black", "load 0.5"),
              "rho80": ("s--", "0.45", "load 0.8")}
    for name in LOADS:
        fmt, col, lab = styles[name]
        ax1.semilogy(WINDOWS, [max(g, FLOOR) for g in gaps[name]], fmt,
                     color=col, label=lab)
    ax1.set_xlabel(XLABEL1)
    ax1.set_ylabel(YLABEL)
    ax1.set_title(TITLE1, fontsize=9)
    ax1.legend(fontsize=8)

    ax2.semilogy(NOISE_SIGMAS, [max(g, FLOOR) for g in noise_gaps], "o-",
                 color="black", label="window %.1f" % NOISE_WINDOW)
    ax2.axhline(max(gaps["rho80"][0], FLOOR), color="0.45", linestyle=":",
                label="window 0 (greedy)")
    ax2.set_xlabel(XLABEL2)
    ax2.set_ylabel(YLABEL)
    ax2.set_title(TITLE2, fontsize=9)
    ax2.legend(fontsize=8)

    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_stdlib(path, gaps, noise_gaps, suptitle):
    """Same two panels drawn with the standard-library PNG writer."""
    from plot_fallback import save_figure

    black, grey = (0, 0, 0), (115, 115, 115)
    greedy = max(gaps["rho80"][0], FLOOR)
    panels = [
        dict(title=TITLE1, xlabel=XLABEL1, ylabel=YLABEL, series=[
            dict(x=WINDOWS, y=[max(g, FLOOR) for g in gaps["rho50"]],
                 color=black, marker="o", label="load 0.5"),
            dict(x=WINDOWS, y=[max(g, FLOOR) for g in gaps["rho80"]],
                 color=grey, dash=(8, 5), marker="s", label="load 0.8"),
        ]),
        dict(title=TITLE2, xlabel=XLABEL2, ylabel=YLABEL, series=[
            dict(x=NOISE_SIGMAS, y=[max(g, FLOOR) for g in noise_gaps],
                 color=black, marker="o", label="window %.1f" % NOISE_WINDOW),
            dict(x=[NOISE_SIGMAS[0], NOISE_SIGMAS[-1]], y=[greedy, greedy],
                 color=grey, dash=(2, 4), label="window 0 (greedy)"),
        ]),
    ]
    save_figure(path, panels, suptitle)


def main():
    """Run both sweeps, print a summary, save JSON and the figure."""
    t_start = time.time()
    root = Path(__file__).resolve().parent.parent
    out = root / "results"
    out.mkdir(parents=True, exist_ok=True)

    arrivals, opt, gaps, sizes = {}, {}, {}, {}
    for i, (name, rho) in enumerate(LOADS.items()):
        arr = poisson_arrivals(rho * CAP, N_JOBS, seed=100 + i)
        arrivals[name] = arr
        opt_total, _ = offline_plan(arr, arr[0], CAP)
        opt[name] = opt_total / N_JOBS
        gaps[name], sizes[name] = [], []
        for w in WINDOWS:
            mean_flow, mean_size = simulate_lookahead(arr, arr, w, CAP)
            gaps[name].append(mean_flow / opt[name] - 1.0)
            sizes[name].append(mean_size)

    # Noisy predictions at a fixed window, load 0.8. The same noise draw is
    # scaled by each sigma so the runs are paired.
    arr = arrivals["rho80"]
    base_noise = gaussian_noise(N_JOBS, seed=7)
    noise_gaps = []
    for s in NOISE_SIGMAS:
        pred = [a + s * z for a, z in zip(arr, base_noise)]
        mean_flow, _ = simulate_lookahead(arr, pred, NOISE_WINDOW, CAP)
        noise_gaps.append(mean_flow / opt["rho80"] - 1.0)

    # Plain-text summary.
    print("Toy online batching on synthetic Poisson arrivals")
    print("capacity %d, batch time 1, %d jobs per run" % (CAP, N_JOBS))
    print("Offline optimum mean flow time: load 0.5 = %.4f, load 0.8 = %.4f"
          % (opt["rho50"], opt["rho80"]))
    print("Relative gap of the windowed planner to the offline optimum")
    print("  window   load 0.5   load 0.8   mean batch size (0.8)")
    for k, w in enumerate(WINDOWS):
        print("  %5.2f   %8.4f   %8.4f   %6.2f"
              % (w, gaps["rho50"][k], gaps["rho80"][k], sizes["rho80"][k]))
    print("Prediction noise at window %.1f, load 0.8" % NOISE_WINDOW)
    for s, g in zip(NOISE_SIGMAS, noise_gaps):
        print("  sigma %4.2f   gap %8.4f" % (s, g))

    i1, i3 = WINDOWS.index(1.0), WINDOWS.index(3.0)
    results = {
        "batch_capacity": CAP,
        "jobs_per_run": N_JOBS,
        "opt_flow_rho80": round(float(opt["rho80"]), 5),
        "gap_rho50_w0": round(float(gaps["rho50"][0]), 5),
        "gap_rho50_w1": round(float(gaps["rho50"][i1]), 5),
        "gap_rho50_w3": round(float(gaps["rho50"][i3]), 5),
        "gap_rho80_w0": round(float(gaps["rho80"][0]), 5),
        "gap_rho80_w1": round(float(gaps["rho80"][i1]), 5),
        "gap_rho80_w3": round(float(gaps["rho80"][i3]), 5),
        "gap_noise_s0": round(float(noise_gaps[0]), 5),
        "gap_noise_s1": round(float(noise_gaps[-1]), 5),
    }
    with open(out / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    suptitle = ("Synthetic Poisson arrivals, toy batching model (capacity %d, %d jobs)"
                % (CAP, N_JOBS))
    if HAVE_MPL:
        plot_matplotlib(out / "figure.png", gaps, noise_gaps, suptitle)
        backend = "matplotlib"
    else:
        plot_stdlib(out / "figure.png", gaps, noise_gaps, suptitle)
        backend = "standard-library PNG writer (matplotlib not installed)"

    print("Gaps below %.0e are drawn at %.0e on the log axes." % (FLOOR, FLOOR))
    print("Figure drawn with %s." % backend)
    print("Wrote results/results.json and results/figure.png in %.1f s"
          % (time.time() - t_start))


if __name__ == "__main__":
    main()
