# Lookahead Window Sweep for Toy Online Batching

On synthetic Poisson arrivals, the demo measures how far a simple windowed planner stays from the exact offline optimum for flow time as the lookahead window grows and as predicted arrival times get noisy.

Inspired by Christou et al., Online Batching with Lookahead: Adversarial Limits and Stochastic Gains (arXiv:2610.16013). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/lookahead-batching-window-sweep-6013/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Batch capacity (jobs per batch) | 4 |
| Jobs per simulation run | 2000 |
| Offline optimum mean flow time, load 0.8 (time units) | 1.57674 |
| Relative gap to optimum, load 0.5, window 0 | 0.16942 |
| Relative gap to optimum, load 0.5, window 1 | 0.01346 |
| Relative gap to optimum, load 0.5, window 3 | 0.00182 |
| Relative gap to optimum, load 0.8, window 0 | 0.14739 |
| Relative gap to optimum, load 0.8, window 1 | 0.0236 |
| Relative gap to optimum, load 0.8, window 3 | 0.00606 |
| Relative gap, load 0.8, window 1.5, no noise | 0.0168 |
| Relative gap, load 0.8, window 1.5, noise sigma 1 | 0.11067 |

- In this toy run, with window 0 (serve whenever the server is free), the planner's relative gap to the offline optimum was 0.1694 at load 0.5 and 0.1474 at load 0.8.
- The gap shrank at every step as the lookahead window grew. At window 3 it was 0.0018 at load 0.5 and 0.0061 at load 0.8.
- For every window above 0, the gap was larger at load 0.8 than at load 0.5 (for example 0.0236 versus 0.0135 at window 1).
- At a fixed window of 1.5 and load 0.8, adding noise to predicted arrival times raised the gap step by step: 0.0168 with no noise, then 0.0243, 0.0547, 0.0741, and 0.1107 at sigma 1.00.
- Even at the largest noise level tried, the gap (0.1107) stayed below the window 0 gap at the same load (0.1474).

## Limits

- This is a toy model (capacity 4, every batch takes 1 time unit) on synthetic Poisson arrivals the code generates. It uses 2000 jobs per run with fixed seeds, reports one value per setting and has no error bars.
- It uses none of the paper's data or experiments and does not implement or test the paper's method. The windowed planner is a generic re-planning rule.
- Only two loads, a handful of windows and five noise levels were tried, so the trends shown hold only for this setup.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
