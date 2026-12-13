"""Regenerate camera-ready figures directly from verified tables and 4-seed JSON summaries.

Run: uv run --with matplotlib==3.11.2 python plot_results.py
"""
from decimal import Decimal
from pathlib import Path
import csv
import json
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

source = (ROOT / "main_ieee_camera_ready.tex").read_text(encoding="utf-8")
RESULTS_DIR = ROOT.parent.parent / "results" / "icipcn_camera_ready_20261211"
stats_json = json.loads((RESULTS_DIR / "stats_summary.json").read_text(encoding="utf-8"))
probe_json = json.loads((RESULTS_DIR / "probe_rerun_summary.json").read_text(encoding="utf-8"))

MODELS = [
    "ResidualCNNBaseline", "BaselineCNN", "VisionTransformerBaseline",
    "ComplexCapsuleB", "RealCapsuleControlV2", "RealCapsuleControlV2Norm",
    "RealCapsuleLargeL1", "RealCapsuleLarge",
]
JSON_KEY = {
    "ResidualCNNBaseline": "ResidualCNNBaseline",
    "BaselineCNN": "BaselineCNN",
    "VisionTransformerBaseline": "VisionTransformerBaseline",
    "ComplexCapsuleB": "ComplexCapsuleB (phase=angle)",
    "RealCapsuleControlV2": "RealCapsuleControlV2",
    "RealCapsuleControlV2Norm": "RealCapsuleControlV2Norm",
    "RealCapsuleLargeL1": "RealCapsuleLargeL1",
    "RealCapsuleLarge": "RealCapsuleLarge",
}
METRICS = ["augmented_mnist", "random_affine", "heldout_affine", "affnist_28", "affnist_40"]
JSON_REGIME = {
    "augmented_mnist": "aug_mnist",
    "random_affine": "random_affine",
    "heldout_affine": "heldout_affine",
    "affnist_28": "affnist_28",
    "affnist_40": "affnist_40",
}

results = {}
for line in source.splitlines():
    match = re.match(r"\\texttt\{([^}]+)\}.*? & ", line)
    if not match or match[1] not in MODELS or len(line.split("&")) != 7 or "\\pm" not in line:
        continue
    assert match[1] not in results, f"Duplicate model row: {match[1]}"
    cells = line.split("&")[1:6]
    values = [re.findall(r"\d+\.\d+", cell) for cell in cells]
    assert all(len(cell) == 2 for cell in values), f"Expected mean and SD in all cells: {line}"
    results[match[1]] = {
        metric: (Decimal(cell[0]), Decimal(cell[1]))
        for metric, cell in zip(METRICS, values)
    }
assert set(results) == set(MODELS), f"Missing models: {set(MODELS) - set(results)}"

with (OUT / "accuracy_data.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["model", "evaluation", "mean_accuracy_percent", "population_sd_percent", "ci95_low", "ci95_high"])
    for model in MODELS:
        for metric in METRICS:
            st = stats_json["models"][JSON_KEY[model]][JSON_REGIME[metric]]
            writer.writerow([model, metric, *results[model][metric], round(st["ci95_low"], 4), round(st["ci95_high"], 4)])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#69717b", "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white",
})
COLORS = ["#008267", "#667085", "#8460A8", "#0072B2", "#D55E00"]
HATCHES = ["", "//", "..", "", "\\\\"]


def finish(fig, name):
    fig.canvas.draw()
    bounds = fig.bbox
    for item in fig.findobj(matplotlib.text.Text):
        if item.get_visible() and item.get_text():
            box = item.get_window_extent(fig.canvas.get_renderer())
            assert box.x0 >= bounds.x0 - 1 and box.x1 <= bounds.x1 + 1 and box.y0 >= bounds.y0 - 1 and box.y1 <= bounds.y1 + 1, (name, item.get_text(), box, bounds)
    fig.savefig(OUT / f"{name}.pdf", metadata={"Title": name.replace("_", " "), "Creator": "Matplotlib; data extracted from manuscript tables"})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e5e9", linewidth=0.6)
    ax.tick_params(axis="y", length=0)


# Figure 1: identical accuracy scales across 4 benchmarks
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.25), sharey=True)
fig.subplots_adjust(left=0.20, right=0.975, bottom=0.21, top=0.79, wspace=0.19)
labels = ["Residual CNN (1.92M)", "Matched CNN (2.77M)", "Matched ViT (2.77M)", "Complex capsule", "Corrected real capsule"]
titles = ["(a) Random\naffine", "(b) Held-out\naffine", "(c) AffNIST\n28 × 28", "(d) AffNIST\n40 × 40"]
for ax, metric, title in zip(axes, METRICS[1:], titles):
    values = [float(results[model][metric][0]) for model in MODELS[:5]]
    for i, (value, color, hatch) in enumerate(zip(values, COLORS, HATCHES)):
        ax.barh(i, value, height=0.62, color=color, edgecolor="white", linewidth=0.4, hatch=hatch)
        ax.text(value + 2, i, f"{value:.1f}", ha="left", va="center", fontsize=7)
    ax.set(xlim=(0, 124), xticks=[0, 50, 100], xlabel="Accuracy (%)", title=title)
    grid(ax)
axes[0].set_yticks(range(5), labels)
axes[0].invert_yaxis()
finish(fig, "benchmark_accuracy")


# Figure 2: (a) 4-seed 95% t-CIs on held-out affine; (b) ComplexCapsuleB - ControlV2 with Welch 95% CIs
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.55))
fig.subplots_adjust(left=0.175, right=0.98, bottom=0.23, top=0.79, wspace=0.78)
ablation_models = ["RealCapsuleLarge", "RealCapsuleLargeL1", "RealCapsuleControlV2Norm", "RealCapsuleControlV2", "ComplexCapsuleB"]
ablation_labels = ["Original control", "Readout fix only", "Capacity fix only", "Primary control (V2)", "Complex capsule"]
ax = axes[0]
for i, model in enumerate(ablation_models):
    st = stats_json["models"][JSON_KEY[model]]["heldout_affine"]
    mean = st["mean"]
    ci_half = st["ci95_half"]
    color = COLORS[3] if model == "ComplexCapsuleB" else COLORS[4] if model == "RealCapsuleControlV2" else "#667085"
    ax.errorbar(mean, i, xerr=ci_half, fmt="s" if model == "ComplexCapsuleB" else "o",
                color=color, capsize=3, markersize=5, linewidth=1.2)
    ax.text(mean, i - 0.27, f"{mean:.2f}", ha="center", va="bottom", fontsize=7)
ax.set(yticks=range(5), yticklabels=ablation_labels, ylim=(4.7, -0.9),
       xlim=(38.5, 49.0), xticks=[40, 42, 44, 46, 48],
       xlabel="Held-out accuracy (%) [95% CI]", title="(a) Control-confound ablations")
grid(ax)

ax = axes[1]
reg_keys = ["random_affine", "heldout_affine", "affnist_28", "affnist_40"]
reg_labels = ["Random affine", "Held-out affine", "AffNIST 28 × 28", "AffNIST 40 × 40"]
diffs, err_lows, err_highs = [], [], []
for i, rk in enumerate(reg_keys):
    cmp_d = stats_json["comparisons"]["ComplexB_vs_ControlV2"][rk]
    val = cmp_d["diff_mean"]
    lo, hi = cmp_d["welch_ci95"]
    diffs.append(val)
    err_lows.append(val - lo)
    err_highs.append(hi - val)
    ax.barh(i, val, height=0.52, color=COLORS[3] if val > 0 else COLORS[4],
            edgecolor="white", hatch="" if val > 0 else "//", alpha=0.88)
    ax.errorbar(val, i, xerr=[[val - lo], [hi - val]], fmt="none", ecolor="#20252b", capsize=2.5, linewidth=1.0)
    txt_x = (hi + 0.6) if val > 0 else (lo - 0.6)
    ax.text(txt_x, i, f"{val:+.2f}".replace("-", "\N{MINUS SIGN}"),
            ha="left" if val > 0 else "right", va="center", fontsize=7.2)
ax.axvline(0, color="#20252b", linewidth=0.85)
ax.set(yticks=range(4), yticklabels=reg_labels,
       ylim=(3.6, -0.6), xlim=(-31, 12), xticks=[-30, -20, -10, 0, 10],
       xlabel="Complex minus V2 (pp, Welch 95% CI)", title="(b) Transfer reversal")
grid(ax)
with (OUT / "accuracy_differences.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["evaluation", "complex_minus_v2_pp", "welch_ci95_low", "welch_ci95_high", "welch_p"])
    for rk in reg_keys:
        c = stats_json["comparisons"]["ComplexB_vs_ControlV2"][rk]
        writer.writerow([rk, round(c["diff_mean"], 4), round(c["welch_ci95"][0], 4), round(c["welch_ci95"][1], 4), c["welch_p"]])
finish(fig, "control_and_transfer")


# Figure 3: Linear Probes (Fixed alpha=10 vs 5-Fold RidgeCV across all 8 representations)
probe_specs = [
    ("ResidualCNNBaseline::resnet_features", "ResNet pooled (192d)"),
    ("VisionTransformerBaseline::vit_cls", "ViT CLS (192d)"),
    ("RealCapsuleControlV2::primary_caps_stats", "ControlV2 primary (32d)"),
    ("BaselineCNN::cnn_penultimate", "BaselineCNN penult. (382d)"),
    ("ComplexCapsuleB::primary_phase_stats", "ComplexB phase (32d)"),
    ("ComplexCapsuleB::digit_caps", "ComplexB digit caps (240d)"),
    ("RealCapsuleLarge::digit_caps", "RealLarge digit caps (80d)"),
    ("RealCapsuleControlV2::digit_caps", "ControlV2 digit caps (80d)"),
]

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.75), sharey=True)
fig.subplots_adjust(left=0.275, right=0.97, bottom=0.18, top=0.80, wspace=0.22)
y = np.arange(len(probe_specs))
h = 0.36

a10_r2 = [probe_json["summary"][k]["alpha10"]["r2_mean"] for k, _ in probe_specs]
cv_r2 = [probe_json["summary"][k]["ridgecv"]["r2_mean"] for k, _ in probe_specs]
a10_nm = [probe_json["summary"][k]["alpha10"]["nmae_mean"] for k, _ in probe_specs]
cv_nm = [probe_json["summary"][k]["ridgecv"]["nmae_mean"] for k, _ in probe_specs]

ax = axes[0]
ax.barh(y - h / 2, a10_r2, height=h, color="#9aa4b2", label="Fixed $\\alpha=10$")
ax.barh(y + h / 2, cv_r2, height=h, color=COLORS[3], label="5-Fold RidgeCV")
for i, (v1, v2) in enumerate(zip(a10_r2, cv_r2)):
    ax.text(v1 + 0.008, i - h / 2, f"{v1:.3f}", va="center", ha="left", fontsize=6.5, color="#4b5563")
    ax.text(v2 + 0.008, i + h / 2, f"{v2:.3f}", va="center", ha="left", fontsize=6.5, color="#004d7a")
ax.set(xlim=(0, 0.50), xticks=[0, 0.1, 0.2, 0.3, 0.4], xlabel=r"Mean $R^2$", title=r"(a) Higher $R^2$ is better")
grid(ax)

ax = axes[1]
ax.barh(y - h / 2, a10_nm, height=h, color="#9aa4b2", label="Fixed $\\alpha=10$")
ax.barh(y + h / 2, cv_nm, height=h, color=COLORS[4], label="5-Fold RidgeCV")
for i, (v1, v2) in enumerate(zip(a10_nm, cv_nm)):
    ax.text(v1 + 0.015, i - h / 2, f"{v1:.3f}", va="center", ha="left", fontsize=6.5, color="#4b5563")
    ax.text(v2 + 0.015, i + h / 2, f"{v2:.3f}", va="center", ha="left", fontsize=6.5, color="#8a3c00")
ax.set(xlim=(0, 1.03), xticks=[0, 0.25, 0.5, 0.75, 1.0], xlabel="Normalized MAE", title="(b) Lower MAE is better")
grid(ax)

axes[0].set_yticks(y, [lbl for _, lbl in probe_specs])
axes[0].invert_yaxis()
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=False, fontsize=7.5)
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=2, frameon=False, fontsize=7.5)

with (OUT / "probe_data.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["representation", "dims", "alpha10_r2", "alpha10_nmae", "ridgecv_r2", "ridgecv_nmae", "median_alpha"])
    for k, lbl in probe_specs:
        s = probe_json["summary"][k]
        writer.writerow([lbl, s["dims"], round(s["alpha10"]["r2_mean"], 4), round(s["alpha10"]["nmae_mean"], 4),
                         round(s["ridgecv"]["r2_mean"], 4), round(s["ridgecv"]["nmae_mean"], 4), s["ridgecv"]["chosen_alpha_median"]])

finish(fig, "representation_probes")
print("Regenerated all 3 camera-ready vector PDFs and 300-DPI PNGs cleanly.")
