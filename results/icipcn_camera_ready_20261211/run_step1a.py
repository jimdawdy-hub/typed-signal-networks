import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

SEEDS = [123, 321, 777, 2024]
RESULTS = Path("results")

PAPER_TABLE_II = {
    "ResidualCNNBaseline": (98.905, 98.124, 78.358, 94.733, 97.459),
    "BaselineCNN": (97.883, 92.409, 50.518, 71.347, 74.695),
    "VisionTransformerBaseline": (94.133, 88.853, 46.411, 70.503, 74.409),
    "ComplexCapsuleB (phase=angle)": (97.157, 91.191, 46.277, 51.635, 37.309),
    "RealCapsuleControlV2": (96.668, 88.968, 43.715, 62.497, 54.370),
    "RealCapsuleControlV2Norm": (96.330, 88.498, 42.956, 61.359, 49.904),
    "RealCapsuleLargeL1": (96.370, 88.708, 42.566, 62.375, 50.364),
    "RealCapsuleLarge": (96.280, 88.488, 41.210, 62.323, 51.956),
}

def load_json(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def get_comparison_path(model: str, seed: int) -> Path:
    if model == "ResidualCNNBaseline":
        return RESULTS / f"complex_mnist_affine_aug_mild_resnet_20ep_seed{seed}/complex_capsules_comparison.json"
    if model == "VisionTransformerBaseline":
        return RESULTS / f"complex_mnist_affine_aug_mild_vit_20ep_seed{seed}/complex_capsules_comparison.json"
    if model in ("BaselineCNN", "ComplexCapsuleB (phase=angle)", "RealCapsuleLarge"):
        return RESULTS / f"complex_mnist_affine_aug_mild_cnn_20ep_seed{seed}/complex_capsules_comparison.json"
    return RESULTS / f"complex_mnist_affine_aug_mild_controls_20ep_seed{seed}/complex_capsules_comparison.json"

def get_random_affine_path(model: str, seed: int) -> Path:
    if model == "ResidualCNNBaseline":
        return RESULTS / f"complex_mnist_affine_aug_mild_resnet_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"
    if model == "VisionTransformerBaseline":
        return RESULTS / f"complex_mnist_affine_aug_mild_vit_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"
    if model in ("BaselineCNN", "ComplexCapsuleB (phase=angle)", "RealCapsuleLarge"):
        return RESULTS / f"complex_mnist_affine_aug_mild_cnn_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"
    return RESULTS / f"complex_mnist_affine_aug_mild_controls_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"

def get_heldout_affine_path(model: str, seed: int) -> Path:
    if model == "ResidualCNNBaseline":
        return RESULTS / f"complex_mnist_affine_aug_mild_resnet_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"
    if model == "VisionTransformerBaseline":
        return RESULTS / f"complex_mnist_affine_aug_mild_vit_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"
    if model in ("BaselineCNN", "ComplexCapsuleB (phase=angle)", "RealCapsuleLarge"):
        return RESULTS / f"complex_mnist_affine_aug_mild_cnn_20ep_seed{seed}_heldout_affine_phase_eval_5samples/complex_affine_eval.json"
    return RESULTS / f"complex_mnist_affine_aug_mild_controls_20ep_seed{seed}_best_affine_eval_5samples/complex_affine_eval.json"

def get_affnist_acc(model: str, seed: int, regime: str) -> float:
    if model == "ResidualCNNBaseline":
        p = RESULTS / f"affnist_{regime}_resnet_seed{seed}_full_eval/affnist_eval.json"
        return load_json(p)["affnist"][model]["accuracy"] * 100.0
    if model in ("RealCapsuleControlV2", "RealCapsuleControlV2Norm", "RealCapsuleLargeL1"):
        p = RESULTS / f"affnist_{regime}_controls_seed{seed}_full_eval/affnist_eval.json"
        return load_json(p)["affnist"][model]["accuracy"] * 100.0
    p1 = RESULTS / f"affnist_{regime}_seed{seed}_full_eval/affnist_eval.json"
    d1 = load_json(p1)["affnist"]
    if model in d1:
        return d1[model]["accuracy"] * 100.0
    p2 = RESULTS / f"affnist_{regime}_vit_seed{seed}_full_eval/affnist_eval.json"
    if p2.exists():
        d2 = load_json(p2)["affnist"]
        if model in d2:
            return d2[model]["accuracy"] * 100.0
    raise KeyError(f"Missing {model} in {regime} seed {seed}")

def summarize_4seeds(vals):
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    pop_sd = float(np.std(arr, ddof=0))
    samp_sd = float(np.std(arr, ddof=1))
    se = samp_sd / math.sqrt(n)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    ci_half = tcrit * se
    return {
        "values": [float(v) for v in arr],
        "mean": mean,
        "pop_sd": pop_sd,
        "sample_sd": samp_sd,
        "se": se,
        "ci95_low": mean - ci_half,
        "ci95_high": mean + ci_half,
        "ci95_half": ci_half,
    }

def welch_test(a_vals, b_vals):
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    diff = float(np.mean(a) - np.mean(b))
    res = stats.ttest_ind(a, b, equal_var=False)
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    na, nb = len(a), len(b)
    se = math.sqrt(va / na + vb / nb)
    df = ((va / na + vb / nb) ** 2) / (((va / na) ** 2) / (na - 1) + ((vb / nb) ** 2) / (nb - 1))
    tcrit = float(stats.t.ppf(0.975, df=df))
    ci_half = tcrit * se
    paired_diffs = a - b
    t_paired, p_paired = stats.ttest_rel(a, b)
    return {
        "diff_mean": diff,
        "welch_t": float(res.statistic),
        "welch_df": float(df),
        "welch_p": float(res.pvalue),
        "welch_se": float(se),
        "welch_ci95": [diff - ci_half, diff + ci_half],
        "seed_diffs": [float(x) for x in paired_diffs],
        "positive_seeds": int(np.sum(paired_diffs > 0)),
        "negative_seeds": int(np.sum(paired_diffs < 0)),
        "paired_t": float(t_paired),
        "paired_p": float(p_paired),
    }

RANDOM_BASES = ["random_translate", "random_translate_scale", "random_affine_mild", "random_affine_strong"]

def mean_scenario_samples(aff_json, base_key, model):
    accs = [aff_json[f"{base_key}_sample{i}"][model]["accuracy"] * 100.0 for i in range(1, 6)]
    return float(np.mean(accs))

all_stats = {}
max_diff_vs_paper = 0.0

for model, paper_vals in PAPER_TABLE_II.items():
    aug_vals, rand_vals, held_vals, aff28_vals, aff40_vals = [], [], [], [], []
    left_vals, right_vals = [], []
    for seed in SEEDS:
        comp = load_json(get_comparison_path(model, seed))
        aug_vals.append(comp[model]["best_test_acc"] * 100.0)

        aff_r = load_json(get_random_affine_path(model, seed))
        rand_vals.append(float(np.mean([mean_scenario_samples(aff_r, b, model) for b in RANDOM_BASES])))

        aff_h = load_json(get_heldout_affine_path(model, seed))
        l_acc = mean_scenario_samples(aff_h, "heldout_affine_left_zoom", model)
        r_acc = mean_scenario_samples(aff_h, "heldout_affine_right_zoom", model)
        left_vals.append(l_acc)
        right_vals.append(r_acc)
        held_vals.append(float(np.mean([l_acc, r_acc])))

        aff28_vals.append(get_affnist_acc(model, seed, "resized28"))
        aff40_vals.append(get_affnist_acc(model, seed, "native40"))

    all_stats[model] = {
        "aug_mnist": summarize_4seeds(aug_vals),
        "random_affine": summarize_4seeds(rand_vals),
        "heldout_affine": summarize_4seeds(held_vals),
        "heldout_left": summarize_4seeds(left_vals),
        "heldout_right": summarize_4seeds(right_vals),
        "affnist_28": summarize_4seeds(aff28_vals),
        "affnist_40": summarize_4seeds(aff40_vals),
    }

    computed = (
        all_stats[model]["aug_mnist"]["mean"],
        all_stats[model]["random_affine"]["mean"],
        all_stats[model]["heldout_affine"]["mean"],
        all_stats[model]["affnist_28"]["mean"],
        all_stats[model]["affnist_40"]["mean"],
    )
    diffs = [abs(c - p) for c, p in zip(computed, paper_vals)]
    max_diff_vs_paper = max(max_diff_vs_paper, max(diffs))
    print(f"{model:32s} | max diff vs Paper Table II = {max(diffs):.5f} pp")
    for reg, c, p in zip(["aug", "rand", "held", "aff28", "aff40"], computed, paper_vals):
        if abs(c - p) > 0.002:
            print(f"   DIFF {reg}: computed={c:.5f} paper={p:.3f}")

comparisons = {}
pairs = [
    ("ComplexB_vs_ControlV2", "ComplexCapsuleB (phase=angle)", "RealCapsuleControlV2"),
    ("ComplexB_vs_RealLarge", "ComplexCapsuleB (phase=angle)", "RealCapsuleLarge"),
    ("ComplexB_vs_BaselineCNN", "ComplexCapsuleB (phase=angle)", "BaselineCNN"),
    ("ComplexB_vs_ResNet", "ComplexCapsuleB (phase=angle)", "ResidualCNNBaseline"),
    ("ComplexB_vs_ViT", "ComplexCapsuleB (phase=angle)", "VisionTransformerBaseline"),
    ("ControlV2_vs_RealLarge", "RealCapsuleControlV2", "RealCapsuleLarge"),
]
for label, m1, m2 in pairs:
    comparisons[label] = {}
    for reg in ["aug_mnist", "random_affine", "heldout_affine", "affnist_28", "affnist_40"]:
        comparisons[label][reg] = welch_test(all_stats[m1][reg]["values"], all_stats[m2][reg]["values"])

out = {
    "max_diff_vs_paper_table_ii_pp": max_diff_vs_paper,
    "models": all_stats,
    "comparisons": comparisons,
}
with open(RESULTS / "icipcn_camera_ready_20261211/stats_summary.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print("\n=== ALL MODELS 4-SEED MEAN +- POP_SD (SAMPLE_SD) ===")
for m, regs in all_stats.items():
    print(f"\n{m}:")
    for r in ["aug_mnist", "random_affine", "heldout_affine", "affnist_28", "affnist_40"]:
        s = regs[r]
        print(f"  {r:15s}: {s["mean"]:6.3f} +- {s["pop_sd"]:.2f} (pop) | s={s["sample_sd"]:.2f} | 95% CI [{s["ci95_low"]:.2f}, {s["ci95_high"]:.2f}]")

print("\n=== KEY COMPARISONS (Welch t-test) ===")
for label, regs in comparisons.items():
    print(f"\n--- {label} ---")
    for reg, d in regs.items():
        print(f"  {reg:15s}: diff={d["diff_mean"]:+7.3f} pp | 95% CI [{d["welch_ci95"][0]:+7.3f}, {d["welch_ci95"][1]:+7.3f}] | t({d["welch_df"]:.2f})={d["welch_t"]:+6.2f}, p={d["welch_p"]:.5f} | +:{d["positive_seeds"]}/4")
