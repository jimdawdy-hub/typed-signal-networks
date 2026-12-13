import json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ai_unity.complex_capsules import (
    BaselineCNN,
    ComplexCapsuleNetB,
    RealCapsuleNetControlV2,
    RealCapsuleNetLarge,
    ResidualCNNBaseline,
    VisionTransformerBaseline,
)
from ai_unity.data import get_vision_loaders
from ai_unity.evaluate_affine_probes import feature_blocks as orig_feature_blocks
from ai_unity.evaluate_complex_affines import PHASE_FACTORS, RANDOM_AFFINES, _affine_params
from ai_unity.utils import seed_everything

SEEDS = [123, 321, 777, 2024]
SCENARIOS = ["heldout_affine_left_zoom", "heldout_affine_right_zoom"]
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
DATA_DIR = Path("complex-capsules/data")
RESULTS = Path("results")

def get_checkpoint_path(model_key: str, seed: int) -> Path:
    if model_key == "ResidualCNNBaseline":
        return Path(f"checkpoints/complex_mnist_affine_aug_mild_resnet_20ep_seed{seed}/complex_capsules_ResidualCNNBaseline_seed{seed}_best.pt")
    if model_key == "VisionTransformerBaseline":
        return Path(f"checkpoints/complex_mnist_affine_aug_mild_vit_20ep_seed{seed}/complex_capsules_VisionTransformerBaseline_seed{seed}_best.pt")
    if model_key == "BaselineCNN":
        return Path(f"checkpoints/complex_mnist_affine_aug_mild_cnn_20ep_seed{seed}/complex_capsules_BaselineCNN_seed{seed}_best.pt")
    if model_key == "ComplexCapsuleB":
        return Path(f"checkpoints/complex_mnist_affine_aug_mild_cnn_20ep_seed{seed}/complex_capsules_ComplexCapsuleB_phase-angle_seed{seed}_best.pt")
    if model_key == "RealCapsuleLarge":
        return Path(f"checkpoints/complex_mnist_affine_aug_mild_cnn_20ep_seed{seed}/complex_capsules_RealCapsuleLarge_seed{seed}_best.pt")
    if model_key == "RealCapsuleControlV2":
        return Path(f"checkpoints/complex_mnist_affine_aug_mild_controls_20ep_seed{seed}/complex_capsules_RealCapsuleControlV2_seed{seed}_best.pt")
    raise ValueError(model_key)

FACTORIES = {
    "ResidualCNNBaseline": ResidualCNNBaseline,
    "VisionTransformerBaseline": VisionTransformerBaseline,
    "BaselineCNN": BaselineCNN,
    "ComplexCapsuleB": ComplexCapsuleNetB,
    "RealCapsuleControlV2": RealCapsuleNetControlV2,
    "RealCapsuleLarge": RealCapsuleNetLarge,
}

@torch.no_grad()
def extract_all(model: torch.nn.Module, loader, device: torch.device, max_examples: int = 4000):
    model.eval()
    hook_buf = {}
    handle = None
    if isinstance(model, (RealCapsuleNetControlV2, RealCapsuleNetLarge)):
        def _hook(_mod, _inp, out):
            hook_buf["primary_raw"] = out.detach()
        handle = model.primary_conv.register_forward_hook(_hook)

    feature_rows = {}
    factor_rows = []
    offset = 0
    collected = 0
    try:
        for x, y in loader:
            if collected >= max_examples:
                break
            take = min(x.shape[0], max_examples - collected)
            x = x[:take].to(device)
            y = y[:take].to(device)
            blocks = orig_feature_blocks(model, x, y, device)
            if "primary_raw" in hook_buf:
                pr = hook_buf.pop("primary_raw")[:take]
                B = pr.shape[0]
                if isinstance(model, RealCapsuleNetControlV2):
                    pr = pr.view(B, 8, 16, 3, 3).permute(0, 1, 3, 4, 2).reshape(B, 72, 16)
                else:
                    pr = pr.view(B, 8, 8, 3, 3).permute(0, 1, 3, 4, 2).reshape(B, 72, 8)
                blocks["primary_caps_stats"] = torch.cat(
                    [pr.mean(dim=1), pr.std(dim=1, unbiased=False)], dim=1
                ).cpu()

            for bname, btensor in blocks.items():
                feature_rows.setdefault(bname, []).append(btensor.numpy())
            factor_rows.extend(_affine_params(loader.dataset, offset + row) for row in range(take))
            offset += take
            collected += take
    finally:
        if handle is not None:
            handle.remove()

    feats = {k: np.concatenate(v, axis=0) for k, v in feature_rows.items()}
    factors = {f: np.asarray([row[f] for row in factor_rows], dtype=np.float32) for f in PHASE_FACTORS}
    return feats, factors

def run_probes_for_block(x: np.ndarray, factors: dict, train_idx: np.ndarray, test_idx: np.ndarray):
    sweep = {str(a): {} for a in ALPHAS}
    ridgecv_res = {}
    for factor, y in factors.items():
        y_tr, y_te = y[train_idx], y[test_idx]
        x_tr, x_te = x[train_idx], x[test_idx]
        t_std = float(np.std(y_te))

        for a in ALPHAS:
            pipe = make_pipeline(StandardScaler(), Ridge(alpha=a))
            pipe.fit(x_tr, y_tr)
            pred = pipe.predict(x_te)
            sweep[str(a)][factor] = {
                "r2": float(r2_score(y_te, pred)),
                "mae": float(mean_absolute_error(y_te, pred)),
                "nmae": float(mean_absolute_error(y_te, pred) / t_std),
            }

        cv_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=5))
        cv_pipe.fit(x_tr, y_tr)
        pred_cv = cv_pipe.predict(x_te)
        chosen_alpha = float(cv_pipe.named_steps["ridgecv"].alpha_)
        ridgecv_res[factor] = {
            "r2": float(r2_score(y_te, pred_cv)),
            "mae": float(mean_absolute_error(y_te, pred_cv)),
            "nmae": float(mean_absolute_error(y_te, pred_cv) / t_std),
            "chosen_alpha": chosen_alpha,
        }
    return {"sweep": sweep, "ridgecv": ridgecv_res}

def main():
    device = torch.device("cpu")
    raw = {}
    for seed in SEEDS:
        seed_everything(123)
        rng = np.random.default_rng(123)
        raw[str(seed)] = {}
        for scen in SCENARIOS:
            loader = get_vision_loaders(
                "mnist",
                data_dir=DATA_DIR,
                batch_size=256,
                flatten=False,
                num_workers=0,
                seed=123,
                random_affine=RANDOM_AFFINES[scen],
                rotation_seed=123 + 7919,
            )[1]
            # Single train/test permutation shared across models for this scenario (matches evaluate_affine_probes)
            perm = rng.permutation(4000)
            train_idx, test_idx = perm[:2000], perm[2000:4000]
            raw[str(seed)][scen] = {}
            for mkey in FACTORIES:
                ckpt = get_checkpoint_path(mkey, seed)
                model = FACTORIES[mkey]().to(device)
                payload = torch.load(ckpt, map_location=device)
                model.load_state_dict(payload["model_state_dict"])
                feats, factors = extract_all(model, loader, device, max_examples=4000)
                mres = {}
                for bname, x in feats.items():
                    mres[bname] = {
                        "dims": int(x.shape[1]),
                        **run_probes_for_block(x, factors, train_idx, test_idx),
                    }
                raw[str(seed)][scen][mkey] = mres
                print(f"Done seed={seed} scen={scen} model={mkey}", flush=True)

    summary = {}
    target_blocks = [
        ("ResidualCNNBaseline", "resnet_features"),
        ("VisionTransformerBaseline", "vit_cls"),
        ("BaselineCNN", "cnn_penultimate"),
        ("ComplexCapsuleB", "primary_phase_stats"),
        ("ComplexCapsuleB", "digit_caps"),
        ("RealCapsuleControlV2", "primary_caps_stats"),
        ("RealCapsuleControlV2", "digit_caps"),
        ("RealCapsuleLarge", "primary_caps_stats"),
        ("RealCapsuleLarge", "digit_caps"),
    ]
    for mkey, blk in target_blocks:
        dims = raw[str(SEEDS[0])][SCENARIOS[0]][mkey][blk]["dims"]
        seed_means_a10_r2, seed_means_a10_nmae = [], []
        seed_means_cv_r2, seed_means_cv_nmae = [], []
        sweep_means = {}
        factor_cv_r2 = {f: [] for f in PHASE_FACTORS}
        factor_a10_r2 = {f: [] for f in PHASE_FACTORS}
        chosen_alphas = []
        for seed in SEEDS:
            s_a10_r2, s_a10_nm, s_cv_r2, s_cv_nm = [], [], [], []
            for scen in SCENARIOS:
                b = raw[str(seed)][scen][mkey][blk]
                a10 = b["sweep"]["10.0"]
                cv = b["ridgecv"]
                s_a10_r2.append(np.mean([a10[f]["r2"] for f in PHASE_FACTORS]))
                s_a10_nm.append(np.mean([a10[f]["nmae"] for f in PHASE_FACTORS]))
                s_cv_r2.append(np.mean([cv[f]["r2"] for f in PHASE_FACTORS]))
                s_cv_nm.append(np.mean([cv[f]["nmae"] for f in PHASE_FACTORS]))
                for f in PHASE_FACTORS:
                    factor_a10_r2[f].append(a10[f]["r2"])
                    factor_cv_r2[f].append(cv[f]["r2"])
                    chosen_alphas.append(cv[f]["chosen_alpha"])
            seed_means_a10_r2.append(float(np.mean(s_a10_r2)))
            seed_means_a10_nmae.append(float(np.mean(s_a10_nm)))
            seed_means_cv_r2.append(float(np.mean(s_cv_r2)))
            seed_means_cv_nmae.append(float(np.mean(s_cv_nm)))

        for a in ALPHAS:
            vals_r2, vals_nm = [], []
            for seed in SEEDS:
                for scen in SCENARIOS:
                    sw = raw[str(seed)][scen][mkey][blk]["sweep"][str(a)]
                    vals_r2.append(np.mean([sw[f]["r2"] for f in PHASE_FACTORS]))
                    vals_nm.append(np.mean([sw[f]["nmae"] for f in PHASE_FACTORS]))
            sweep_means[str(a)] = {"mean_r2": float(np.mean(vals_r2)), "mean_nmae": float(np.mean(vals_nm))}

        summary[f"{mkey}::{blk}"] = {
            "dims": dims,
            "alpha10": {
                "r2_mean": float(np.mean(seed_means_a10_r2)),
                "r2_pop_sd": float(np.std(seed_means_a10_r2, ddof=0)),
                "nmae_mean": float(np.mean(seed_means_a10_nmae)),
                "nmae_pop_sd": float(np.std(seed_means_a10_nmae, ddof=0)),
                "seed_r2": seed_means_a10_r2,
            },
            "ridgecv": {
                "r2_mean": float(np.mean(seed_means_cv_r2)),
                "r2_pop_sd": float(np.std(seed_means_cv_r2, ddof=0)),
                "nmae_mean": float(np.mean(seed_means_cv_nmae)),
                "nmae_pop_sd": float(np.std(seed_means_cv_nmae, ddof=0)),
                "seed_r2": seed_means_cv_r2,
                "chosen_alpha_median": float(np.median(chosen_alphas)),
                "chosen_alpha_min": float(np.min(chosen_alphas)),
                "chosen_alpha_max": float(np.max(chosen_alphas)),
            },
            "factors_alpha10_r2": {f: float(np.mean(v)) for f, v in factor_a10_r2.items()},
            "factors_ridgecv_r2": {f: float(np.mean(v)) for f, v in factor_cv_r2.items()},
            "sweep_means": sweep_means,
        }

    out = {"alphas": ALPHAS, "summary": summary, "raw": raw}
    with open(RESULTS / "icipcn_camera_ready_20261211/probe_rerun_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== PROBE SUMMARY (4-seed mean +- pop SD) ===")
    for k, v in summary.items():
        a10 = v["alpha10"]
        cv = v["ridgecv"]
        dims = v["dims"]
        print(f"{k:44s} ({dims:3d}d) | a=10: R2={a10['r2_mean']:.3f}+-{a10['r2_pop_sd']:.3f}, nMAE={a10['nmae_mean']:.3f} | CV: R2={cv['r2_mean']:.3f}+-{cv['r2_pop_sd']:.3f}, nMAE={cv['nmae_mean']:.3f} (med_a={cv['chosen_alpha_median']:.1f})")

if __name__ == "__main__":
    main()
