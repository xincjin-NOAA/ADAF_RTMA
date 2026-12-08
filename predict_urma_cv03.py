"""
adaf_vs1 C4: URMA 2.5 km test output in the ORCA / Aardvark format, so orca-common's evaluator
scores ADAF exactly like the vs8 runs (ORCA_EVAL_EXPS="adaf_urma@<run>:<tag>:0:0").

For every test bin (default: 2025, every 8th day from start_date, 00/06/12/18 UTC = 184 bins)
the model sees all station obs (no hold-out) and writes

  <out_root>/<run>/test_outputs/<tag>/bins/date=<bin>.pt
      lon_deg, lat_deg  (M,)   URMA grid points, row-major (1597 x 2345), lon in 0-360
      y_hat, y_target   (M,C)  predicted / URMA analysis increment (analysis - background) in
                               the normalized-field units of orca_common's ges feature_stats
                               (not scaled by increment_stats: score with inc_norm=0)
      ges               (M,C)  background, physical units
      valid_mask        (M,C)  bool, background and URMA analysis both valid
  <out_root>/<run>/test_outputs/<tag>/bins/date=<bin>_raw.pt
      urmacv_<inst>_*   URMA's held-out obs (floor(prep_use_flag) == 3) from the '_03' parquets,
                        as aardvark/predict_ocelot.py's urma_cv03_arrays (copied below)
  <out_root>/<run>/test_outputs/<tag>/metadata.json   feature_names (channel order), stats, args

Channels are ADAF's target_vars (t, q, u10, v10 -> tmp_2maboveground, spfh_2maboveground,
ugrd_10maboveground, vgrd_10maboveground); winds are grid-relative like URMA's analysis.
Run from the repo root on one GPU.
"""
import argparse
import hashlib
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from predict import load_model
from utils.YParams import YParams
from utils.dataloader_ocelot3_parquet import (STATE_FEATURE_NAMES, Ocelot3ParquetDataset, infer_grid_shape,
                                              ocelot3_in_chans, ocelot3_pad_multiple)
from utils.inference_functions import build_model_input_from_ocelot3
from utils.ocelot3_grid_source import split_pad


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config_filepath", required=True, help="training YAML, e.g. config/params_lowres_ocelot3_2p5.yaml")
    p.add_argument("--config_name", default="EncDec")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--run", required=True, help="run name, e.g. ad_b (directory under --out_root)")
    p.add_argument("--tag", default=None, help="test_outputs subdirectory (default <ckpt>_<start>_<end>_day<N>_cv03wf)")
    p.add_argument("--out_root", default="/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs1")
    p.add_argument("--start_date", default="2025-01-01")
    p.add_argument("--end_date", default="2025-12-31")
    p.add_argument("--test_day_stride", type=int, default=8)
    p.add_argument("--test_hours", type=int, nargs="+", default=[0, 6, 12, 18])
    p.add_argument("--urma_cv03_suffix", default="_03")
    p.add_argument("--urma_cv03_data_path", default="/scratch5/purged/Xin.C.Jin/data/v2_errinv/diag_urma_2p5")
    p.add_argument("--limit", type=int, default=0, help="only the first N test bins (pipeline checks)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def build_params(cli):
    params = YParams(os.path.abspath(cli.config_filepath), cli.config_name)
    params["hold_out_obs"] = False  # test: the model sees every station ob
    params["img_size_y"], params["img_size_x"] = infer_grid_shape(params.ocelot3_static_data_dir,
                                                                  pad_multiple=ocelot3_pad_multiple(params))
    params["in_chans"] = ocelot3_in_chans(params)
    return params


def select_test_bins(bins, start_date, day_stride, hours):
    """Bins on every day_stride-th day from start_date at the given hours (as Aardvark's)."""
    start = pd.Timestamp(start_date)
    keep = []
    for b in bins:
        t = pd.Timestamp(datetime.strptime(b.split("=", 1)[1], "%Y-%m-%d_%H"))
        if (t.normalize() - start).days % day_stride == 0 and t.hour in hours:
            keep.append(b)
    return keep


# ---- URMA held-out obs: copied from aardvark/predict_ocelot.py (keep in sync) ----

URMA_CV03_COLS = ["latitude", "longitude", "station_id", "observation", "omb",
                  "prep_use_flag", "analysis_use_flag", "time", "wind_factor", "obs_error"]
URMA_CV03_OPTIONAL = {"time": np.nan, "wind_factor": 1.0, "obs_error": np.nan}


def _station_key(station_ids, seed=0):
    """ocelot3's stable 64-bit station hash (withheld_station_mask's station_key)."""
    ids = np.char.strip(np.asarray(station_ids).astype(str))
    uniq, inv = np.unique(ids, return_inverse=True)
    hashes = np.array([int.from_bytes(hashlib.blake2b(f"{seed}:{s}".encode(), digest_size=8).digest(), "little")
                       for s in uniq], dtype=np.uint64)
    return hashes.view(np.int64)[inv]


def urma_cv03_ges_fields(cv, ges_path):
    out, err = np.full(len(cv), np.nan), np.full(len(cv), np.nan)
    if not len(cv) or not os.path.exists(ges_path) or not np.isfinite(cv["time"].to_numpy(float)).any():
        return out, err
    cols = ["station_id", "time", "latitude", "longitude", "observation", "omb"]
    have_err = "obs_error" in pq.ParquetDataset(ges_path).schema.names
    try:
        ges = pd.read_parquet(ges_path, columns=cols + (["obs_error"] if have_err else []))
    except (KeyError, ValueError):
        return out, err

    def key(d):
        return pd.MultiIndex.from_arrays([
            d["station_id"].astype(str).str.strip().to_numpy(),
            np.round(d["time"].to_numpy(float)), np.round(d["latitude"].to_numpy(float), 4),
            np.round(d["longitude"].to_numpy(float), 4), np.round(d["observation"].to_numpy(float), 4)])
    gk = key(ges)
    uniq = ~gk.duplicated(keep=False)
    pos = pd.Index(gk[uniq]).get_indexer(key(cv))
    ok = pos >= 0
    out[ok] = ges["omb"].to_numpy(float)[uniq][pos[ok]]
    if have_err:
        err[ok] = ges["obs_error"].to_numpy(float)[uniq][pos[ok]]
    return out, err


def urma_cv03_arrays(dataset, bin_name, suffix="_03", warned=None, cv_dir=None):
    warned = set() if warned is None else warned
    fill = getattr(dataset, "fill_values", None)
    date_part, hour = bin_name.split("=", 1)[1].rsplit("_", 1)
    year = date_part.split("-")[0]
    cycles = dataset.loader._cycles_for_hour(int(hour))
    anl_time = int(pd.Timestamp(f"{date_part} {int(hour):02d}:00", tz="UTC").timestamp())
    out = {}
    for inst_name, inst_cfg in (dataset.observation_config.get("conventional") or {}).items():
        file_base = inst_cfg.get("zarr_name", inst_name) + suffix
        root = dataset.data_dir
        if cv_dir and os.path.isdir(os.path.join(cv_dir, f"{file_base}_{year}.parquet")):
            root = cv_dir
        dfs = []
        for cycle in cycles:
            path = os.path.join(root, f"{file_base}_{year}.parquet", f"date={date_part}", f"cycle={cycle}")
            if os.path.exists(path):
                have = set(pq.ParquetDataset(path).schema.names)
                df = pd.read_parquet(path, columns=[c for c in URMA_CV03_COLS
                                                    if c in have or c not in URMA_CV03_OPTIONAL])
                for c, default in URMA_CV03_OPTIONAL.items():
                    if c not in df:
                        df[c] = default
                df = df[np.floor(df["prep_use_flag"].to_numpy()) == 3].copy()
                ges_base = f"{inst_cfg.get('zarr_name', inst_name)}_{year}.parquet"
                ges_root = cv_dir if cv_dir and os.path.isdir(os.path.join(cv_dir, ges_base)) else dataset.data_dir
                ges_path = os.path.join(ges_root, ges_base, f"date={date_part}", f"cycle={cycle}")
                df["omb_ges"], df["obs_error_ges"] = urma_cv03_ges_fields(df, ges_path)
                dfs.append(df)
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            if fill:
                df = df.replace(list(fill), np.nan)
            df = df.dropna(subset=["latitude", "longitude"])
        else:
            if inst_name not in warned:
                print(f"  WARNING: no {file_base}_{year}.parquet for {bin_name}; empty urmacv_{inst_name}_*")
                warned.add(inst_name)
            df = pd.DataFrame({c: np.array([], dtype=float) for c in URMA_CV03_COLS + ["omb_ges", "obs_error_ges"]})
        key = _station_key(df["station_id"].to_numpy()) if len(df) else np.zeros(0, dtype=np.int64)
        auf = np.nan_to_num(df["analysis_use_flag"].to_numpy(dtype=np.float64), nan=-9)
        t_ob = df["time"].to_numpy(dtype=np.float64)
        dt_min = (t_ob - anl_time) / 60.0
        t_ob = np.where(np.isfinite(t_ob), t_ob, -1).astype(np.int64)
        for name, arr in (
            ("lon_deg", df["longitude"].to_numpy(dtype=np.float32)),
            ("lat_deg", df["latitude"].to_numpy(dtype=np.float32)),
            ("obs", df["observation"].to_numpy(dtype=np.float32)),
            ("oma", df["omb"].to_numpy(dtype=np.float32)),
            ("station_key", np.asarray(key, dtype=np.int64)),
            ("auf", auf.astype(np.int16)),
            ("time", t_ob),
            ("dt_min", dt_min.astype(np.float32)),
            ("omb_ges", df["omb_ges"].to_numpy(dtype=np.float32)),
            ("wind_factor", np.nan_to_num(df["wind_factor"].to_numpy(dtype=np.float32), nan=1.0)),
            ("obs_error", df["obs_error"].to_numpy(dtype=np.float32)),
            ("obs_error_ges", df["obs_error_ges"].to_numpy(dtype=np.float32)),
        ):
            out[f"urmacv_{inst_name}_{name}"] = torch.from_numpy(np.ascontiguousarray(arr))
    return out

# ---- end of the copy ----


def main():
    cli = parse_args()
    params = build_params(cli)
    device = torch.device(cli.device)
    ckpt_stem = os.path.splitext(os.path.basename(cli.checkpoint))[0].replace(".", "_")
    tag = cli.tag or f"{ckpt_stem}_{cli.start_date}_{cli.end_date}_day{cli.test_day_stride}_cv03wf"
    out_dir = os.path.join(cli.out_root, cli.run, "test_outputs", tag)
    bins_dir = os.path.join(out_dir, "bins")
    os.makedirs(bins_dir, exist_ok=True)
    print(f"Checkpoint: {cli.checkpoint}\nOutput dir: {out_dir}")

    dataset = Ocelot3ParquetDataset(params, cli.start_date, cli.end_date, train=False)
    test_bins = select_test_bins(dataset.binned_samples, cli.start_date, cli.test_day_stride, cli.test_hours)
    if cli.limit:
        test_bins = test_bins[:cli.limit]
    print(f"Test: every {cli.test_day_stride}th day, hours {cli.test_hours}: {len(test_bins)} bins")

    model = load_model(params, cli.checkpoint, device)
    amp_dtype = torch.bfloat16 if str(getattr(params, "amp_dtype", "float16")).lower() in ("bf16", "bfloat16") \
        else torch.float16
    use_amp = bool(getattr(params, "enable_amp", False)) and device.type == "cuda"

    feature_names = [STATE_FEATURE_NAMES[v] for v in dataset.state_vars]
    ges_stats = dataset.feature_stats["ges"]
    mean = np.array([ges_stats[k][0] for k in feature_names], dtype=np.float32)
    std = np.array([ges_stats[k][1] if ges_stats[k][1] > 0 else 1.0 for k in feature_names], dtype=np.float32)

    h, w = dataset.grid_shape
    top, _ = split_pad(dataset.padded_shape[0] - h)
    left, _ = split_pad(dataset.padded_shape[1] - w)
    crop = lambda a: a[..., top:top + h, left:left + w]
    flat = lambda a: np.ascontiguousarray(crop(a).reshape(a.shape[0], -1).T)  # (C, H, W) -> (M, C)
    lon_deg = torch.from_numpy(np.mod(dataset.grid_lon, 360.0).astype(np.float32).ravel())
    lat_deg = torch.from_numpy(dataset.grid_lat.astype(np.float32).ravel())

    processed, skipped, warned = [], [], set()
    t0 = time.time()
    for bin_name in test_bins:
        idx = dataset.binned_samples.index(bin_name)
        try:
            inp, aux = build_model_input_from_ocelot3(dataset, idx, params)
            _, anal_valid = dataset._state_grid_and_mask(dataset.anal_loader, "anal", bin_name)
        except Exception as e:  # missing partitions
            print(f"  skip {bin_name}: {e}")
            skipped.append(bin_name)
            continue
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = model(torch.from_numpy(inp).unsqueeze(0).to(device))
        pred = pred[0].float().cpu().numpy()
        ges_norm = aux["inp_pred"]
        if params.learn_residual:
            y_hat = pred                                   # predicted analysis - background
            y_target = aux["target_field_res_norm"]        # URMA analysis - background
        else:
            y_hat = pred - ges_norm
            y_target = aux["target_field_norm"] - ges_norm
        valid = flat(np.asarray(aux["field_mask"], dtype=bool)) & np.ascontiguousarray(
            anal_valid.reshape(anal_valid.shape[0], -1).T)
        ges_phys = flat(ges_norm) * std + mean
        torch.save({
            "lon_deg": lon_deg, "lat_deg": lat_deg,
            "y_hat": torch.from_numpy(flat(y_hat)),
            "y_target": torch.from_numpy(flat(y_target)),
            "ges": torch.from_numpy(ges_phys.astype(np.float32)),
            "valid_mask": torch.from_numpy(valid),
        }, os.path.join(bins_dir, f"{bin_name}.pt"))
        torch.save(urma_cv03_arrays(dataset, bin_name, cli.urma_cv03_suffix, warned, cli.urma_cv03_data_path),
                   os.path.join(bins_dir, f"{bin_name}_raw.pt"))
        m = valid
        rmse = np.sqrt(np.mean((flat(y_hat)[m[:, 0], 0] - flat(y_target)[m[:, 0], 0]) ** 2)) * std[0]
        processed.append(bin_name)
        print(f"  {bin_name}: {feature_names[0]} increment RMSE vs URMA {rmse:.4f}  ({time.time() - t0:.0f}s)",
              flush=True)

    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump({
            "created": datetime.now().isoformat(timespec="seconds"),
            "checkpoint": os.path.abspath(cli.checkpoint),
            "config_filepath": os.path.abspath(cli.config_filepath),
            "inference_args": vars(cli),
            "feature_names": feature_names,
            "ges_feature_stats": {k: [float(mean[i]), float(std[i])] for i, k in enumerate(feature_names)},
            "normalize_increment": False,
            "target_is_anal": False,
            "grid_shape": [h, w],
            "bins_processed": processed,
            "bins_skipped": skipped,
        }, f, indent=2, default=str)
    print(f"Done: {len(processed)} bins ({len(skipped)} skipped) in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
