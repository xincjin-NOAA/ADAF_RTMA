"""adaf_vs1 C2/C3 check: station obs as the 2p5 loader rasterizes them, minus the background at
their cell, should equal GSI's O-B (`omb`) at the same stations.

For each variable, per bin, over cells with a valid ob and omb:
    d = (ob_raster - ges) - omb_raster       (physical units of the background)
Small d (|mean| and RMS well below the spread of omb) means units, sign, z-scoring and the
wind frame are right. Winds are reported three ways:
    rotated   obs and omb rotated earth -> grid (what training sees)
    unrotated obs and omb as in the diag files, against the grid-relative background
and the share of wind cells dropped because only one component was present.

Usage (compute node):  python experiments/adaf_vs1/check_obs_space.py [--bins N] [--year 2023]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.YParams import YParams  # noqa: E402
from utils.dataloader_ocelot3_parquet import (  # noqa: E402
    CONVENTIONAL_INSTRUMENTS, OBS_TO_BACKGROUND_UNITS, STATE_FEATURE_NAMES, Ocelot3ParquetDataset,
    earth_to_grid_wind, infer_grid_shape, ocelot3_in_chans, ocelot3_pad_multiple,
)
from utils.ocelot3_grid_source import rasterize_points_to_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/params_lowres_ocelot3_2p5.yaml")
    ap.add_argument("--bins", type=int, default=6, help="bins spread over the year")
    ap.add_argument("--year", type=int, default=2023)
    args = ap.parse_args()

    params = YParams(args.config)
    params["ocelot3_train_start_date"] = f"{args.year}-01-01"
    params["ocelot3_train_end_date"] = f"{args.year}-12-31"
    params["img_size_y"], params["img_size_x"] = infer_grid_shape(params.ocelot3_static_data_dir,
                                                                  ocelot3_pad_multiple(params))
    params["in_chans"] = ocelot3_in_chans(params)
    ds = Ocelot3ParquetDataset(params, params.ocelot3_train_start_date, params.ocelot3_train_end_date, train=False)
    print(f"grid {ds.grid_shape}, obs_space={ds.obs_space}, rotate_wind={ds.rotate_wind}, "
          f"obs_config={params.ocelot3_obs_config}")

    ges_stats = ds.feature_stats["ges"]
    picks = np.linspace(0, len(ds) - 1, args.bins).round().astype(int)
    rows = []
    for idx in picks:
        bin_name = ds.binned_samples[idx]
        ges_z, _ = ds._state_grid_and_mask(ds.loader, "ges", bin_name)
        ges = {v: ges_z[i] * ges_stats[STATE_FEATURE_NAMES[v]][1] + ges_stats[STATE_FEATURE_NAMES[v]][0]
               for i, v in enumerate(ds.state_vars)}
        conv = ds.obs_loader.get_data_for_bin(bin_name).get("conventional", {})

        ob, omb, present = {}, {}, {}
        for v in ds.state_vars:
            name = CONVENTIONAL_INSTRUMENTS[v]
            inst = conv.get(name)
            if inst is None:
                print(f"{bin_name}: no {name}")
                continue
            feats = list(ds.observation_config["conventional"][name]["features"])
            io, ib = feats.index("observation"), feats.index("omb")
            norm = inst["features_norm"].numpy().astype(np.float64)
            valid = inst["features_valid_mask"].numpy()
            keep = valid[:, io] & valid[:, ib]
            st = ds.feature_stats[name]
            scale = OBS_TO_BACKGROUND_UNITS.get(v, 1.0)
            o = (norm[keep, io] * st["observation"][1] + st["observation"][0]) * scale
            b = (norm[keep, ib] * st["omb"][1] + st["omb"][0]) * scale
            lat, lon = np.asarray(inst["lat_deg"])[keep], np.asarray(inst["lon_deg"])[keep]
            r = lambda x: rasterize_points_to_grid(lat, lon, x, ds.grid_lat, ds.grid_lon, ds.grid_shape,
                                                   tree=ds.grid_tree)
            ob[v], omb[v], present[v] = r(o), r(b), r(np.ones_like(o)) > 0

        def report(v, o, b, m, tag):
            d = (o - ges[v] - b)[m]
            ref = b[m]
            rows.append((bin_name, v, tag, m.sum(), d.mean(), np.sqrt((d ** 2).mean()), ref.std()))

        for v in ds.state_vars:
            if v in ob and v not in ("u10", "v10"):
                report(v, ob[v], omb[v], present[v], "")
        if "u10" in ob and "v10" in ob:
            both = present["u10"] & present["v10"]
            for v in ("u10", "v10"):
                report(v, ob[v], omb[v], present[v], "unrotated")
            angle = ds.wind_angle if ds.rotate_wind else None
            if angle is not None:
                ou, ov = earth_to_grid_wind(ob["u10"], ob["v10"], angle)
                bu, bv = earth_to_grid_wind(omb["u10"], omb["v10"], angle)
                report("u10", ou, bu, both, "rotated")
                report("v10", ov, bv, both, "rotated")
            n_u, n_v = present["u10"].sum(), present["v10"].sum()
            print(f"{bin_name}: wind cells u {n_u}, v {n_v}, both {both.sum()} "
                  f"(dropped {n_u + n_v - 2 * both.sum()})")

        # The loader's own output must match the check's rotated/background values at station cells.
        if ds.obs_space == "background":
            lo = ds._rasterize_obs(bin_name)
            for i, v in enumerate(ds.state_vars):
                if v not in ob:
                    continue
                mean, std = ges_stats[STATE_FEATURE_NAMES[v]]
                phys = lo[i] * std + mean
                m = lo[i] != 0
                if v in ("u10", "v10") and ds.rotate_wind:
                    ou, ov = earth_to_grid_wind(ob["u10"], ob["v10"], ds.wind_angle)
                    ref = ou if v == "u10" else ov
                else:
                    ref = ob[v]
                # loader uses all valid obs, the check only obs with a valid omb: compare common cells
                m &= present[v]
                print(f"{bin_name}: loader vs check {v}: max |diff| {np.abs(phys - ref)[m].max():.3g} "
                      f"over {m.sum()} cells (cells differ if an ob lacks omb)")

    print("\nbin                  var  frame      cells   mean(d)   rms(d)   std(omb)")
    for r in rows:
        print(f"{r[0]:<20} {r[1]:<4} {r[2]:<9} {r[3]:>6} {r[4]:>9.4g} {r[5]:>8.4g} {r[6]:>9.4g}")
    print("\nall bins:")
    for v in ds.state_vars:
        for tag in ("", "unrotated", "rotated"):
            sel = [r for r in rows if r[1] == v and r[2] == tag]
            if not sel:
                continue
            n = sum(r[3] for r in sel)
            mean = sum(r[3] * r[4] for r in sel) / n
            rms = np.sqrt(sum(r[3] * r[5] ** 2 for r in sel) / n)
            print(f"  {v:<4} {tag:<9} cells {n:>7}  mean(d) {mean:9.4g}  rms(d) {rms:8.4g}  "
                  f"std(omb) ~{np.mean([r[6] for r in sel]):.4g}")


if __name__ == "__main__":
    main()
