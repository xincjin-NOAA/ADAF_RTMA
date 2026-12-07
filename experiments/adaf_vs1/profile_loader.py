"""adaf_vs1 C6: where does one 2p5 sample's load time go? (CPU, single process)

Times, for a few random 2023 bins (cold cache each time):
  - the whole __getitem__,
  - ParquetDataManager.get_data_for_bin per instrument (ges, anal, each diag),
  - rasterizing the obs window.
--verify: also check the split managers (lean ges / obs / lean anal) give exactly the arrays (values
and dtypes) of orca_common's ParquetDataManager reading every instrument (the pre-C6 setup), and the one-query rasterizer exactly matches
rasterize_points_to_grid.
Usage: python experiments/adaf_vs1/profile_loader.py [--samples 4] [--verify]
"""
import argparse
import cProfile
import os
import pstats
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from utils.YParams import YParams  # noqa: E402
from utils.dataloader_ocelot3_parquet import (  # noqa: E402
    Ocelot3ParquetDataset, infer_grid_shape, ocelot3_in_chans, ocelot3_pad_multiple,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="./config/params_lowres_ocelot3_2p5.yaml")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    params = YParams(args.config)
    params["img_size_y"], params["img_size_x"] = infer_grid_shape(params.ocelot3_static_data_dir,
                                                                  ocelot3_pad_multiple(params))
    params["in_chans"] = ocelot3_in_chans(params)
    t0 = time.time()
    ds = Ocelot3ParquetDataset(params, params.ocelot3_train_start_date, params.ocelot3_train_end_date, train=True)
    print(f"dataset init {time.time() - t0:.1f} s")

    rng = np.random.default_rng(0)
    idx = rng.choice(np.arange(3, len(ds)), size=args.samples, replace=False)
    times = []
    prof = cProfile.Profile()
    for i in idx:
        ds.loader.processed_data_cache.clear()
        ds.obs_loader.processed_data_cache.clear()
        ds.anal_loader.processed_data_cache.clear()
        t0 = time.time()
        prof.enable()
        sample = ds[int(i)]
        prof.disable()
        times.append(time.time() - t0)
        print(f"{ds.binned_samples[i]}: __getitem__ {times[-1]:.1f} s, {len(sample)} items")
    print(f"mean __getitem__ {np.mean(times):.1f} s per sample")
    pstats.Stats(prof).sort_stats("cumulative").print_stats(25)
    if args.verify:
        verify(ds, [ds.binned_samples[i] for i in idx[:2]])


def verify(ds, bins):
    from orca_common.dataset_timeseries import ParquetDataManager
    from utils.dataloader_ocelot3_parquet import CONVENTIONAL_INSTRUMENTS
    from utils.ocelot3_grid_source import rasterize_points_to_grid
    combined = ParquetDataManager(data_dir=ds.data_dir, observation_config=ds.observation_config,
                                  feature_stats=ds.feature_stats, fill_values=ds.fill_values,
                                  delta_time=ds.delta_time)
    bad = 0
    for b in bins:
        old = combined.get_data_for_bin(b)
        new = {"state": ds.loader.get_data_for_bin(b).get("state", {}),
               "conventional": ds.obs_loader.get_data_for_bin(b).get("conventional", {})}
        for obs_type in ("state", "conventional"):
            if obs_type == "conventional":  # the obs manager reads only the target_vars' instruments
                old = {**old, "conventional": {k: o for k, o in old.get("conventional", {}).items()
                                               if k in {CONVENTIONAL_INSTRUMENTS[v] for v in ds.state_vars}}}
            if sorted(old.get(obs_type, {})) != sorted(new[obs_type]):
                print(f"VERIFY FAIL {b} {obs_type}: instruments {sorted(old.get(obs_type, {}))} vs {sorted(new[obs_type])}")
                bad += 1
            for inst, o in old.get(obs_type, {}).items():
                n = new[obs_type].get(inst, {})
                for key in ("features_norm", "features_valid_mask", "lat_deg", "lon_deg"):
                    a, c = np.asarray(o[key]), np.asarray(n.get(key))
                    same = a.shape == c.shape and a.dtype == c.dtype and np.array_equal(a, c, equal_nan=(a.dtype.kind == "f"))
                    if not same:
                        print(f"VERIFY FAIL {b} {inst}.{key}")
                        bad += 1
        # analysis: lean manager vs orca_common's ParquetDataManager on the same config
        anal_ref = ParquetDataManager(data_dir=ds.data_dir, observation_config=ds.anal_loader.observation_config,
                                      feature_stats=ds.anal_loader.feature_stats, fill_values=ds.fill_values,
                                      delta_time=ds.delta_time).get_data_for_bin(b)["state"]["anal"]
        anal_new = ds.anal_loader.get_data_for_bin(b)["state"]["anal"]
        for key in ("features_norm", "features_valid_mask", "lat_deg", "lon_deg"):
            a, c = np.asarray(anal_ref[key]), np.asarray(anal_new[key])
            if not (a.shape == c.shape and a.dtype == c.dtype and np.array_equal(a, c)):
                print(f"VERIFY FAIL {b} anal.{key}")
                bad += 1
        for v in ds.state_vars:
            inst = new["conventional"].get(CONVENTIONAL_INSTRUMENTS[v])
            if inst is None:
                continue
            lat, lon, val = ds._obs_physical(v, inst)
            out, present = ds._rasterize_with_presence(lat, lon, val)
            ref = rasterize_points_to_grid(lat, lon, val, ds.grid_lat, ds.grid_lon, ds.grid_shape, tree=ds.grid_tree)
            ref_p = rasterize_points_to_grid(lat, lon, np.ones_like(val), ds.grid_lat, ds.grid_lon, ds.grid_shape,
                                             tree=ds.grid_tree) > 0
            if not (np.array_equal(out, ref) and np.array_equal(present, ref_p)):
                print(f"VERIFY FAIL {b} raster {v}: max diff {np.abs(out - ref).max()}, presence equal {np.array_equal(present, ref_p)}")
                bad += 1
    print(f"verify: {'PASS' if bad == 0 else f'{bad} FAILURES'} on {bins}")


if __name__ == "__main__":
    main()
