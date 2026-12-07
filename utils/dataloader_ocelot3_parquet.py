"""ADAF-RTMA Dataset that reads Ocelot3's URMA Parquet data via Ocelot3's own
parsing/QC/normalization code (installed from the standalone `orca-common`
package, https://github.com/xincjin-NOAA/orca-common), instead of the
per-timestep NetCDF files read by utils/dataloader_multifiles_ges_goes.py.

Ported from the adaf repo (utils/data_loader_ocelot3_parquet.py) and adapted
to this repo's conventions -- see docs/OCELOT3_ADAPTER.md. Differences from
the adaf version:
  * __getitem__ returns the *raw* 11-tuple this repo's Trainer.prepare_batch
    expects (gpu_assemble): (inp_pred, inp_obs, inp_sat, topo, field_tar,
    obs_tar, field_mask, obs_tar_mask, heldout_mask, lat, lon). field_obs_tar, the
    residual and the input concat are done on the GPU by the Trainer, not here.
  * Channel order follows params.target_vars (q, t, u10, v10 by default)
    instead of a fixed (t, q, u10, v10), so per-channel loss logs line up.
  * inp_sat is an empty (0, H, W) array -- Ocelot3 has no satellite source
    (its observation_config "satellite" block is empty).
  * Padding: LowResEncDec (arch: lowres) reflect-pads its input internally,
    so by default this path stays on the native grid. For the flat EncDec the
    grid is padded up to a multiple of patch_size * window_size, as in adaf.
    Override with params.ocelot3_pad_multiple.
  * Sampling reuses this repo's FractionalDistributedSampler / seeded
    RandomSampler, same as get_data_loader for the NetCDF path.
  * Each Parquet bin is fetched once per hour (not once per variable), and
    the obs->grid KDTree is built once per dataset.

Design decisions carried over unchanged from adaf:
  * No re-gridding: ges/anal fields are read on Ocelot3's native grid and only
    reshaped (utils/ocelot3_grid_source.py). Point observations are rasterized
    (nearest cell) onto that grid.
  * Normalization is Ocelot3's own z-score (FEATURE_STATS), not this repo's
    min-max stats -- losses are not comparable across the two data sources.
  * Schema is the aardvark-branch obs_config_urma_ok.py (surface_obs_t/u/v/q,
    spfh_2maboveground), confirmed against the real urma_ok data.
"""
import logging
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, DistributedSampler, RandomSampler, Subset

try:
    from orca_common.dataset_timeseries import ParquetDataManager, generate_binned_timestamp_list
    from orca_common.observation_config import load_observation_config
    from orca_common.utils import DEFAULT_DTYPE
except ModuleNotFoundError as e:
    if e.name != "orca_common":
        raise
    raise ModuleNotFoundError(
        "data_source=ocelot3 needs the orca_common package in this environment: "
        "pip install -e /path/to/orca-common  (or pip install git+https://github.com/xincjin-NOAA/orca-common). "
        "See docs/OCELOT3_ADAPTER.md."
    ) from e
from utils.dataloader_multifiles_ges_goes import FractionalDistributedSampler, GetDataset
from utils.ocelot3_grid_source import (
    build_grid_tree,
    flat_to_grid,
    load_static_grid,
    pad_shape,
    pad_to_shape,
    rasterize_points_to_grid,
    split_pad,
)

# ges_cfg["features"] names for each state variable, and the single-feature
# conventional instrument for each -- from orca_common's obs_config_urma_ok.py.
STATE_FEATURE_NAMES = {
    "t": "tmp_2maboveground",
    "q": "spfh_2maboveground",
    "u10": "ugrd_10maboveground",
    "v10": "vgrd_10maboveground",
}
CONVENTIONAL_INSTRUMENTS = {"t": "diag_t", "q": "diag_q", "u10": "diag_u", "v10": "diag_v"}

# ocelot3_obs_space="background": factor from the obs' physical units to the background's.
# GSI's q obs are g/kg, URMA's spfh is kg/kg; t (K) and u, v (m/s) already match.
OBS_TO_BACKGROUND_UNITS = {"q": 1.0e-3}

# URMA 2.5 km Lambert conformal grid (LoV, standard latitude), as orca_common's URMA_LAMBERT:
# the background's u, v are grid-relative, GSI's station winds earth-relative.
URMA_LAMBERT = (265.0, 25.0)

# How many consecutive unreadable bins __getitem__ steps past before giving up.
MAX_BAD_BIN_SKIPS = 24

logger = logging.getLogger(__name__)


class MissingBinData(KeyError):
    """A bin's ges or anal state data couldn't be loaded."""

####################

class LeanStateManager(ParquetDataManager):
    """ParquetDataManager for one gridded state instrument (ges or anal), computing only what
    ADAF uses: features_norm, features_valid_mask, lat_deg, lon_deg.

    Same file layout, cycles, fill-value replacement, NaN lat/lon drop, validity mask and
    StandardScaler normalization as orca_common's get_data_for_bin + extract_features_from_df
    for a state instrument (which has no QC filters, drop_rows, subsampling or outlier cut), so
    the arrays are identical (checked by experiments/adaf_vs1/profile_loader.py --verify). It
    skips what dominated the 2p5 background's load time: reading every column, the per-column
    statistics computed for a debug log, and the position/time features ADAF does not use.
    """

    def get_data_for_bin(self, bin_name):
        if bin_name in self.processed_data_cache:
            return self.processed_data_cache[bin_name]
        (obs_type, inst_cfgs), = self.observation_config.items()
        (inst_name, cfg), = inst_cfgs.items()
        feature_keys = list(cfg["features"])
        columns = ["latitude", "longitude"] + feature_keys
        file_base = cfg.get("zarr_name", inst_name)
        date_part, hour = bin_name.split("=")[1].rsplit("_", 1)
        year = date_part.split("-")[0]

        def read(path):
            df = pd.read_parquet(path, columns=columns)
            if self.fill_values:
                # df.replace(fill_values, NaN), column by column in numpy (pandas' replace was most
                # of the read time); non-float columns keep pandas' replace and its dtype handling.
                for c in df.columns:
                    vals = df[c].to_numpy()
                    if vals.dtype.kind != "f":
                        df[c] = df[c].replace(self.fill_values, np.nan)
                        continue
                    hit = np.isin(vals, self.fill_values)
                    if hit.any():
                        vals = vals.copy()
                        vals[hit] = np.nan
                        df[c] = vals
            return df

        dfs = []
        for cycle in self._cycles_for_hour(int(hour)):
            try:
                dfs.append(read(os.path.join(self.data_dir, f"{file_base}_{year}.parquet",
                                             f"date={date_part}", f"cycle={cycle}")))
            except Exception:
                continue
        if not dfs:  # old single-partition layout
            try:
                dfs = [read(os.path.join(self.data_dir, file_base + ".parquet", bin_name))]
            except Exception as e:
                logger.warning("Could not load %s for bin %s: %s", file_base, bin_name, e)
        result = {obs_type: {}}
        if dfs:
            df = pd.concat(dfs, ignore_index=True).dropna(subset=["latitude", "longitude"])
            if not df.empty:
                features = np.array(df[feature_keys].values, copy=True)
                valid = ~np.isnan(features)
                features[~valid] = 0
                stats = self.feature_stats.get(inst_name, {})
                means = np.array([stats.get(k, [0, 1])[0] for k in feature_keys])
                stds = np.array([stats.get(k, [0, 1])[1] for k in feature_keys])
                scaler = StandardScaler()
                scaler.mean_ = means
                scaler.scale_ = np.where(stds > 0, stds, 1.0)
                result[obs_type][inst_name] = {
                    "features_norm": torch.tensor(scaler.transform(features), dtype=DEFAULT_DTYPE),
                    "features_valid_mask": torch.tensor(valid, dtype=torch.bool),
                    "lat_deg": df["latitude"].values,
                    "lon_deg": df["longitude"].values,
                }
        self.processed_data_cache[bin_name] = result
        if len(self.processed_data_cache) > self.cache_size:
            self.processed_data_cache.popitem(last=False)
        return result

####################

def ocelot3_pad_multiple(params):
    """How far to pad the native grid. LowResEncDec pads internally, so 1 (no
    padding) there; the flat EncDec needs patch_size * window_size."""
    explicit = getattr(params, "ocelot3_pad_multiple", None)
    if explicit is not None:
        return int(explicit)
    if str(getattr(params, "arch", "") or "").lower() == "lowres":
        return 1
    return int(getattr(params, "patch_size", 1)) * int(getattr(params, "window_size", 1))


def infer_grid_shape(static_data_dir, pad_multiple=1):
    """(H, W) to set params.img_size_y/x to before the model is built."""
    _, _, (h, w) = load_static_grid(static_data_dir)
    return pad_shape(h, w, pad_multiple)


def lambert_rotation_angle(lon_deg, lov=URMA_LAMBERT[0], latin=URMA_LAMBERT[1]):
    """Angle (radians) between grid and earth axes on a Lambert conformal grid:
    sin(latin) * (lon - LoV), as orca_common.evaluation_inference_utils._grid_to_earth_wind."""
    dl = (np.asarray(lon_deg, dtype=np.float64) - lov + 180.0) % 360.0 - 180.0
    return np.deg2rad(np.sin(np.deg2rad(latin)) * dl)


def earth_to_grid_wind(u_earth, v_earth, angle):
    """Inverse of orca_common's _grid_to_earth_wind: earth-relative (u, v) -> grid-relative."""
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    return cos_a * u_earth - sin_a * v_earth, sin_a * u_earth + cos_a * v_earth


def ocelot3_in_chans(params):
    """Model input channels for this path: background + obs window + topography (no satellite)."""
    n_vars = len(params.target_vars)
    return n_vars * (1 + params.obs_time_window) + 1

####################

class Ocelot3ParquetDataset(Dataset):
    """Drop-in replacement for dataloader_multifiles_ges_goes.GetDataset
    that sources ges/anal/obs from Ocelot3 Parquet files."""

    def __init__(self, params, start_date, end_date, train):
        self.params = params
        self.train = train
        self.data_dir = params.ocelot3_data_dir
        self.static_data_dir = params.ocelot3_static_data_dir
        self.obs_time_window = params.obs_time_window
        self.delta_time = int(getattr(params, "ocelot3_delta_time", 1) or 1)

        self.state_vars = list(params.target_vars)
        unknown = [v for v in self.state_vars if v not in STATE_FEATURE_NAMES]
        if unknown:
            raise ValueError(
                f"target_vars {unknown} have no Ocelot3 mapping; "
                f"supported: {list(STATE_FEATURE_NAMES)}"
            )

        (
            self.observation_config,
            self.feature_stats,
            self.fill_values,
            _instrument_weights,
            _increment_stats,
        ) = load_observation_config(
            exp_type=str(getattr(params, "ocelot3_exp_type", "rtma_ok") or "rtma_ok"),
            config_name=str(getattr(params, "ocelot3_obs_config", "urma_ok") or "urma_ok"),
        )
        # How station obs are scaled before rasterizing:
        #   "obs_stats"  (default, the OK runs): each instrument's own observation z-score.
        #   "background": physical value -> background units -> the background's z-score, so an
        #                 ob and the background at its cell are directly comparable (obs - ges = O-B).
        self.obs_space = str(getattr(params, "ocelot3_obs_space", "obs_stats") or "obs_stats")
        if self.obs_space not in ("obs_stats", "background"):
            raise ValueError(f"ocelot3_obs_space must be 'obs_stats' or 'background', got {self.obs_space!r}")
        # Rotate station winds earth -> grid-relative (URMA's frame); needs both u10 and v10.
        self.rotate_wind = bool(getattr(params, "ocelot3_rotate_wind", False))
        if self.rotate_wind and (self.obs_space != "background" or not {"u10", "v10"} <= set(self.state_vars)):
            raise ValueError("ocelot3_rotate_wind needs ocelot3_obs_space='background' and both u10 and v10 in target_vars")

        if "state" not in self.observation_config or "ges" not in self.observation_config["state"]:
            raise ValueError("observation_config has no state/ges instrument -- check orca_common's obs_config_urma_ok.py.")
        self.ges_cfg = self.observation_config["state"]["ges"]
        self.ges_feature_idx = {
            v: self.ges_cfg["features"].index(STATE_FEATURE_NAMES[v]) for v in self.state_vars
        }

        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        if start.year != end.year:
            # generate_binned_timestamp_list takes MM/DD + a single year
            raise ValueError(f"Ocelot3 date range must lie within one year; got {start_date} .. {end_date}")
        self.binned_samples = generate_binned_timestamp_list(
            start.strftime("%m/%d"), end.strftime("%m/%d"), start.year, self.delta_time
        )

        # Three managers, so each read touches only what it needs: `loader` the background (one
        # full-grid read per sample), `obs_loader` the station obs (read for each hour of the obs
        # window), `anal_loader` the analysis. One manager for all instruments re-read and
        # re-normalized the 3.7M-point 2p5 background for every earlier obs hour.
        # ocelot3_lean_state (default True): LeanStateManager for ges/anal, same arrays, faster.
        state_manager = LeanStateManager if getattr(params, "ocelot3_lean_state", True) else ParquetDataManager
        self.loader = state_manager(
            data_dir=self.data_dir,
            observation_config={"state": {"ges": self.ges_cfg}},
            feature_stats=self.feature_stats,
            fill_values=self.fill_values,
            delta_time=self.delta_time,
        )
        self.obs_loader = ParquetDataManager(
            data_dir=self.data_dir,
            # only the instruments of target_vars (e.g. not diag_ps, which ADAF does not use yet)
            observation_config={"conventional": {
                name: cfg for name, cfg in self.observation_config.get("conventional", {}).items()
                if name in {CONVENTIONAL_INSTRUMENTS[v] for v in self.state_vars}}},
            feature_stats=self.feature_stats,
            fill_values=self.fill_values,
            delta_time=self.delta_time,
        )
        # anal isn't a top-level obs_config key -- it's ges's own config pointed
        # at anal_zarr_name, sharing ges's normalization stats so anal and ges
        # are in the same z-scored space.
        anal_zarr_name = self.ges_cfg.get("anal_zarr_name", "anal_urma")
        anal_obs_config = {"state": {"anal": {**self.ges_cfg, "zarr_name": anal_zarr_name}}}
        anal_feature_stats = {**self.feature_stats, "anal": self.feature_stats.get("ges", {})}
        self.anal_loader = state_manager(
            data_dir=self.data_dir,
            observation_config=anal_obs_config,
            feature_stats=anal_feature_stats,
            fill_values=self.fill_values,
            delta_time=self.delta_time,
        )

        self.terrain, self.slmask, self.grid_shape = load_static_grid(self.static_data_dir)
        pad_multiple = ocelot3_pad_multiple(params)
        self.padded_shape = pad_shape(*self.grid_shape, pad_multiple)
        if (params.img_size_y, params.img_size_x) != self.padded_shape:
            raise ValueError(
                f"params.img_size_y/x = {(params.img_size_y, params.img_size_x)} does not match "
                f"{self.padded_shape} (native grid {self.grid_shape} padded to a multiple of "
                f"{pad_multiple}) -- set them from infer_grid_shape() before building the model."
            )

        probe = self.loader.get_data_for_bin(self.binned_samples[0])
        if "ges" not in probe.get("state", {}):
            raise KeyError(
                f"No 'ges' data returned for bin {self.binned_samples[0]!r} -- check that a matching "
                f"Hive partition (<file_base>_<year>.parquet/date=.../cycle=...) exists under "
                f"data_dir={self.data_dir!r}."
            )
        ges_probe = probe["state"]["ges"]
        self.grid_lat = flat_to_grid(ges_probe["lat_deg"], self.grid_shape, name="ges.lat_deg")
        self.grid_lon = flat_to_grid(ges_probe["lon_deg"], self.grid_shape, name="ges.lon_deg")
        self.grid_tree = build_grid_tree(self.grid_lat, self.grid_lon)
        if self.rotate_wind:
            self.wind_angle = lambert_rotation_angle(self.grid_lon).astype(np.float32)

    ###

    def __len__(self):
        return len(self.binned_samples)

    ###

    def _state_grid_and_mask(self, loader, state_key, bin_name):
        inst = loader.get_data_for_bin(bin_name).get("state", {}).get(state_key)
        if inst is None:
            # orca_common drops an instrument it couldn't read (e.g. a partition missing lat/lon)
            raise MissingBinData(f"no '{state_key}' data for bin {bin_name}")
        feats = inst["features_norm"].numpy()           # (N, target_dim), z-scored
        valid = inst["features_valid_mask"].numpy()     # (N, target_dim), bool
        grids, masks = [], []
        for v in self.state_vars:
            col = self.ges_feature_idx[v]
            grids.append(flat_to_grid(feats[:, col], self.grid_shape, name=f"{state_key}.{v}"))
            masks.append(flat_to_grid(valid[:, col], self.grid_shape, name=f"{state_key}.{v}.valid"))
        return np.stack(grids, axis=0).astype(np.float32), np.stack(masks, axis=0)

    def _rasterize_obs(self, bin_name):
        """(n_vars, H, W) rasterized station obs for one hourly bin, 0 = no station."""
        if self.obs_space == "background":
            return self._rasterize_obs_background(bin_name)
        conv = self.obs_loader.get_data_for_bin(bin_name).get("conventional", {})
        out = np.zeros((len(self.state_vars),) + tuple(self.grid_shape), dtype=np.float32)
        for i, v in enumerate(self.state_vars):
            inst = conv.get(CONVENTIONAL_INSTRUMENTS[v])
            if inst is None:
                continue
            val = inst["features_norm"].numpy()[:, 0]  # single-feature instrument
            valid = inst["features_valid_mask"].numpy()[:, 0]
            out[i] = rasterize_points_to_grid(
                inst["lat_deg"][valid], inst["lon_deg"][valid], val[valid],
                self.grid_lat, self.grid_lon, self.grid_shape, tree=self.grid_tree,
            )
        return out

    def _obs_physical(self, v, inst):
        """(lat, lon, value) of the valid obs of instrument `inst`, value in the background's units."""
        name = CONVENTIONAL_INSTRUMENTS[v]
        mean, std = self.feature_stats[name]["observation"]
        val = inst["features_norm"].numpy()[:, 0].astype(np.float64)  # 'observation' is feature 0
        valid = inst["features_valid_mask"].numpy()[:, 0]
        phys = (val[valid] * std + mean) * OBS_TO_BACKGROUND_UNITS.get(v, 1.0)
        return np.asarray(inst["lat_deg"])[valid], np.asarray(inst["lon_deg"])[valid], phys

    def _rasterize_with_presence(self, lat, lon, val):
        """rasterize_points_to_grid (nearest cell, mean of the obs in a cell, 0 elsewhere) plus a
        boolean mask of the cells that got an ob, from one KD-tree query."""
        h, w = self.grid_shape
        out = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros((h, w), dtype=np.int32)
        ok = ~(np.isnan(lat) | np.isnan(lon) | np.isnan(val))
        if np.any(ok):
            _, idx = self.grid_tree.query(np.stack([lat[ok], lon[ok]], axis=1), k=1)
            row, col = idx // w, idx % w
            np.add.at(out, (row, col), val[ok])
            np.add.at(counts, (row, col), 1)
        present = counts > 0
        out[present] = out[present] / counts[present]
        return out, present

    def _rasterize_obs_background(self, bin_name):
        """Station obs in the background's units and z-score (and grid-relative winds when
        ocelot3_rotate_wind), so obs minus background at a station cell is its O-B."""
        conv = self.obs_loader.get_data_for_bin(bin_name).get("conventional", {})
        shape = tuple(self.grid_shape)
        phys, present = {}, {}
        for v in self.state_vars:
            inst = conv.get(CONVENTIONAL_INSTRUMENTS[v])
            if inst is None:
                phys[v] = np.zeros(shape, dtype=np.float32)
                present[v] = np.zeros(shape, dtype=bool)
                continue
            lat, lon, val = self._obs_physical(v, inst)
            # 0 m/s is a valid wind, so presence is tracked apart from the value.
            phys[v], present[v] = self._rasterize_with_presence(lat, lon, val)
        if self.rotate_wind:
            # Both components are needed to rotate; a cell with only one is dropped.
            both = present["u10"] & present["v10"]
            u_g, v_g = earth_to_grid_wind(phys["u10"], phys["v10"], self.wind_angle)
            phys["u10"], phys["v10"] = np.where(both, u_g, 0), np.where(both, v_g, 0)
            present["u10"] = present["v10"] = both
        out = np.zeros((len(self.state_vars),) + shape, dtype=np.float32)
        ges_stats = self.feature_stats["ges"]
        for i, v in enumerate(self.state_vars):
            mean, std = ges_stats[STATE_FEATURE_NAMES[v]]
            out[i] = np.where(present[v], (phys[v] - mean) / std, 0)
        return out

    @staticmethod
    def _bin_name_at_offset(bin_name, hours_back):
        # bin_name format: "date=YYYY-MM-DD_HH"
        date_part, hour = bin_name.split("=", 1)[1].rsplit("_", 1)
        dt = pd.to_datetime(date_part) + pd.Timedelta(hours=int(hour) - hours_back)
        return f"date={dt.strftime('%Y-%m-%d')}_{dt.strftime('%H')}"

    def _read_obs_window(self, bin_name):
        """(n_vars, obs_time_window, H, W), oldest hour first -- same layout as the NetCDF sta_* vars."""
        hours = [self._rasterize_obs(self._bin_name_at_offset(bin_name, self.obs_time_window - 1 - k))
                 for k in range(self.obs_time_window)]
        return np.stack(hours, axis=1)

    @staticmethod
    def _build_obs_mask(reference_grid, ratio, seed):
        """Boolean (H, W) mask of a random `ratio` fraction of nonzero (station) cells to hold out.
        Same shuffle/split as GetDataset.__getitem__ in dataloader_multifiles_ges_goes.py."""
        if seed != 0:  # 0 = random seed
            np.random.seed(seed)
        flat = reference_grid.reshape(-1)
        obs_indices = np.where(flat != 0)[0]
        hold_out_num = int(len(obs_indices) * ratio)
        np.random.shuffle(obs_indices)
        mask = np.zeros(flat.shape, dtype=bool)
        mask[obs_indices[:hold_out_num]] = True
        return mask.reshape(reference_grid.shape)

    def _padded_lat_lon(self):
        h, w = self.grid_shape
        top, bottom = split_pad(self.padded_shape[0] - h)
        left, right = split_pad(self.padded_shape[1] - w)
        lat = np.pad(self.grid_lat[:, 0], (top, bottom), mode="edge")
        lon = np.pad(self.grid_lon[0, :], (left, right), mode="edge")
        return lat, lon

    ###

    def _heldout_mask(self, station_mask, bin_idx):
        """(H, W) float mask of held-out station cells: the NetCDF loader's
        GetDataset._heldout_mask (random hold_out_ratio_min..max fraction when training, fixed
        hold_out_obs_ratio otherwise, optional block hold-out), so both paths hold out alike."""
        return GetDataset._heldout_mask(self, station_mask, bin_idx)

    def __getitem__(self, idx):
        # A bin with unreadable ges/anal is replaced by the next readable one, so a few bad
        # partitions don't kill the run (the default collate can't take a None sample).
        n = len(self.binned_samples)
        for k in range(min(n, MAX_BAD_BIN_SKIPS + 1)):
            bin_name = self.binned_samples[(idx + k) % n]
            try:
                return self._load_bin(bin_name, (idx + k) % n)
            except MissingBinData as e:
                logger.warning("Skipping bin: %s", e)
        raise RuntimeError(f"No readable ges/anal data in {MAX_BAD_BIN_SKIPS + 1} consecutive bins "
                           f"starting at {self.binned_samples[idx]} -- check data_dir={self.data_dir!r}.")

    def _load_bin(self, bin_name, bin_idx):
        h, w = self.grid_shape

        inp_pred, field_mask = self._state_grid_and_mask(self.loader, "ges", bin_name)
        field_tar, _anal_mask = self._state_grid_and_mask(self.anal_loader, "anal", bin_name)

        obs = self._read_obs_window(bin_name)  # (n_vars, T, H, W)
        obs_tar = obs[:, -1]
        obs_tar_mask = obs_tar != 0

        # Hold out stations (any variable at the analysis hour) from the model's input at every
        # hour of the window; the target keeps them, and heldout_mask marks them for the
        # held-out loss and metric.
        heldout_mask = np.zeros((h, w), dtype=np.float32)
        if self.params.hold_out_obs:
            heldout_mask = self._heldout_mask(obs_tar_mask.any(axis=0), bin_idx)
            obs = obs * (1 - heldout_mask)
        inp_obs = obs.reshape((-1, h, w))

        topo = self.terrain[np.newaxis, :, :]
        inp_sat = np.zeros((0, h, w), dtype=np.float32)

        # Pad from the native grid up to params.img_size_y/x (no-op when equal).
        pad = lambda a: pad_to_shape(a, self.padded_shape)
        lat, lon = self._padded_lat_lon()

        return (pad(inp_pred), pad(inp_obs), pad(inp_sat), pad(topo), pad(field_tar), pad(obs_tar),
                pad(field_mask), pad(obs_tar_mask), pad(heldout_mask), lat, lon)

####################

def get_data_loader_ocelot3(params, date_range, distributed, train, fractional=False):
    """Same return contract as dataloader_multifiles_ges_goes.get_data_loader.

    date_range: (start_date, end_date) strings. fractional=True applies
    params.train_sample_fraction (the training split only). Otherwise
    params.valid_sample_fraction < 1 keeps a fixed, evenly spaced subset of the
    bins (the same every epoch, so validation losses stay comparable).
    """
    start_date, end_date = date_range
    dataset = Ocelot3ParquetDataset(params, start_date, end_date, train)
    # train=False (validation): fixed hold-out (hold_out_obs_ratio, seeded per bin, no blocks),
    # unshuffled DistributedSampler, last partial batch kept -- as the NetCDF get_data_loader.

    valid_fraction = float(getattr(params, "valid_sample_fraction", 1.0))
    if not fractional and valid_fraction < 1.0:
        if valid_fraction <= 0:
            raise ValueError(f"valid_sample_fraction must be in (0, 1], got {valid_fraction}")
        n_keep = max(1, int(len(dataset) * valid_fraction))
        indices = np.linspace(0, len(dataset) - 1, n_keep).round().astype(int)
        dataset = Subset(dataset, np.unique(indices).tolist())

    sample_fraction = float(getattr(params, "train_sample_fraction", 1.0)) if fractional else 1.0
    seed = int(getattr(params, "seed", 0))

    if distributed:
        if fractional:
            sampler = FractionalDistributedSampler(dataset, sample_fraction=sample_fraction, seed=seed, drop_last=True)
        else:
            sampler = DistributedSampler(dataset, shuffle=train, seed=seed, drop_last=False)
    elif train:
        generator = torch.Generator()
        generator.manual_seed(seed)
        sampler = RandomSampler(dataset, replacement=False,
                                num_samples=max(1, int(len(dataset) * sample_fraction)),
                                generator=generator)
    else:
        sampler = None

    num_workers = params.num_data_workers
    dataloader = DataLoader(
        dataset,
        batch_size=int(params.batch_size),
        num_workers=num_workers,
        prefetch_factor=params.prefetch_factor if num_workers > 0 else None,
        shuffle=False,
        sampler=sampler,
        drop_last=train,
        pin_memory=torch.cuda.is_available(),
    )

    if train:
        return dataloader, dataset, sampler
    else:
        return dataloader, dataset

####################

def read_ocelot3_sample_for_inference(dataset, idx, hold_out_obs_ratio, seed):
    """One sample for inference, with its own hold-out split (independent of
    training's obs_mask_seed).

    Returns (inp, inp_pred, field_tar, hold_out_obs, inp_obs_for_eval,
    field_mask, lat, lon), all padded to the model's img_size and in Ocelot3's
    z-scored space. inp is the full model input (background, obs, topography);
    field_tar is the residual vs. the background when params.learn_residual.
    """
    bin_name = dataset.binned_samples[idx]
    h, w = dataset.grid_shape

    inp_pred, field_mask = dataset._state_grid_and_mask(dataset.loader, "ges", bin_name)
    field_tar, _anal_mask = dataset._state_grid_and_mask(dataset.anal_loader, "anal", bin_name)

    obs = dataset._read_obs_window(bin_name)
    obs_mask = dataset._build_obs_mask(obs[0, 0], hold_out_obs_ratio, seed)

    obs_tar = obs[:, -1]                     # analysis-time, unmasked
    inp_obs_for_eval = obs_tar * ~obs_mask   # what the model was shown
    hold_out_obs = obs_tar * obs_mask        # scored against, never shown

    inp_obs = (obs * ~obs_mask).reshape((-1, h, w))
    topo = dataset.terrain[np.newaxis, :, :]

    if dataset.params.learn_residual:
        field_tar = field_tar - inp_pred

    inp = np.concatenate((inp_pred, inp_obs, topo), axis=0)

    pad = lambda a: pad_to_shape(a, dataset.padded_shape)
    lat, lon = dataset._padded_lat_lon()
    return (pad(inp), pad(inp_pred), pad(field_tar), pad(hold_out_obs), pad(inp_obs_for_eval),
            pad(field_mask), lat, lon)
