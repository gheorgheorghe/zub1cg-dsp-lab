"""Real-DEM Tower & Tripod Radar Site Profiles for Realistic Monostatic Clutter.

Extracts beam-integrated range profiles (elevation, ray-traced LOS visibility,
4/3-Earth grazing angle, and site-calibrated structural/surface clutter metadata)
from multi-resolution `terrain-radar` DEM/LOS exports for three real Ku-band
2x2-tile deployment sites:

  1. `hawthorne_rooftop` — Parking structure rooftop (~20 m AGL) across One Rocket Rd
     near Lowe's in Hawthorne, CA (33.9215 N, -118.3268 W), looking North (0 deg)
     across dense urban Hawthorne toward the Inglewood / Baldwin Hills ridge
     (71.2 m peak at 4.86 km). Clutter degrades RDM below ~10-15 deg elevation.
  2. `columbus_afb_tripod` — Ground tripod (~2.5 m AGL) just SW of Columbus AFB
     (KCBM) runways 13/31 (33.6330 N, -88.4520 W), looking NE (45 deg) perpendicular
     to the airstrips across flat concrete/grass and treeline. Clutter saturates
     below ~3 deg elevation.
  3. `point_mugu_beach` — Ground tripod (~2.5 m AGL) on the beach at NBVC Point Mugu,
     CA (34.1045 N, -119.1200 W), looking SW (225 deg) out over the Pacific Ocean
     (surf zone + open water). Clutter saturates below ~3 deg elevation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SITE_CACHE_DIR = _REPO_ROOT / "studies" / "clutter_sites"
_TERRAIN_EXPORTS_DIR = Path("/home/gheorghe/.gemini/antigravity/plugin_data/terrain-radar/exports")

R_EARTH_M = 6_371_000.0
K_FACTOR = 4.0 / 3.0
R_EFF_M = R_EARTH_M * K_FACTOR


@dataclass(frozen=True)
class DiscreteReflector:
    """Strong discrete stationary clutter scatterer (building facade, hangar, tower, buoy)."""

    range_m: float
    rcs_dbsm: float
    height_agl_m: float
    label: str
    doppler_mps: float = 0.0  # 0 for buildings; small Bragg/surf drift if desired


@dataclass(frozen=True)
class SiteSpec:
    """Physical deployment configuration for a real tower/tripod radar site."""

    key: str
    name: str
    short_label: str
    lat: float
    lon: float
    radar_height_agl_m: float
    look_az_deg: float
    az_beamwidth_deg: float
    surface_type: str  # "urban", "airfield", "ocean"
    sigma0_ref_db: float  # Ku-band area reflectivity at reference grazing angle (10 deg)
    canopy_height_m: float  # Typical urban building / tree height above bare-earth DEM
    clutter_onset_el_deg: float  # Empirical elevation below which clutter degrades RDM
    default_elevations_deg: tuple[float, ...]
    dem_export_filename: str
    description: str
    discrete_reflectors: tuple[DiscreteReflector, ...]


SITE_SPECS: dict[str, SiteSpec] = {
    "hawthorne_rooftop": SiteSpec(
        key="hawthorne_rooftop",
        name="Hawthorne Rooftop (One Rocket Rd, 20 m AGL, Look N 0°)",
        short_label="Hawthorne Rooftop (20 m)",
        lat=33.9215,
        lon=-118.3268,
        radar_height_agl_m=20.0,
        look_az_deg=0.0,
        az_beamwidth_deg=9.0,
        surface_type="urban",
        sigma0_ref_db=-6.0,  # Dense Ku-band urban/industrial vertical facades + dihedral corner reflectors
        canopy_height_m=16.0,
        clutter_onset_el_deg=12.0,
        default_elevations_deg=(18.0, 12.0, 8.0, 2.0),
        dem_export_filename="hawthorne_rooftop_los_r7km_z14.npz",
        description=(
            "2x2-tile Ku-band tripod atop parking structure (~20 m AGL) across from SpaceX "
            "on One Rocket Rd near Lowe's, facing North (0 deg) over dense urban Hawthorne "
            "commercial roofs and rising Inglewood / Baldwin Hills terrain (71.2 m at 4.86 km). "
            "Urban rooftops & vertical facades enter elevation sidelobes below ~10-15 deg."
        ),
        discrete_reflectors=(
            DiscreteReflector(1720.0, 56.0, 20.0, "Industrial Warehouse Dihedral Wall (1.72 km)"),
            DiscreteReflector(2180.0, 53.0, 24.0, "Commercial Rooftop / HVAC Array (2.18 km)"),
            DiscreteReflector(2690.0, 58.5, 26.0, "Inglewood Ridge Commercial Complex (2.69 km)"),
            DiscreteReflector(3240.0, 54.0, 22.0, "Mid-Hill Midrise Facade (3.24 km)"),
            DiscreteReflector(3910.0, 57.0, 28.0, "Ridge Crest Telecom Tower / Building (3.91 km)"),
            DiscreteReflector(4580.0, 53.5, 24.0, "Upper Hill Urban Cluster (4.58 km)"),
            DiscreteReflector(5450.0, 49.0, 20.0, "Far Urban Ridge Facade (5.45 km)"),
        ),
    ),
    "columbus_afb_tripod": SiteSpec(
        key="columbus_afb_tripod",
        name="Columbus AFB Tripod (SW of Runways 13/31, 2.5 m AGL, Look NE 45°)",
        short_label="Columbus AFB (2.5 m)",
        lat=33.6330,
        lon=-88.4520,
        radar_height_agl_m=2.5,
        look_az_deg=45.0,
        az_beamwidth_deg=9.0,
        surface_type="airfield",
        sigma0_ref_db=-24.0,  # Flat concrete/asphalt runways + short mowed grass
        canopy_height_m=1.5,
        clutter_onset_el_deg=3.0,
        default_elevations_deg=(8.0, 4.0, 2.5, 0.8),
        dem_export_filename="columbus_afb_tripod_los_r7km_z13.npz",
        description=(
            "2x2-tile Ku-band ground tripod (~2.5 m AGL) just SW of Columbus AFB (KCBM) "
            "parallel runways 13/31, facing NE (45 deg) perpendicular to the airstrips. "
            "Flat open tarmac (~61-65 m MSL, horizon 0.0 deg) stays clean until elevation "
            "steers below ~3 deg where hangars, ILS structures, and treeline saturate."
        ),
        discrete_reflectors=(
            DiscreteReflector(1680.0, 28.0, 8.0, "Runway 13R ILS Localizer / Shack (1.68 km)"),
            DiscreteReflector(2240.0, 34.0, 14.0, "Flightline Hangar Row (2.24 km)"),
            DiscreteReflector(2920.0, 27.0, 10.0, "Control Tower / Apron Lighting (2.92 km)"),
            DiscreteReflector(3850.0, 30.0, 16.0, "NE Perimeter Treeline & Substation (3.85 km)"),
            DiscreteReflector(5200.0, 26.0, 15.0, "Distant Forest Edge (5.20 km)"),
        ),
    ),
    "point_mugu_beach": SiteSpec(
        key="point_mugu_beach",
        name="Point Mugu Beach Tripod (Shoreline, 2.5 m AGL, Look SW 225°)",
        short_label="Point Mugu Beach (2.5 m)",
        lat=34.1045,
        lon=-119.1200,
        radar_height_agl_m=2.5,
        look_az_deg=225.0,
        az_beamwidth_deg=9.0,
        surface_type="ocean",
        sigma0_ref_db=-27.0,  # Ku-band sea state 2-3 at low grazing angle
        canopy_height_m=0.8,  # Ocean wave crest height
        clutter_onset_el_deg=3.0,
        default_elevations_deg=(8.0, 4.0, 2.5, 0.8),
        dem_export_filename="point_mugu_beach_los_r7km_z14.npz",
        description=(
            "2x2-tile Ku-band ground tripod (~2.5 m AGL) just on the beach at NBVC Point Mugu, "
            "facing SW (225 deg) out over the Pacific Ocean (horizon -0.07 deg). Clean open-water "
            "profile above ~3 deg; below ~3 deg, low-grazing sea clutter and near-shore surf/buoys "
            "brighten the zero-Doppler band and throw phase-noise haze."
        ),
        discrete_reflectors=(
            DiscreteReflector(1640.0, 25.0, 2.0, "Outer Surf Break / Whitecap Zone (1.64 km)", doppler_mps=-1.2),
            DiscreteReflector(2480.0, 31.5, 4.5, "Coastal Navigation / Range Buoy (2.48 km)", doppler_mps=-0.4),
            DiscreteReflector(3620.0, 27.5, 3.0, "Offshore Swell Crest / Vessel Wake (3.62 km)", doppler_mps=-0.9),
            DiscreteReflector(4450.0, 29.0, 5.0, "Sea-Range Instrumentation Float (4.45 km)", doppler_mps=-0.3),
        ),
    ),
}


@dataclass
class SiteDemProfile:
    """Cached 1D beam-averaged DEM/LOS profile for fast offline clutter generation."""

    spec: SiteSpec
    ranges_m: np.ndarray  # (N_prof,)
    terrain_elev_m: np.ndarray  # (N_prof,) bare-earth elevation MSL
    radar_abs_alt_m: float
    los_vis_frac: np.ndarray  # (N_prof,) fraction of azimuth beam with direct LOS [0..1]
    terrain_el_deg: np.ndarray  # (N_prof,) elevation angle from radar to terrain/canopy (deg)
    grazing_angle_deg: np.ndarray  # (N_prof,) local grazing angle psi (deg)
    horizon_angle_deg_360: np.ndarray  # (360,)
    dem_resolution_m: float


def _sample_bilinear(grid: np.ndarray, row_f: np.ndarray, col_f: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    r0 = np.clip(np.floor(row_f).astype(int), 0, h - 1)
    c0 = np.clip(np.floor(col_f).astype(int), 0, w - 1)
    r1 = np.clip(r0 + 1, 0, h - 1)
    c1 = np.clip(c0 + 1, 0, w - 1)
    dr = np.clip(row_f - r0, 0.0, 1.0)
    dc = np.clip(col_f - c0, 0.0, 1.0)
    return (
        grid[r0, c0] * (1.0 - dr) * (1.0 - dc)
        + grid[r0, c1] * (1.0 - dr) * dc
        + grid[r1, c0] * dr * (1.0 - dc)
        + grid[r1, c1] * dr * dc
    )


def extract_and_cache_site(spec: SiteSpec, force: bool = False) -> Path:
    """Extract beam-integrated DEM profile from terrain-radar NPZ export and cache in repo."""
    _SITE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _SITE_CACHE_DIR / f"{spec.key}.npz"
    if out_path.exists() and not force:
        return out_path

    src_path = _TERRAIN_EXPORTS_DIR / spec.dem_export_filename
    if not src_path.exists():
        raise FileNotFoundError(
            f"Missing terrain-radar export {src_path}. Run terrain-radar compute_ground_radar_los first."
        )

    raw = np.load(src_path, allow_pickle=True)
    elev = raw["elevation_m"].astype(np.float64)
    vis = raw["visible_mask"].astype(np.float64)
    horiz_360 = raw["horizon_angle_deg"].astype(np.float64)
    min_lon, min_lat, max_lon, max_lat = [float(x) for x in raw["bounds"]]
    h_px, w_px = elev.shape

    def latlon_to_rc(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        row = (max_lat - lat) / (max_lat - min_lat) * (h_px - 1)
        col = (lon - min_lon) / (max_lon - min_lon) * (w_px - 1)
        return row, col

    # Exact radar ground elevation
    r0, c0 = latlon_to_rc(np.array([spec.lat]), np.array([spec.lon]))
    radar_ground_m = float(_sample_bilinear(elev, r0, c0)[0])
    radar_abs_m = radar_ground_m + spec.radar_height_agl_m

    # Polar integration across 2x2-tile azimuth beamwidth (+/- az_bw/2)
    ranges_m = np.linspace(50.0, 7450.0, 741, dtype=np.float64)  # 10 m grid
    az_offsets = np.linspace(-0.5 * spec.az_beamwidth_deg, 0.5 * spec.az_beamwidth_deg, 19)
    # Cosine-squared azimuth beam weighting
    az_weights = np.cos(np.deg2rad(az_offsets / (0.5 * spec.az_beamwidth_deg) * 60.0)) ** 2
    az_weights /= np.sum(az_weights)

    cos_lat = np.cos(np.deg2rad(spec.lat))
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * cos_lat

    elev_accum = np.zeros_like(ranges_m)
    vis_accum = np.zeros_like(ranges_m)
    graz_accum = np.zeros_like(ranges_m)
    ang_accum = np.zeros_like(ranges_m)

    dr_m = float(ranges_m[1] - ranges_m[0])
    earth_drop = (ranges_m ** 2) / (2.0 * R_EFF_M)

    for w_az, daz in zip(az_weights, az_offsets):
        az_rad = np.deg2rad(spec.look_az_deg + daz)
        north_m = ranges_m * np.cos(az_rad)
        east_m = ranges_m * np.sin(az_rad)
        lats = spec.lat + north_m / m_per_deg_lat
        lons = spec.lon + east_m / m_per_deg_lon
        rr, cc = latlon_to_rc(lats, lons)

        h_ray = _sample_bilinear(elev, rr, cc)
        # Ocean cleanup: clamp small negative bathy noise on ocean site to 0 m MSL
        if spec.surface_type == "ocean":
            h_ray = np.maximum(h_ray, 0.0)
        v_ray = _sample_bilinear(vis, rr, cc)

        # Ray-traced elevation angle to clutter surface (including effective canopy height)
        eff_clut_h = h_ray + (spec.canopy_height_m if spec.surface_type != "ocean" else 0.0)
        dh = eff_clut_h - radar_abs_m - earth_drop
        el_ray_rad = np.arctan2(dh, ranges_m)

        # Self-consistent LOS check along the ray with 4/3 Earth curvature (accounts for canopy)
        el_bare_rad = np.arctan2(h_ray - radar_abs_m - earth_drop, ranges_m)
        running_max = np.maximum.accumulate(el_bare_rad)
        # Cell is illuminated if within 0.05 deg of running max or bare DEM says visible
        los_ray = np.maximum(v_ray, (el_bare_rad >= running_max - np.deg2rad(0.05)).astype(np.float64))

        # Local terrain slope -> true grazing angle psi = slope - depression_angle
        dh_dr = np.gradient(h_ray, dr_m)
        slope_rad = np.arctan(dh_dr)
        # Depression angle = -el_bare_rad; grazing angle = slope + depression (clamped > 0.02 deg if visible)
        psi_rad = np.maximum(slope_rad - el_bare_rad, np.deg2rad(0.02))

        elev_accum += w_az * h_ray
        vis_accum += w_az * los_ray
        ang_accum += w_az * np.rad2deg(el_ray_rad)
        graz_accum += w_az * np.rad2deg(psi_rad)

    dem_res_m = (max_lat - min_lat) * m_per_deg_lat / max(1, h_px - 1)
    np.savez_compressed(
        out_path,
        ranges_m=ranges_m.astype(np.float32),
        terrain_elev_m=elev_accum.astype(np.float32),
        radar_abs_alt_m=np.float32(radar_abs_m),
        los_vis_frac=np.clip(vis_accum, 0.0, 1.0).astype(np.float32),
        terrain_el_deg=ang_accum.astype(np.float32),
        grazing_angle_deg=graz_accum.astype(np.float32),
        horizon_angle_deg_360=horiz_360.astype(np.float32),
        dem_resolution_m=np.float32(dem_res_m),
    )
    return out_path


def load_site_profile(site_key: str) -> SiteDemProfile:
    """Load cached real-DEM site profile (extracting from terrain-radar export if needed)."""
    if site_key not in SITE_SPECS:
        raise KeyError(f"Unknown site '{site_key}'. Choose from: {list(SITE_SPECS)}")
    spec = SITE_SPECS[site_key]
    cache_path = extract_and_cache_site(spec, force=False)
    d = np.load(cache_path)
    return SiteDemProfile(
        spec=spec,
        ranges_m=d["ranges_m"].astype(np.float64),
        terrain_elev_m=d["terrain_elev_m"].astype(np.float64),
        radar_abs_alt_m=float(d["radar_abs_alt_m"]),
        los_vis_frac=d["los_vis_frac"].astype(np.float64),
        terrain_el_deg=d["terrain_el_deg"].astype(np.float64),
        grazing_angle_deg=d["grazing_angle_deg"].astype(np.float64),
        horizon_angle_deg_360=d["horizon_angle_deg_360"].astype(np.float64),
        dem_resolution_m=float(d["dem_resolution_m"]),
    )


def build_all_site_caches(force: bool = True) -> dict[str, dict[str, Any]]:
    """Build and summarize all 3 real deployment site DEM caches."""
    summary: dict[str, dict[str, Any]] = {}
    for key, spec in SITE_SPECS.items():
        path = extract_and_cache_site(spec, force=force)
        prof = load_site_profile(key)
        in_win = (prof.ranges_m >= 1500.0) & (prof.ranges_m <= 5000.0)
        summary[key] = {
            "cache_path": str(path.relative_to(_REPO_ROOT)),
            "dem_resolution_m": round(prof.dem_resolution_m, 2),
            "radar_abs_alt_m": round(prof.radar_abs_alt_m, 2),
            "terrain_min_m": round(float(np.min(prof.terrain_elev_m[in_win])), 2),
            "terrain_max_m": round(float(np.max(prof.terrain_elev_m[in_win])), 2),
            "los_mean_pct_1p5_5km": round(float(np.mean(prof.los_vis_frac[in_win]) * 100.0), 1),
            "grazing_median_deg": round(float(np.median(prof.grazing_angle_deg[in_win])), 2),
            "look_horizon_deg": round(float(prof.horizon_angle_deg_360[int(round(spec.look_az_deg)) % 360]), 2),
        }
    return summary


if __name__ == "__main__":
    import json

    print(json.dumps(build_all_site_caches(force=True), indent=2))
