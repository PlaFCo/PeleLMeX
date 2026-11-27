import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import yt

dir_3d = "../../Exec/Production/3D_Microwave/outdir/"
dir_2d = "../../Exec/Production/2DSwirlCase/outdir/"
x_probe, y_probe = 0.0, 0.0
x_center, y_center, r_min, r_max, n_r_points, r_power, dz_half = 0.0, 0.0, 0.0, 0.0135, 20, 1.4, 1e-3
z_min, z_max, n_z_points, dx_half, dy_half = 0.05, 0.40, 256, 5e-4, 5e-4
z_flip_offset = 0.420
slice_pairs = [
    (0.023, 0.397, r"$z_{\mathrm{in}} - 4\ \mathrm{cm}$"),
    (0.063, 0.357, r"$z_{\mathrm{in}}$"),
    (0.073, 0.347, r"$z_{\mathrm{in}} + 1\ \mathrm{cm}$"),
    (0.137, 0.287, r"$z_{\mathrm{in}} + 7\ \mathrm{cm}$"),
    (0.207, 0.217, r"$z_{\mathrm{in}} + 14\ \mathrm{cm}$"),
]
conditions = [{"label": "10 slm",
                    "prefix_3d": "plt_3D_N2_10slm_", "base_step_3d": 45000, "step_size_3d": 500, "n_3d": 10,
                    "prefix_2d": "plt_N2_10slm_600W_noharps_", "base_step_2d": 22000, "step_size_2d": 500, "n_2d": 5},
]

plots_config = {
    "extsource_rhoh": {"log_scale": False},
    "x_velocity": {"log_scale": False},
    "y_velocity": {"log_scale": False},
    "z_velocity": {"log_scale": False},
    "radial_velocity": {"log_scale": False},
    "azimuthal_velocity": {"log_scale": False},
    "temp": {"log_scale": False},
}
ylabel_labels = {
    "temp": r"$T_g\ [\mathrm{K}]$",
    "azimuthal_velocity": r"$u_\theta\ [\mathrm{m/s}]$",
    "y_velocity": r"$u_z\ [\mathrm{m/s}]$",
    "x_velocity": r"$u_r\ [\mathrm{m/s}]$",
    "radial_velocity": r"$u_r\ [\mathrm{m/s}]$",
    "z_velocity": r"$u_z\ [\mathrm{m/s}]$",
    "extsource_rhoh": r"$p_\mathrm{abs}\ [\mathrm{W/m^3}]$",
}

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import yt

dir_3d = "../../Exec/Production/3D_Microwave/outdir/"
dir_2d = "../../Exec/Production/2DSwirlCase/outdir/"
x_probe, y_probe = 0.0, 0.0
x_center, y_center, r_min, r_max, n_r_points, r_power, dz_half = 0.0, 0.0, 0.0, 0.0135, 20, 1.4, 1e-3
z_min, z_max, n_z_points, dx_half, dy_half = 0.05, 0.40, 256, 5e-4, 5e-4
z_flip_offset = 0.420
slice_pairs = [
    (0.023, 0.397, r"$z_{\mathrm{in}} - 4\ \mathrm{cm}$"),
    (0.063, 0.357, r"$z_{\mathrm{in}}$"),
    (0.073, 0.347, r"$z_{\mathrm{in}} + 1\ \mathrm{cm}$"),
    (0.137, 0.287, r"$z_{\mathrm{in}} + 7\ \mathrm{cm}$"),
    (0.207, 0.217, r"$z_{\mathrm{in}} + 14\ \mathrm{cm}$"),
]
conditions = [
    {"label": "10 slm", "prefix_3d": "plt_3D_N2_10slm_", "base_step_3d": 45000, "step_size_3d": 500, "n_3d": 10, "prefix_2d": "plt_N2_10slm_600W_noharps_", "base_step_2d": 22000, "step_size_2d": 500, "n_2d": 5},
]
plots_config = {
    "extsource_rhoh": {"log_scale": False},
    "x_velocity": {"log_scale": False},
    "y_velocity": {"log_scale": False},
    "z_velocity": {"log_scale": False},
    "radial_velocity": {"log_scale": False},
    "azimuthal_velocity": {"log_scale": False},
    "temp": {"log_scale": False},
}
ylabel_labels = {
    "temp": r"$T_g\ [\mathrm{K}]$",
    "azimuthal_velocity": r"$u_\theta\ [\mathrm{m/s}]$",
    "y_velocity": r"$u_z\ [\mathrm{m/s}]$",
    "x_velocity": r"$u_r\ [\mathrm{m/s}]$",
    "radial_velocity": r"$u_r\ [\mathrm{m/s}]$",
    "z_velocity": r"$u_z\ [\mathrm{m/s}]$",
    "extsource_rhoh": r"$p_\mathrm{abs}\ [\mathrm{W/m^3}]$",
}

def get_plt_folders(base_dir, prefix, base_step, step_size, n_folders):
    return [os.path.join(base_dir, f"{prefix}{base_step - i * step_size:05d}") for i in range(n_folders) if os.path.exists(os.path.join(base_dir, f"{prefix}{base_step - i * step_size:05d}"))]

def resolve_field(ds, field):
    if ("boxlib", field) in ds.field_list: return ("boxlib", field)
    for f in ds.field_list + ds.derived_field_list:
        if f[1] == field: return f
    return field

def _ang_velocity(field, data):
    r_safe = np.maximum(data["index", "r"], data.ds.quan(1e-12, "m"))
    return 1e-4 * data["AngMom"] / (data["density"] * r_safe)

def register_2d_fields(ds):
    if ("gas", "AngMom") in ds.derived_field_list or ("boxlib", "AngMom") in ds.field_list:
        ds.add_field(name=("gas", "ang_velocity"), function=_ang_velocity, sampling_type="cell", units="cm**2/g", force_override=True)

def load_datasets(folders, is_2d=False):
    dss = []
    for path in folders:
        ds = yt.load(path, units_override={"length_unit": (1.0, "m")})
        if is_2d: register_2d_fields(ds)
        dss.append(ds)
    return dss

def get_radial_edges():
    return r_min + (r_max - r_min) * (np.linspace(0.0, 1.0, n_r_points + 1) ** r_power)

def get_2d_axes(ds):
    ax_order = tuple(ds.coordinates.axis_order)
    return ("x" if "x" in ax_order else "r"), ("y" if "y" in ax_order else "z")

def map_2d_quantity(quantity):
    if quantity in ("y_velocity", "z_velocity"): return "z_velocity"
    if quantity in ("x_velocity", "radial_velocity"): return "radial_velocity"
    return quantity

def candidate_2d_fields(quantity):
    mapped = map_2d_quantity(quantity)
    if mapped == "z_velocity": return ("z_velocity", "y_velocity")
    if mapped == "radial_velocity": return ("radial_velocity", "x_velocity", "r_velocity")
    if mapped == "azimuthal_velocity": return ("ang_velocity", "azimuthal_velocity", "theta_velocity", "AngMom")
    return (mapped,)

def has_2d_quantity(ds, quantity):
    avail = {f[1] for f in ds.field_list + ds.derived_field_list}
    return any(name in avail for name in candidate_2d_fields(quantity))

def get_2d_values(data_obj, ds, quantity, mask=None):
    avail = {f[1] for f in ds.field_list + ds.derived_field_list}
    chosen = next((name for name in candidate_2d_fields(quantity) if name in avail), None)
    if chosen == "AngMom":
        r_arr = np.maximum(np.abs(data_obj[("index", get_2d_axes(ds)[0])].to_value("m")), 1e-12)
        arr = 1e-4 * data_obj[resolve_field(ds, "AngMom")].v / (data_obj[resolve_field(ds, "density")].v * r_arr)
    elif chosen is not None:
        arr = data_obj[resolve_field(ds, chosen)].v
    else:
        return np.array([], dtype=float)
    return arr[mask] if mask is not None else arr

def get_3d_values(slab, quantity, xc, yc):
    if quantity in ("radial_velocity", "azimuthal_velocity"):
        dx, dy = slab[("index", "x")].to_value("m") - xc, slab[("index", "y")].to_value("m") - yc
        r = np.hypot(dx, dy)
        ux, uy = slab[resolve_field(slab.ds, "x_velocity")].v, slab[resolve_field(slab.ds, "y_velocity")].v
        cos_t, sin_t = np.divide(dx, r, out=np.zeros_like(dx), where=r > 0), np.divide(dy, r, out=np.zeros_like(dy), where=r > 0)
        return ux * cos_t + uy * sin_t if quantity == "radial_velocity" else ux * sin_t - uy * cos_t
    vals = slab[resolve_field(slab.ds, quantity)].v
    # Negate 3D z_velocity because the 3D z axis is flipped relative to 2D
    return -vals if quantity in ("z_velocity", "y_velocity") else vals

def extract_3d_radial_slice(ds, quantity, z_c, edges):
    slab = ds.box([x_center - r_max, y_center - r_max, z_c - dz_half], [x_center + r_max, y_center + r_max, z_c + dz_half])
    r = np.hypot(slab[("index", "x")].to_value("m") - x_center, slab[("index", "y")].to_value("m") - y_center)
    vals, weights = get_3d_values(slab, quantity, x_center, y_center), slab[("index", "cell_volume")].v
    w_sum, _ = np.histogram(r, bins=edges, weights=weights)
    vw_sum, _ = np.histogram(r, bins=edges, weights=vals * weights)
    return 0.5 * (edges[:-1] + edges[1:]), np.divide(vw_sum, w_sum, out=np.full_like(vw_sum, np.nan, dtype=float), where=w_sum > 0)

def extract_2d_radial_slice(ds, quantity, z_2d, edges):
    r_axis, z_axis = get_2d_axes(ds)
    ad = ds.all_data()
    z_arr, r_arr = ad[("index", z_axis)].to_value("m"), np.abs(ad[("index", r_axis)].to_value("m"))
    dz_eff = max(dz_half, float(np.median(ad[("index", f"d{z_axis}")].to_value("m"))) * 0.5)
    mask = np.abs(z_arr - z_2d) <= dz_eff
    vals, weights = get_2d_values(ad, ds, quantity, mask), ad[("index", "cell_volume")].v[mask]
    w_sum, _ = np.histogram(r_arr[mask], bins=edges, weights=weights)
    vw_sum, _ = np.histogram(r_arr[mask], bins=edges, weights=vals * weights)
    return 0.5 * (edges[:-1] + edges[1:]), np.divide(vw_sum, w_sum, out=np.full_like(vw_sum, np.nan, dtype=float), where=w_sum > 0)

def extract_3d_axial_profile(ds, quantity, z_edges):
    slab = ds.box([x_probe - dx_half, y_probe - dy_half, z_min], [x_probe + dx_half, y_probe + dy_half, z_max])
    z_mapped = z_flip_offset - slab[("index", "z")].to_value("m")
    vals, weights = get_3d_values(slab, quantity, x_probe, y_probe), slab[("index", "cell_volume")].v
    w_sum, _ = np.histogram(z_mapped, bins=z_edges, weights=weights)
    vw_sum, _ = np.histogram(z_mapped, bins=z_edges, weights=vals * weights)
    return 0.5 * (z_edges[:-1] + z_edges[1:]), np.divide(vw_sum, w_sum, out=np.full_like(vw_sum, np.nan, dtype=float), where=w_sum > 0)

def extract_2d_axial_profile(ds, quantity, z_edges):
    r_axis, z_axis = get_2d_axes(ds)
    r_probe = np.hypot(x_probe, y_probe)
    ad = ds.all_data()
    r_arr, z_arr = np.abs(ad[("index", r_axis)].to_value("m")), ad[("index", z_axis)].to_value("m")
    r_eff = max(dx_half, dy_half, float(np.median(ad[("index", f"d{r_axis}")].to_value("m"))) * 0.5)
    mask = np.abs(r_arr - r_probe) <= r_eff
    vals, weights = get_2d_values(ad, ds, quantity, mask), ad[("index", "cell_volume")].v[mask]
    w_sum, _ = np.histogram(z_arr[mask], bins=z_edges, weights=weights)
    vw_sum, _ = np.histogram(z_arr[mask], bins=z_edges, weights=vals * weights)
    return 0.5 * (z_edges[:-1] + z_edges[1:]), np.divide(vw_sum, w_sum, out=np.full_like(vw_sum, np.nan, dtype=float), where=w_sum > 0)

def average_over_datasets(dss, fn):
    arrays = [fn(ds)[1] for ds in dss]
    return fn(dss[0])[0], np.nanmean(np.stack(arrays), axis=0)

def style_axis(ax, xlabel, ylabel, log_scale, handles=None):
    ax.set_xlabel(xlabel, fontsize=14, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=14, labelpad=6)
    if log_scale: ax.set_yscale("log")
    ax.minorticks_on()
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.tick_params(axis="both", labelsize=12, direction="in", which="both", top=True, right=True)
    if handles: ax.legend(handles=handles, frameon=True, fontsize=9)

def plot_radial_comparison(dss_2d, dss_3d, config, out_prefix="radial_2d_3d"):
    has_2d, has_3d = bool(dss_2d), bool(dss_3d)
    avail_3d = {f[1] for f in dss_3d[0].field_list + dss_3d[0].derived_field_list} | {"radial_velocity", "azimuthal_velocity"} if has_3d else set()
    edges = get_radial_edges()
    for quantity, settings in config.items():
        ok_2d = has_2d and has_2d_quantity(dss_2d[0], quantity)
        ok_3d = has_3d and quantity in avail_3d
        if not ok_2d and not ok_3d: continue
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        color_handles = []
        for idx, (z_2d, z_3d, leg_label) in enumerate(slice_pairs):
            color = f"C{idx}"
            color_handles.append(Line2D([0], [0], color=color, lw=2.2, linestyle="-", label=leg_label))
            if ok_2d:
                rg, v2 = average_over_datasets(dss_2d, lambda d, z=z_2d: extract_2d_radial_slice(d, quantity, z, edges))
                ax.plot(rg * 1e3, v2, linestyle="-", linewidth=2.2, color=color)
            if ok_3d:
                rg, v3 = average_over_datasets(dss_3d, lambda d, z=z_3d: extract_3d_radial_slice(d, quantity, z, edges))
                ax.plot(rg * 1e3, v3, linestyle="--", linewidth=2.2, color=color)
        style_handles = []
        if ok_2d: style_handles.append(Line2D([0], [0], color="0.25", lw=2.2, linestyle="-", label="2D"))
        if ok_3d: style_handles.append(Line2D([0], [0], color="0.25", lw=2.2, linestyle="--", label="3D"))
        style_axis(ax, r"$r\ [\mathrm{mm}]$", ylabel_labels.get(quantity, quantity), settings.get("log_scale", False), handles=color_handles + style_handles)
        fig.tight_layout()
        fig.savefig(f"analysis_outputs/{out_prefix}_{quantity}.png", dpi=600, bbox_inches="tight")
        plt.close(fig)

def plot_axial_comparison(cond_data, config, out_prefix="axial_2d_3d"):
    z_edges = np.linspace(z_min, z_max, n_z_points + 1)
    for quantity, settings in config.items():
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        plotted = 0
        for idx, item in enumerate(cond_data):
            color = f"C{idx}" if len(cond_data) > 1 else "C0"
            if item["dss_2d"] and has_2d_quantity(item["dss_2d"][0], quantity):
                zg, v2 = average_over_datasets(item["dss_2d"], lambda d: extract_2d_axial_profile(d, quantity, z_edges))
                ax.plot(zg * 1e3, v2, linestyle="-", linewidth=2.2, color=color, label=f"{item['label']} (2D)" if len(cond_data) > 1 else "2D")
                plotted += 1
            avail_3d = {f[1] for f in item["dss_3d"][0].field_list + item["dss_3d"][0].derived_field_list} | {"radial_velocity", "azimuthal_velocity"} if item["dss_3d"] else set()
            if item["dss_3d"] and quantity in avail_3d:
                zg, v3 = average_over_datasets(item["dss_3d"], lambda d: extract_3d_axial_profile(d, quantity, z_edges))
                ax.plot(zg * 1e3, v3, linestyle="--", linewidth=2.2, color=color, label=f"{item['label']} (3D)" if len(cond_data) > 1 else "3D")
                plotted += 1
        if plotted == 0:
            plt.close(fig)
            continue
        handles = ax.get_legend_handles_labels()[0] if plotted > 1 else None
        style_axis(ax, r"$z\ [\mathrm{mm}]$", ylabel_labels.get(quantity, quantity), settings.get("log_scale", False), handles=handles)
        fig.tight_layout()
        fig.savefig(f"analysis_outputs/{out_prefix}_{quantity}.png", dpi=600, bbox_inches="tight")
        plt.close(fig)

if __name__ == "__main__":
    os.makedirs("analysis_outputs", exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "mathtext.fontset": "stix"})
    cond_data = []
    for c in conditions:
        f3 = get_plt_folders(dir_3d, c["prefix_3d"], c["base_step_3d"], c["step_size_3d"], c["n_3d"])
        f2 = get_plt_folders(dir_2d, c["prefix_2d"], c["base_step_2d"], c["step_size_2d"], c["n_2d"])
        cond_data.append({"label": c["label"], "dss_3d": load_datasets(f3, is_2d=False), "dss_2d": load_datasets(f2, is_2d=True)})
    plot_radial_comparison(cond_data[0]["dss_2d"], cond_data[0]["dss_3d"], plots_config)
    plot_axial_comparison(cond_data, plots_config)