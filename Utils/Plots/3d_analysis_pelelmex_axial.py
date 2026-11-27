import os
import numpy as np
import matplotlib.pyplot as plt
import yt

base_dir = "../../Exec/Production/3D_Microwave"
x_probe, y_probe = 0.000, 0.0125
z_min, z_max, n_z_points = 0.05, 0.40, 256
dx_half, dy_half = 5e-4, 5e-4

cfd_conditions = [
    {"label": "20 slm", "prefix": "outdir/plt_3D_N2_20slm_", "base_step": 55000, "step_size": 500, "n_folders": 10},
    {"label": "10 slm", "prefix": "outdir/plt_3D_N2_10slm_", "base_step": 45000, "step_size": 500, "n_folders": 10},
    {"label": "5 slm", "prefix": "outdir/plt_3D_N2_5slm_", "base_step": 21500, "step_size": 500, "n_folders": 10},
]

cfd_plots_config = {
    "extsource_rhoh": {"log_scale": False, "fix_scale": False},
    "x_velocity": {"log_scale": False, "fix_scale": True},
    "y_velocity": {"log_scale": False, "fix_scale": False},
    "z_velocity": {"log_scale": False, "fix_scale": False},
    "radial_velocity": {"log_scale": False, "fix_scale": False},
    "azimuthal_velocity": {"log_scale": False, "fix_scale": False},
    "mag_vel": {"log_scale": False, "fix_scale": False},
    "temp": {"log_scale": False, "fix_scale": False},
    "X(N)": {"log_scale": False, "fix_scale": False},
}

ylabel_labels = {
    "temp": r"$T_g\ [\mathrm{K}]$",
    "ang_velocity": r"$u_\theta\ [\mathrm{m/s}]$",
    "azimuthal_velocity": r"$u_\theta\ [\mathrm{m/s}]$",
    "y_velocity": r"$u_y\ [\mathrm{m/s}]$",
    "x_velocity": r"$u_x\ [\mathrm{m/s}]$",
    "radial_velocity": r"$u_r\ [\mathrm{m/s}]$",
    "z_velocity": r"$u_z\ [\mathrm{m/s}]$",
    "mag_vel": r"$|\mathbf{u}|\ [\mathrm{m/s}]$",
    "X(N)": r"$X(N)$",
    "AngMom": r"$l_z\ [\mathrm{kg\ m^2/s}]$",
    "extsource_rhoh": r"$p_\mathrm{abs}\ [\mathrm{W/m^3}]$",
    "extsource_rhoh_W_cm3": r"$p_\mathrm{abs}\ [\mathrm{W/cm^3}]$",
    "electron_temp": r"$T_e\ [\mathrm{K}]$",
    "E_field": r"$|\mathbf{E}|\ [\mathrm{V/m}]$",
    "E_over_N": r"$E/N\ [\mathrm{Td}]$",
    "electron_dens": r"$n_e\ [\mathrm{m^{-3}}]$",
}

def get_plt_folders(base_dir, prefix, base_step, step_size, n_folders):
    folders = []
    for i in range(n_folders):
        path = os.path.join(base_dir, f"{prefix}{base_step - i * step_size:05d}")
        if os.path.exists(path): folders.append(path)
    return folders

def resolve_field(ds, field):
    if ("boxlib", field) in ds.field_list: return ("boxlib", field)
    for f in ds.field_list + ds.derived_field_list:
        if f[1] == field: return f
    return field

def get_slab_values(slab, quantity):
    if quantity in ("radial_velocity", "azimuthal_velocity"):
        dx, dy = slab[("index", "x")].to_value("m") - x_probe, slab[("index", "y")].to_value("m") - y_probe
        r = np.hypot(dx, dy)
        ux, uy = slab[resolve_field(slab.ds, "x_velocity")].v, slab[resolve_field(slab.ds, "y_velocity")].v
        cos_t, sin_t = np.divide(dx, r, out=np.zeros_like(dx), where=r > 0), np.divide(dy, r, out=np.zeros_like(dy), where=r > 0)
        return ux * cos_t + uy * sin_t if quantity == "radial_velocity" else ux * sin_t - uy * cos_t
    return slab[resolve_field(slab.ds, quantity)].v

def extract_axial_profile(ds, quantity, z_edges):
    slab = ds.box([x_probe - dx_half, y_probe - dy_half, z_min], [x_probe + dx_half, y_probe + dy_half, z_max])
    z, vals, weights = slab[("index", "z")].to_value("m"), get_slab_values(slab, quantity), slab[("index", "cell_volume")].v
    z_centers = 0.5 * (z_edges[:-1] + z_edges[1:])
    w_sum, _ = np.histogram(z, bins=z_edges, weights=weights)
    vw_sum, _ = np.histogram(z, bins=z_edges, weights=vals * weights)
    return z_centers, np.divide(vw_sum, w_sum, out=np.full_like(vw_sum, np.nan, dtype=float), where=w_sum > 0)

def average_condition_profile(folders, quantity, z_edges):
    frame_arrays, z_grid = [], None
    for folder in folders:
        ds = yt.load(folder, units_override={"length_unit": (1.0, "m")})
        zg, vals = extract_axial_profile(ds, quantity, z_edges)
        z_grid, _ = zg, frame_arrays.append(vals)
    return z_grid, np.nanmean(np.stack(frame_arrays), axis=0)

def generate_axial_profile_plots(conditions, config, prefix="3d_z"):
    resolved = [(cond["label"], get_plt_folders(base_dir, cond["prefix"], cond["base_step"], cond["step_size"], cond["n_folders"])) for cond in conditions]
    active = [(label, folders) for label, folders in resolved if folders]
    if not active: print(f"[{prefix}] Error: No plotfiles found."); return
    sample_ds = yt.load(active[0][1][0], units_override={"length_unit": (1.0, "m")})
    available_names = [f[1] for f in sample_ds.field_list] + [f[1] for f in sample_ds.derived_field_list] + ["radial_velocity", "azimuthal_velocity"]
    os.makedirs("analysis_outputs", exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "mathtext.fontset": "stix"})
    z_edges = np.linspace(z_min, z_max, n_z_points + 1)
    for quantity, settings in config.items():
        if quantity not in available_names: continue
        print(f"[{prefix}] Processing {quantity} across {len(active)} condition(s)...")
        fig, ax = plt.subplots(figsize=(6.5, 5))
        for label, folders in active:
            z_grid, mean_vals = average_condition_profile(folders, quantity, z_edges)
            ax.plot(z_grid * 1e3, mean_vals, linewidth=2.2, label=label)
        ax.set_xlabel(r"$z\ [\mathrm{mm}]$", fontsize=14, labelpad=6)
        ax.set_ylabel(ylabel_labels.get(quantity, quantity), fontsize=14, labelpad=6)
        if settings["log_scale"]: ax.set_yscale("log")
        ax.minorticks_on()
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.tick_params(axis="both", labelsize=12, direction="in", which="both", top=True, right=True)
        if len(active) > 1: ax.legend(frameon=True, fontsize=10)
        fig.tight_layout()
        out_name = f"analysis_outputs/{prefix}_{quantity}_axial.pdf"
        fig.savefig(out_name, bbox_inches="tight")
        fig.savefig(out_name.replace(".pdf", ".png"), dpi=600, bbox_inches="tight")
        print(f"[{prefix}] Saved: {out_name}")
        plt.close(fig)

if __name__ == "__main__":
    generate_axial_profile_plots(cfd_conditions, cfd_plots_config, prefix="cfd_z")