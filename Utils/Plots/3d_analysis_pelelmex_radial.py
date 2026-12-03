import os
import numpy as np
import matplotlib.pyplot as plt
import yt

base_dir = "../../Exec/Production/3D_Microwave"
z_slice_center = [0.217, 0.287, 0.347, 0.357, 0.397]
x_center, y_center, r_min, r_max, n_r_points, r_power, dz_half = 0.0, 0.0, 0.0, 0.0205, 20, 1.4, 2e-3

cfd_plots_config = {
    "extsource_rhoh": {"log_scale": False, "fix_scale": False},
    "x_velocity": {"log_scale": False, "fix_scale": True},
    "y_velocity": {"log_scale": False, "fix_scale": False},
    "z_velocity": {"log_scale": False, "fix_scale": False},
    "radial_velocity": {"log_scale": False, "fix_scale": False},
    "azimuthal_velocity": {"log_scale": False, "fix_scale": False},
    "mag_vel": {"log_scale": False, "fix_scale": False},
    "temp": {"log_scale": False, "fix_scale": False},
}

harps_plots_config = {
    "electron_temp": {"log_scale": False, "fix_scale": False},
    "E_field": {"log_scale": False, "fix_scale": False},
    "E_over_N": {"log_scale": False, "fix_scale": False},
    "electron_dens": {"log_scale": False, "fix_scale": False},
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

def get_radial_edges():
    # Power-law edges widen inner bins near r = 0 to avoid empty bins on Cartesian grids
    return r_min + (r_max - r_min) * (np.linspace(0.0, 1.0, n_r_points + 1) ** r_power)

def get_slab_values(slab, quantity):
    if quantity in ("radial_velocity", "azimuthal_velocity"):
        dx, dy = slab[("index", "x")].to_value("m") - x_center, slab[("index", "y")].to_value("m") - y_center
        r = np.hypot(dx, dy)
        ux, uy = slab[resolve_field(slab.ds, "x_velocity")].v, slab[resolve_field(slab.ds, "y_velocity")].v
        cos_t, sin_t = np.divide(dx, r, out=np.zeros_like(dx), where=r > 0), np.divide(dy, r, out=np.zeros_like(dy), where=r > 0)
        return ux * cos_t + uy * sin_t if quantity == "radial_velocity" else ux * sin_t - uy * cos_t
    return slab[resolve_field(slab.ds, quantity)].v

def extract_radial_profile(ds, quantity, z_c, edges):
    slab = ds.box([x_center - r_max, y_center - r_max, z_c - dz_half], [x_center + r_max, y_center + r_max, z_c + dz_half])
    r = np.hypot(slab[("index", "x")].to_value("m") - x_center, slab[("index", "y")].to_value("m") - y_center)
    vals, weights = get_slab_values(slab, quantity), slab[("index", "cell_volume")].v
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    w_sum, _ = np.histogram(r, bins=edges, weights=weights)
    vw_sum, _ = np.histogram(r, bins=edges, weights=vals * weights)
    return r_centers, np.divide(vw_sum, w_sum, out=np.full_like(vw_sum, np.nan, dtype=float), where=w_sum > 0)

def generate_radial_profile_plots(plt_folders, config, prefix="3d_r"):
    if not plt_folders: print(f"[{prefix}] Error: No plotfiles found."); return
    sample_ds = yt.load(plt_folders[0], units_override={"length_unit": (1.0, "m")})
    available_names = [f[1] for f in sample_ds.field_list] + [f[1] for f in sample_ds.derived_field_list] + ["radial_velocity", "azimuthal_velocity"]
    os.makedirs("analysis_outputs", exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "mathtext.fontset": "stix"})
    edges = get_radial_edges()
    for quantity, settings in config.items():
        if quantity not in available_names: continue
        print(f"[{prefix}] Processing {quantity} across {len(plt_folders)} frames and {len(z_slice_center)} z-slices...")
        fig, ax = plt.subplots(figsize=(6.5, 5))
        r_grid = None
        for z_c in z_slice_center:
            slice_arrays = []
            for folder in plt_folders:
                ds = yt.load(folder, units_override={"length_unit": (1.0, "m")})
                rg, vals = extract_radial_profile(ds, quantity, z_c, edges)
                r_grid, _ = rg, slice_arrays.append(vals)
            ax.plot(r_grid * 1e3, np.nanmean(np.stack(slice_arrays), axis=0), linewidth=2.2, label=f"$z = {z_c * 1e3:.0f}\\ \\mathrm{{mm}}$")
        ax.set_xlabel(r"$r\ [\mathrm{mm}]$", fontsize=14, labelpad=6)
        ax.set_ylabel(ylabel_labels.get(quantity, quantity), fontsize=14, labelpad=6)
        if settings["log_scale"]: ax.set_yscale("log")
        ax.minorticks_on()
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.tick_params(axis="both", labelsize=12, direction="in", which="both", top=True, right=True)
        ax.legend(frameon=True, fontsize=10)
        fig.tight_layout()
        out_name = f"analysis_outputs/{prefix}_{quantity}_radial.pdf"
        fig.savefig(out_name, bbox_inches="tight")
        fig.savefig(out_name.replace(".pdf", ".png"), dpi=600, bbox_inches="tight")
        print(f"[{prefix}] Saved: {out_name}")
        plt.close(fig)

if __name__ == "__main__":
    cfd_folders = get_plt_folders(base_dir, "outdir/plt_3D_N2_10slm_20mm_", 16000, 500, 1)
    harps_folders = get_plt_folders(base_dir, "outdir/plt_3D_N2_5slm_nouse", 21500, 500, 10)
    if cfd_folders: generate_radial_profile_plots(cfd_folders, cfd_plots_config, prefix="cfd_r")
    if harps_folders: generate_radial_profile_plots(harps_folders, harps_plots_config, prefix="harps_r")