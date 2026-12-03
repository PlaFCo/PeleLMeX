import os
import numpy as np
import matplotlib.pyplot as plt
import yt

base_dir = "../../Exec/Production/3D_Microwave"
z_min, z_max, n_z_points, r_tube = 0.05, 0.40, 100, 0.0135
p_atm, p_std, t_std, m3s_to_slm = 101325.0, 101325.0, 273.15, 60000.0

cfd_conditions = [
    {"label": "10 slm", "prefix": "outdir/plt_3D_N2_10slm_power2D_", "base_step": 94500, "step_size": 500, "n_folders": 5},
]


def get_plt_folders(base_dir, prefix, base_step, step_size, n_folders):
    return [os.path.join(base_dir, f"{prefix}{base_step - i * step_size:05d}") for i in range(n_folders) if os.path.exists(os.path.join(base_dir, f"{prefix}{base_step - i * step_size:05d}"))]

def resolve_field(ds, field):
    if ("boxlib", field) in ds.field_list: return ("boxlib", field)
    for f in ds.field_list + ds.derived_field_list:
        if f[1] == field: return f
    return field

def extract_axial_slm_flow(ds, z_edges):
    lvl = ds.index.max_level
    dims = ds.domain_dimensions * (2 ** lvl)
    cg = ds.covering_grid(level=lvl, left_edge=ds.domain_left_edge, dims=dims)
    x_lo, y_lo, z_lo = [float(v) for v in ds.domain_left_edge.to_value("m")]
    x_hi, y_hi, z_hi = [float(v) for v in ds.domain_right_edge.to_value("m")]
    dx_c, dy_c, dz_c = (x_hi - x_lo) / dims[0], (y_hi - y_lo) / dims[1], (z_hi - z_lo) / dims[2]
    x_1d = x_lo + (np.arange(dims[0]) + 0.5) * dx_c
    y_1d = y_lo + (np.arange(dims[1]) + 0.5) * dy_c
    z_1d = z_lo + (np.arange(dims[2]) + 0.5) * dz_c
    r_mask = (x_1d[:, None, None] ** 2 + y_1d[None, :, None] ** 2) <= (r_tube ** 2)
    uz = -cg[resolve_field(ds, "z_velocity")].v
    temp = cg[resolve_field(ds, "temp")].v
    valid = r_mask & (temp >= 200.0)
    q_xy_slm = np.sum(np.where(valid, uz * (dx_c * dy_c) * (p_atm / p_std) * (t_std / np.maximum(temp, 200.0)) * m3s_to_slm, 0.0), axis=(0, 1))
    q_int, _ = np.histogram(z_1d, bins=z_edges, weights=q_xy_slm * dz_c)
    return 0.5 * (z_edges[:-1] + z_edges[1:]), q_int / np.diff(z_edges)

def average_condition_flow(folders, z_edges):
    frame_arrays = [extract_axial_slm_flow(yt.load(folder, units_override={"length_unit": (1.0, "m")}), z_edges)[1] for folder in folders]
    return 0.5 * (z_edges[:-1] + z_edges[1:]), np.nanmean(np.stack(frame_arrays), axis=0)

def plot_axial_slm_flow(conditions, out_prefix="3d_z"):
    resolved = [(cond["label"], get_plt_folders(base_dir, cond["prefix"], cond["base_step"], cond["step_size"], cond["n_folders"])) for cond in conditions]
    active = [(label, folders) for label, folders in resolved if folders]
    if not active: print(f"[{out_prefix}] Error: No plotfiles found."); return
    os.makedirs("analysis_outputs", exist_ok=True)
    plt.rcParams.update({"font.family": "serif", "font.size": 12, "mathtext.fontset": "stix"})
    z_edges = np.linspace(z_min, z_max, n_z_points + 1)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for label, folders in active:
        z_grid, mean_slm = average_condition_flow(folders, z_edges)
        ax.plot(z_grid * 1e3, mean_slm, linewidth=2.2, label=label)
    ax.set_xlabel(r"$z\ [\mathrm{mm}]$", fontsize=14, labelpad=6)
    ax.set_ylabel(r"$Q_{\mathrm{std}}\ [\mathrm{slm}]$", fontsize=14, labelpad=6)
    ax.minorticks_on()
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.tick_params(axis="both", labelsize=12, direction="in", which="both", top=True, right=True)
    if len(active) > 1: ax.legend(frameon=True, fontsize=10)
    fig.tight_layout()
    out_name = f"analysis_outputs/{out_prefix}_flow_slm_axial.pdf"
    fig.savefig(out_name, bbox_inches="tight")
    fig.savefig(out_name.replace(".pdf", ".png"), dpi=600, bbox_inches="tight")
    print(f"[{out_prefix}] Saved: {out_name}")
    plt.close(fig)

if __name__ == "__main__":
    plot_axial_slm_flow(cfd_conditions)