from pathlib import Path
import re
import numpy as np
import yt

yt.set_log_level(40)

base_dir = "../../Exec/Production/3D_Microwave/outdir"
slice_axes = ["x", "y", "z"]
z_slice_center =  0.357 # 0.27
use_all_plt = False

cfd_plots_config = {
    "extsource_rhoh": {"log_scale": False, "fix_scale": False},
    #"x_velocity": {"log_scale": False, "fix_scale": True},
    #"y_velocity": {"log_scale": False, "fix_scale": False},
    "z_velocity": {"log_scale": False, "fix_scale": False},
    "mag_vel": {"log_scale": False, "fix_scale": False},
    "temp": {"log_scale": False, "fix_scale": False},
    "X(O2)": {"log_scale": False, "fix_scale": False},
    #"X(N2)": {"log_scale": False, "fix_scale": False},
    #"X(NO)": {"log_scale": False, "fix_scale": False},
    "X(N)": {"log_scale": False, "fix_scale": False},
    #"divu": {"log_scale": False, "fix_scale": False},
}

harps_plots_config = {
    "electron_temp": {"log_scale": False, "fix_scale": False},
    "E_field": {"log_scale": False, "fix_scale": False},
    "E_over_N": {"log_scale": False, "fix_scale": False},
    "electron_dens": {"log_scale": False, "fix_scale": False},
    #"te_over_tg": {"log_scale": False, "fix_scale": False},
}

z_limits = {"temp": (275, 6050), "z_velocity": (-5, 5), "y_velocity": (-5.0, 5.0), "x_velocity": (-5.0, 5.0), "extsource_rhoh": (1e-4, 0.5)}

def get_all_plt_dirs(base_dir, pattern="plt_N2_*"):
    return sorted([str(p) for p in Path(base_dir).glob(pattern) if p.is_dir() and re.search(r"(\d+)$", p.name)], key=lambda p: int(re.search(r"(\d+)$", Path(p).name).group(1)))

def get_colormap(quantity):
    if any(k in quantity for k in ("Y(", "dens", "X(")): return "viridis"
    elif "velocity" in quantity: return "RdBu_r"
    elif "extsource" in quantity: return "inferno"
    elif "temp" in quantity: return "magma"
    elif "E_over_N" in quantity: return "plasma"
    return "CMRmap"

def make_slice_plot(ds, slice_axis, quantity):
    return yt.SlicePlot(ds, slice_axis, quantity, center=[0.0, 0.0, z_slice_center]) if slice_axis == "z" else yt.SlicePlot(ds, slice_axis, quantity, origin="native")

def generate_averaged_slice_plots(plt_folders, config, axes, prefix="3d_slice_avg"):
    valid_folders = [f for f in plt_folders if Path(f).is_dir()]
    if not valid_folders:
        print(f"[{prefix}] Error: No valid plotfile directories found.")
        return
    out_dir = Path("analysis_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_ds = yt.load(valid_folders[0], units_override={"length_unit": (1.0, "m")})
    available_fields = {f[1] for f in sample_ds.field_list} | {f[1] for f in sample_ds.derived_field_list}
    del sample_ds
    active_quantities = [q for q in config if q in available_fields]
    if not active_quantities:
        print(f"[{prefix}] No matching fields found.")
        return
    for slice_axis in axes:
        sums, counts = {}, {}
        for folder in valid_folders:
            ds = yt.load(folder, units_override={"length_unit": (1.0, "m")})
            for quantity in active_quantities:
                slc = make_slice_plot(ds, slice_axis, quantity)
                arr = np.asarray(slc.frb[quantity], dtype=np.float64)
                if quantity not in sums:
                    sums[quantity] = np.zeros_like(arr)
                    counts[quantity] = 0
                sums[quantity] += arr
                counts[quantity] += 1
                del slc
            del ds
        ds_render = yt.load(valid_folders[-1], units_override={"length_unit": (1.0, "m")})
        for quantity in active_quantities:
            if counts.get(quantity, 0) == 0: continue
            avg_values = sums[quantity] / counts[quantity]
            settings = config[quantity]
            log_scale, fix_scale = settings["log_scale"], settings["fix_scale"]
            if fix_scale and quantity in z_limits: z_min, z_max = z_limits[quantity]
            else: z_min, z_max = float(np.nanmin(avg_values)), float(np.nanmax(avg_values))
            if log_scale and z_min <= 0: z_min = 1e-6
            slc = make_slice_plot(ds_render, slice_axis, quantity)
            if log_scale and not fix_scale: slc.set_log(quantity, True, linthresh=1e-6)
            else: slc.set_log(quantity, log_scale)
            slc.set_zlim(quantity, z_min, z_max)
            slc.set_cmap(quantity, get_colormap(quantity))
            slc.set_figure_size(7)
            slc.set_font({"size": 14, "family": "serif"})
            slc._setup_plots()
            slc.plots[quantity].image.set_data(avg_values)
            ax = slc.plots[quantity].axes
            ax.xaxis.label.set_fontsize(18)
            ax.yaxis.label.set_fontsize(18)
            cb = slc.plots[quantity].cb
            cb.ax.yaxis.label.set_fontsize(18)
            cb.ax.tick_params(labelsize=14)
            out_name = str(out_dir / f"{prefix}_{slice_axis}_{quantity}.png")
            slc.save(out_name)
            del slc
            print(f"[{prefix}] Saved: {out_name}")
        del ds_render

if __name__ == "__main__":
    if use_all_plt:
        plt_folders = get_all_plt_dirs(base_dir, "plt_N2_H3D_e50_*")
        plt_folders_harps = get_all_plt_dirs(base_dir, "plt_harps_N2_H3D_e50_*")
    else:
        base_step, step_size, n_folders = 00, 100, 1
        base_step_harps, step_size_harps, n_folders_harps = 26500, 100, 1
        steps = [base_step - i * step_size for i in range(n_folders)]
        plt_folders = [f"{base_dir}/plt_N2_reg_16inj_{step:05d}" for step in steps]
        steps_harps = [base_step_harps - i * step_size_harps for i in range(n_folders_harps)]
        plt_folders_harps = [f"{base_dir}/plt_harps_N2_H3D_RW_nouse{step:05d}" for step in steps_harps]
    if plt_folders: generate_averaged_slice_plots(plt_folders, cfd_plots_config, axes=slice_axes, prefix="3d_slice_avg")
    if plt_folders_harps: generate_averaged_slice_plots(plt_folders_harps, harps_plots_config, axes=slice_axes, prefix="harps_slice_avg")