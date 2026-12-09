import os
from pathlib import Path
import re
import numpy as np
from PIL import Image
import yt

base_dir = "../../Exec/Production/3D_Microwave/outdir"
slice_axes = ["x", "y", "z"]
z_slice_center = 0.27
use_all_plt = True
fps = 6

cfd_plots_config = {
    "extsource_rhoh": {"log_scale": False, "fix_scale": False},
    #"x_velocity": {"log_scale": False, "fix_scale": True},
    #"y_velocity": {"log_scale": False, "fix_scale": False},
    "z_velocity": {"log_scale": False, "fix_scale": False},
    #"mag_vel": {"log_scale": False, "fix_scale": False},
    "temp": {"log_scale": False, "fix_scale": False},
    #"X(O2)": {"log_scale": False, "fix_scale": False},
    #"X(N2)": {"log_scale": False, "fix_scale": False},
    #"X(NO)": {"log_scale": False, "fix_scale": False},
    "X(N)": {"log_scale": False, "fix_scale": False},
    #"divu": {"log_scale": False, "fix_scale": False},
}

harps_plots_config = {
    "electron_temp": {"log_scale": False, "fix_scale": False},
    "E_field": {"log_scale": False, "fix_scale": False},
    #"E_over_N": {"log_scale": False, "fix_scale": False},
    "electron_dens": {"log_scale": False, "fix_scale": False},
}

z_limits = {"temp": (275, 6050),
            "z_velocity": (-5, 5),
            "y_velocity": (-5.0, 5.0),
            "x_velocity": (-5.0, 5.0),
            "extsource_rhoh": (1e-4, 0.5)}

def extract_step(path_str):
    match = re.search(r"(\d+)$", Path(path_str).name)
    return int(match.group(1)) if match else 0

def get_all_plt_dirs(base_dir, pattern="plt_N2_*"):
    return sorted([str(p) for p in Path(base_dir).glob(pattern) if p.is_dir() and re.search(r"(\d+)$", p.name)], key=extract_step)

def get_colormap(quantity):
    if any(k in quantity for k in ("Y(", "dens", "X(")): return "viridis"
    elif "velocity" in quantity: return "RdBu_r"
    elif "extsource" in quantity: return "inferno"
    elif "temp" in quantity: return "magma"
    elif "E_over_N" in quantity: return "plasma"
    return "CMRmap"

def save_gif(frame_paths, gif_path, fps=6):
    if not frame_paths: return
    frames = [Image.open(p).convert("RGBA") for p in frame_paths]
    duration_ms = int(1000 / fps)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)
    for f in frames: f.close()
    for p in frame_paths: os.remove(p)

def make_slice_plot(ds, slice_axis, quantity):
    return yt.SlicePlot(ds, slice_axis, quantity, center=[0.0, 0.0, z_slice_center]) if slice_axis == "z" else yt.SlicePlot(ds, slice_axis, quantity, origin="native")

def generate_slice_gifs(plt_folders, config, axes, prefix="3d_slice"):
    if not plt_folders: print(f"[{prefix}] Error: No plotfiles found."); return
    out_dir = Path("analysis_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_ds = yt.load(plt_folders[0], units_override={"length_unit": (1.0, "m")})
    available_fields = [f[1] for f in sample_ds.field_list] + [f[1] for f in sample_ds.derived_field_list]
    del sample_ds
    for slice_axis in axes:
        for quantity, settings in config.items():
            if quantity not in available_fields: continue
            frames_data = []
            for folder in plt_folders:
                ds = yt.load(folder, units_override={"length_unit": (1.0, "m")})
                slc = make_slice_plot(ds, slice_axis, quantity)
                frames_data.append((extract_step(folder), np.array(slc.frb[quantity])))
                del slc, ds
            log_scale, fix_scale = settings["log_scale"], settings["fix_scale"]
            if fix_scale and quantity in z_limits: z_min, z_max = z_limits[quantity]
            else: z_min, z_max = min(float(np.nanmin(arr)) for _, arr in frames_data), max(float(np.nanmax(arr)) for _, arr in frames_data)
            if log_scale and z_min <= 0: z_min = 1e-6
            frame_paths = []
            for folder, (step, arr) in zip(plt_folders, frames_data):
                ds = yt.load(folder, units_override={"length_unit": (1.0, "m")})
                slc = make_slice_plot(ds, slice_axis, quantity)
                if log_scale and not fix_scale: slc.set_log(quantity, True, linthresh=1e-6)
                else: slc.set_log(quantity, log_scale)
                slc.set_zlim(quantity, z_min, z_max)
                slc.set_cmap(quantity, get_colormap(quantity))
                slc.set_figure_size(7)
                slc.set_font({"size": 14, "family": "serif"})
                slc._setup_plots()
                slc.plots[quantity].image.set_data(arr)
                ax = slc.plots[quantity].axes
                ax.xaxis.label.set_fontsize(18)
                ax.yaxis.label.set_fontsize(18)
                ax.set_title(f"Step {step:05d}", fontsize=16)
                cb = slc.plots[quantity].cb
                cb.ax.yaxis.label.set_fontsize(18)
                cb.ax.tick_params(labelsize=14)
                frame_path = str(out_dir / f"_tmp_{prefix}_{slice_axis}_{quantity}_{step:05d}.png")
                slc.save(frame_path)
                frame_paths.append(frame_path)
                del slc, ds
            gif_path = str(out_dir / f"{prefix}_{slice_axis}_{quantity}.gif")
            save_gif(frame_paths, gif_path, fps=fps)
            print(f"[{prefix}] Saved GIF: {gif_path}")

if __name__ == "__main__":
    if use_all_plt:
        plt_folders = get_all_plt_dirs(base_dir, "plt_N2_H3D_RW_e50*")
        plt_folders_harps = get_all_plt_dirs(base_dir, "plt_harps_N2_H3D_RW_e50*")
    else:
        base_step, step_size, n_folders = 24900, 100, 1
        base_step_harps, step_size_harps, n_folders_harps = 900, 100, 1
        steps = [base_step - i * step_size for i in range(n_folders)]
        plt_folders = [f"{base_dir}/plt_N2_H3D_RW_e50{step}" for step in steps]
        steps_harps = [base_step_harps - i * step_size_harps for i in range(n_folders_harps)]
        plt_folders_harps = [f"{base_dir}/plt_harps_N2_H3D_RW_e50{step}" for step in steps_harps]
    if plt_folders: generate_slice_gifs(plt_folders, cfd_plots_config, axes=slice_axes, prefix="3d_slice")
    if plt_folders_harps: generate_slice_gifs(plt_folders_harps, harps_plots_config, axes=slice_axes, prefix="harps_slice")