import os
import numpy as np
import matplotlib.pyplot as plt
import yt

base_dir = "../../Exec/Production/2DSwirlCase/outdir/"
prefix = "plt_N2_10slm_600W_reg_"
base_step = 20000
offsets = [0, -1000, -2000, -3000, -4000]
target_steps = [base_step + offset for offset in offsets]

axial_velocity_field = "y_velocity"
density_field = "density"
R_tube = 0.0135

valid_datasets_flux = []
loaded_steps = []
common_z = None

print("Searching for 2D datasets...")
for step in target_steps:
    possible_paths = [os.path.join(base_dir, f"{prefix}{step:05d}"), os.path.join(base_dir, f"{prefix}{step}")]
    ds_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if ds_path is None:
        print(f"  [Skipped] Dataset for step {step} not found.")
        continue
    print(f"  [Processing] Step {step} from {ds_path}...")
    try:
        ds = yt.load(ds_path, units_override={"length_unit": (1.0, "m")})
    except Exception as e:
        print(f"  [Failed] Could not load dataset at {ds_path}: {e}")
        continue

    max_level = ds.index.max_level
    ref_factor = int(2 ** max_level)
    fine_dims = [ds.domain_dimensions[0] * ref_factor, ds.domain_dimensions[1] * ref_factor, 1]
    cg = ds.covering_grid(level=max_level, left_edge=ds.domain_left_edge, dims=fine_dims)

    vz_2d = cg[axial_velocity_field][:, :, 0].v
    rho_2d = cg[density_field][:, :, 0].v

    r_min, r_max = ds.domain_left_edge[0].v, ds.domain_right_edge[0].v
    z_min, z_max = ds.domain_left_edge[1].v, ds.domain_right_edge[1].v
    if common_z is None:
        common_z = np.linspace(z_min, z_max, fine_dims[1])

    dr = (r_max - r_min) / fine_dims[0]
    r_1d = np.linspace(r_min + 0.5 * dr, r_max - 0.5 * dr, fine_dims[0])
    dA_1d = 2 * np.pi * r_1d * dr
    r_2d, dA_2d = r_1d[:, np.newaxis], dA_1d[:, np.newaxis]

    flux_results = np.sum((rho_2d * vz_2d) * dA_2d * (r_2d <= R_tube), axis=0)
    valid_datasets_flux.append(flux_results)
    loaded_steps.append(step)

if not valid_datasets_flux:
    raise FileNotFoundError("No valid 2D datasets were found. Please check dataset file paths.")

flux_matrix = np.array(valid_datasets_flux)
avg_flux = np.mean(flux_matrix, axis=0)
std_flux = np.std(flux_matrix, axis=0)

plt.figure(figsize=(10, 6))
for step, flux in zip(loaded_steps, valid_datasets_flux):
    plt.plot(common_z, flux, linestyle="--", alpha=0.4, linewidth=1, label=f"Step {step}")
plt.plot(common_z, avg_flux, linestyle="-", color="#1f77b4", linewidth=2.5, label="Ensemble Average")
if len(loaded_steps) > 1:
    plt.fill_between(common_z, avg_flux - std_flux, avg_flux + std_flux, color="#1f77b4", alpha=0.15, label="±1 Std Dev")

plt.title(f"2D Axisymmetric Ensemble Average Mass Flux vs. Z\n({len(loaded_steps)} Datasets Averaged)", fontsize=13, pad=15)
plt.xlabel("Z Position (m)", fontsize=12)
plt.ylabel("Mass Flux (kg/s)", fontsize=12)
plt.grid(True, which="both", linestyle="--", alpha=0.6)
plt.axhline(0, color="black", linewidth=0.8, alpha=0.3)
plt.xlim(common_z[0], common_z[-1])
plt.legend(frameon=True, loc="best")
plt.tight_layout()
os.makedirs("analysis_outputs", exist_ok=True)
plt.savefig("analysis_outputs/2d_ensemble_mass_flux.png", dpi=300)

print("\n" + "=" * 35)
print(f"Analysis Complete ({len(loaded_steps)} / {len(target_steps)} datasets loaded).")
print(f"Loaded steps: {loaded_steps}")
print("-" * 35)
print(f"Max Average Mass Flux: {max(avg_flux):.6e} kg/s")
print(f"Min Average Mass Flux: {min(avg_flux):.6e} kg/s")
print(f"Mean Mass Flux across all positions: {np.mean(avg_flux):.6e} kg/s")
print("=" * 35)

def profiles(step):
    ds = yt.load(os.path.join(base_dir, f"{prefix}{step:05d}"))
    lev = ds.index.max_level
    dims = ds.domain_dimensions.copy()
    dims[:2] *= ds.relative_refinement(0, lev)
    cg = ds.covering_grid(lev, ds.domain_left_edge, dims)
    get = lambda name: cg["boxlib", name][:, :, 0].v
    dr, dz = (ds.domain_width.v / dims)[:2]
    r = ds.domain_left_edge.v[0] + (np.arange(dims[0]) + 0.5) * dr
    w = (2 * np.pi * r * dr * (r <= R_tube))[:, None]
    if ("boxlib", "volFrac") in ds.field_list:
        w = w * get("volFrac")
    rho = get("density")
    mdot = np.sum(rho * get("y_velocity") * w, axis=0)
    line_mass = np.sum(rho * w, axis=0)
    return float(ds.current_time), dz, mdot, line_mass

t0, dz, f0, m0 = profiles(40000)
t1, _, f1, m1 = profiles(45000)
measured = 0.5 * (f0 + f1)
expected = measured[0] - np.cumsum((m1 - m0) / (t1 - t0)) * dz
plt.figure()
plt.plot(measured, label="measured mdot")
plt.plot(expected, label="from d(rho)/dt")
plt.legend()
plt.savefig("analysis_outputs/2d_mass_budget.png")


d_mdot_dz = np.gradient(measured, dz)
neg_drho_dt_area = -(m1 - m0) / (t1 - t0)
plt.figure()
plt.plot(d_mdot_dz, label="d(mdot)/dz")
plt.plot(neg_drho_dt_area, label="-d(line_mass)/dt")
plt.legend()
plt.savefig("analysis_outputs/2d_mass_budget_rates.png")