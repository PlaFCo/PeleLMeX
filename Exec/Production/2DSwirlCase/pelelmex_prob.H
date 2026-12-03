#ifndef PELELM_PROB_H
#define PELELM_PROB_H

#include <AMReX_Geometry.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_SPACE.H>

#include <PeleLMeX_ProblemSpecificFunctions.H>
#include <PeleLMeX_Index.H>
#include <PMF.H>
#include <PMFData.H>
#include <PelePhysics.H>

#ifdef PELE_USE_MWSOLVER

#include <petscksp.h>
#include <harps.h>

#endif

struct MyProbParm : public ProbParmDefault
{
  int nSDCmax = 1; // peleLM.sdc_iterMax, read in readProbParm

  // Inflows. Each has: normal velocity, band (center, full width),
  // O2 mole fraction (rest N2), temperature. A band without inward velocity
  // is a wall.
  // z-low (bottom) inlet; swirl as uniform u_theta or solid-body omega
  amrex::Real bottom_uz = 0.0;
  amrex::Real bottom_utheta = 0.0;
  amrex::Real bottom_omega = 0.0;
  amrex::Real bottom_center = 0.01;
  amrex::Real bottom_width = 0.004;
  amrex::Real bottom_x_O2 = 0.5;
  amrex::Real bottom_T = 300.0;

  // r-high main (tangential) injection
  amrex::Real main_ur = 0.0;
  amrex::Real main_utheta = 0.0;
  amrex::Real main_center = 0.070;
  amrex::Real main_width = 0.001;
  amrex::Real main_x_O2 = 0.5;
  amrex::Real main_T = 300.0;

  // r-high quench (radial) injection
  bool quench_flag = false;
  amrex::Real quench_ur = 0.0;
  amrex::Real quench_center = 0.192;
  amrex::Real quench_width = 0.001;
  amrex::Real quench_x_O2 = 0.5;
  amrex::Real quench_T = 300.0;

  // Wall sections of the inflow boundaries: always impermeable;
  // adiabatic (0) or isothermal at wall_T (1)
  int isothermal_walls = 0;
  amrex::Real wall_T = 300.0;

  amrex::Real sponge_gamma = 1;
  amrex::Real sponge_zstart = 0.27;
  amrex::Real sponge_zend = 0.32;

  amrex::Real total_power = 0.0;
  amrex::Real z_center_waveguide = 0.14;
  int flag_power_shape = 1;
  amrex::Real power_r_max = 0.008;
  amrex::Real power_z_half_width = 0.025;

  #ifdef PELE_USE_MWSOLVER

  amrex::Real EM_t_start = 0.15;
  int harps_every = 1;
  int plot_harps_int = 100;
  int harps_verbose = 1;
  bool flag_solve_EM = false;
  bool flag_optimize_reflector = false;
  bool normalize_power = true;
  bool flag_center_power = false;
  amrex::GpuArray<char, 64> plot_harps_file = {"plt_harps"};

  #endif
};

struct MyProblemSpecificFunctions : public DefaultProblemSpecificFunctions
{
  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void initdata(
    int i,
    int j,
    int k,
    int /*is_incompressible*/,
    amrex::Array4<amrex::Real> const& state,
    amrex::Array4<amrex::Real> const& aux,
    amrex::GeometryData const& geomdata,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* /*pmf_data*/)
  {
    const amrex::Real* prob_lo = geomdata.ProbLo();
    const amrex::Real* prob_hi = geomdata.ProbHi();
    const amrex::Real* dx = geomdata.CellSize();
    

    AMREX_D_TERM(
      const amrex::Real x = prob_lo[0] + (i + 0.5) * dx[0];
      , const amrex::Real y = prob_lo[1] + (j + 0.5) * dx[1];
      , const amrex::Real z = prob_lo[2] + (k + 0.5) * dx[2];);

    AMREX_D_TERM(
      const amrex::Real Lx = prob_hi[0] - prob_lo[0];
      , const amrex::Real Ly = prob_hi[1] - prob_lo[1];
      , const amrex::Real Lz = prob_hi[2] - prob_lo[2]);

    constexpr amrex::Real Pi = 3.14159265358979323846264338327950288;

    auto eos = pele::physics::PhysicsType::eos();
    amrex::GpuArray<amrex::Real, NUM_SPECIES + 4> pmf_vals = {0.0};
    amrex::Real molefrac[NUM_SPECIES] = {0.0};
    amrex::Real massfrac[NUM_SPECIES] = {0.0};
    amrex::Real pert;
    amrex::Real y1, y2;

    pert = 0.0;
    state(i, j, k, TEMP) = 300.0; //pmf_vals[0];
    molefrac[N2_ID] = 1 - prob_parm.main_x_O2;
    molefrac[O2_ID] = prob_parm.main_x_O2;
    eos.X2Y(molefrac, massfrac);

    AMREX_D_TERM(state(i, j, k, VELX) = 0.0;
                 , state(i, j, k, VELY) = 0.1; //pmf_vals[1] * 1e-2;
                 , state(i, j, k, VELZ) = 0.0);

    amrex::Real P_cgs = prob_parm.P_mean * 10.0;

    // Density
    amrex::Real rho_cgs = 0.0;
    eos.PYT2R(P_cgs, massfrac, state(i, j, k, TEMP), rho_cgs);
    state(i, j, k, DENSITY) = rho_cgs * 1.0e3;

    // Enthalpy
    amrex::Real h_cgs = 0.0;
    eos.TY2H(state(i, j, k, TEMP), massfrac, h_cgs);
    state(i, j, k, RHOH) = h_cgs * 1.0e-4 * state(i, j, k, DENSITY);

    // Species mass
    for (int n = 0; n < NUM_SPECIES; n++) {
      state(i, j, k, FIRSTSPEC + n) = massfrac[n] * state(i, j, k, DENSITY);
    }
    amrex::Real r = (i + 0.5)*dx[0];

    // Start with a slow solid body swirl
    aux(i, j, k, aux.nComp()-1) = (0.0001*r)*r*state(i,j,k,DENSITY);
    //aux(i, j, k, aux.nComp()-1) =(20*r/0.01)*r*state(i,j,k,DENSITY);
    //aux(i, j, k, aux.nComp()-1) = (30*r*std::exp(-2*r*r*2e4))*r*state(i,j,k,DENSITY);                  // odd normal
    //aux(i, j, k, aux.nComp()-1) = (30*0.005*(r/0.005)/(1+(r/0.005)*(r/0.005)))*r*state(i,j,k,DENSITY); // decreasing velocity but increasing l_z
  }

  // Inflow zones of the Inflow-type boundaries (z-low, r-high). A band
  // without inward normal velocity is a wall. Shared by bcnormal,
  // bcnormal_aux and zero_visc so all use the same zones.
  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static bool zlo_is_inflow(const amrex::Real r, MyProbParm const& pp)
  {
    return (std::abs(r - pp.bottom_center) < 0.5 * pp.bottom_width) &&
           (pp.bottom_uz > 0.0);
  }

  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static bool rhi_is_main_inflow(const amrex::Real z, MyProbParm const& pp)
  {
    return (std::abs(z - pp.main_center) < 0.5 * pp.main_width) &&
           (pp.main_ur < 0.0);
  }

  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static bool rhi_is_quench_inflow(const amrex::Real z, MyProbParm const& pp)
  {
    return pp.quench_flag &&
           (std::abs(z - pp.quench_center) < 0.5 * pp.quench_width) &&
           (pp.quench_ur < 0.0);
  }

  // N2/O2 mixture at (T, x_O2, P_mean): mass fractions and density [kg/m^3]
  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static void
  n2o2_gas(
    const amrex::Real T,
    const amrex::Real x_O2,
    MyProbParm const& pp,
    amrex::Real massfrac[NUM_SPECIES],
    amrex::Real& rho)
  {
    auto eos = pele::physics::PhysicsType::eos();
    amrex::Real molefrac[NUM_SPECIES] = {0.0};
    molefrac[N2_ID] = 1.0 - x_O2;
    molefrac[O2_ID] = x_O2;
    eos.X2Y(molefrac, massfrac);
    amrex::Real rho_cgs = 0.0;
    eos.PYT2R(pp.P_mean * 10.0, massfrac, T, rho_cgs);
    rho = rho_cgs * 1.0e3;
  }

  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void bcnormal_aux(
    const amrex::Real x[AMREX_SPACEDIM],
    amrex::CellData<amrex::Real>& aux_ext,
    const int idir,
    const int sgn,
    const amrex::Real /*time*/,
    amrex::GeometryData const& geomdata,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* /*pmf_data*/)
  {
    // AngMom = rho r u_theta on inflow bands; wall sections are no-slip,
    // u_theta = 0 (Dirichlet, like the velocity).
    const int naux = aux_ext.ncomp - 1;
    amrex::Real massfrac[NUM_SPECIES] = {0.0};
    amrex::Real rho = 0.0;
    aux_ext[naux] = 0.0;

    if (idir == 1 && sgn == 1) { // z-low
      const amrex::Real r = x[0];
      if (zlo_is_inflow(r, prob_parm)) {
        n2o2_gas(prob_parm.bottom_T, prob_parm.bottom_x_O2, prob_parm, massfrac, rho);
        const amrex::Real utheta =
          prob_parm.bottom_utheta + prob_parm.bottom_omega * r;
        aux_ext[naux] = rho * r * utheta;
      }
    } else if (idir == 0 && sgn == -1) { // r-high
      if (rhi_is_main_inflow(x[1], prob_parm)) {
        n2o2_gas(prob_parm.main_T, prob_parm.main_x_O2, prob_parm, massfrac, rho);
        // ext_dir values live on the boundary face: use the wall radius,
        // not the ghost-cell centre x[0]
        const amrex::Real r_wall = geomdata.ProbHi()[0];
        aux_ext[naux] = rho * r_wall * prob_parm.main_utheta;
      }
      // quench injection is radial: no swirl
    }
  }

  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void bcnormal(
    const amrex::Real x[AMREX_SPACEDIM],
    const amrex::CellData<amrex::Real>& /*s_in*/,
    amrex::Real s_ext[NVAR],
    const int idir,
    const int sgn,
    const amrex::Real /*time*/,
    amrex::GeometryData const& /*geomdata*/,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* /*pmf_data*/)
  {
    // Defaults: wall section (no-slip, wall_T, main composition). The wall
    // composition is not used: species are impermeable there (zero_visc).
    AMREX_D_TERM(s_ext[VELX] = 0.0;, s_ext[VELY] = 0.0;, s_ext[VELZ] = 0.0);
    amrex::Real T = prob_parm.wall_T;
    amrex::Real x_O2 = prob_parm.main_x_O2;

    if (idir == 1 && sgn == 1) { // z-low
      if (zlo_is_inflow(x[0], prob_parm)) {
        s_ext[VELY] = prob_parm.bottom_uz;
        T = prob_parm.bottom_T;
        x_O2 = prob_parm.bottom_x_O2;
      }
    } else if (idir == 0 && sgn == -1) { // r-high
      if (rhi_is_main_inflow(x[1], prob_parm)) {
        s_ext[VELX] = prob_parm.main_ur;
        T = prob_parm.main_T;
        x_O2 = prob_parm.main_x_O2;
      } else if (rhi_is_quench_inflow(x[1], prob_parm)) {
        s_ext[VELX] = prob_parm.quench_ur;
        T = prob_parm.quench_T;
        x_O2 = prob_parm.quench_x_O2;
      }
    }

    auto eos = pele::physics::PhysicsType::eos();
    amrex::Real massfrac[NUM_SPECIES] = {0.0};
    amrex::Real rho = 0.0;
    n2o2_gas(T, x_O2, prob_parm, massfrac, rho);
    s_ext[TEMP] = T;
    s_ext[DENSITY] = rho;
    amrex::Real h_cgs = 0.0;
    eos.TY2H(T, massfrac, h_cgs);
    s_ext[RHOH] = h_cgs * 1.0e-4 * rho; // CGS -> MKS
    for (int n = 0; n < NUM_SPECIES; n++) {
      s_ext[FIRSTSPEC + n] = massfrac[n] * rho;
    }
  }

  static void postAdvance(
    amrex::Real time,
    amrex::Real dt,
    int finest_level,
    const amrex::Vector<amrex::MultiFab*>& state,
    const amrex::Vector<amrex::MultiFab*>& auxiliaries,
    const amrex::Vector<const amrex::Geometry*>& geom,
    const MyProbParm& prob_parm,
    const MyProbParm* prob_parm_d)
  {
    amrex::ignore_unused(time, state, prob_parm_d);

    const amrex::Real sponge_gamma = prob_parm.sponge_gamma;
    const amrex::Real sponge_zstart = prob_parm.sponge_zstart;
    const amrex::Real sponge_zend = prob_parm.sponge_zend;
    const amrex::Real sponge_n = 2;

    for (int lev = 0; lev <= finest_level; ++lev) {
      if (auxiliaries[lev] == nullptr) {
        continue;
      }


      amrex::MultiFab& aux_mf = *auxiliaries[lev];
      const int comp = aux_mf.nComp() - 1; // AngMom

      const auto geomdata = geom[lev]->data();
      const amrex::Real* prob_lo = geomdata.ProbLo();
      const amrex::Real* prob_hi = geomdata.ProbHi();
      const amrex::Real* dx = geomdata.CellSize();

      amrex::Real gamma_func = dt*sponge_gamma*(sponge_n + 1)*pow(prob_hi[1] - sponge_zstart,-(sponge_n + 1));

      #ifdef AMREX_USE_OMP
      #pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
      #endif
      for (amrex::MFIter mfi(aux_mf, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.tilebox();
        auto const& aux_arr = aux_mf.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real z = prob_lo[1] + (j + 0.5)*dx[1];
            if (z > sponge_zstart && z < sponge_zend) {
              aux_arr(i, j, k, comp) -= gamma_func*pow(z - sponge_zstart, sponge_n)*aux_arr(i, j, k, comp);
            }
          });
      }
    }

    amrex::Gpu::streamSynchronize();
  }
  
  // Wall sections of the Inflow boundaries (z-low, r-high): zero the face
  // diffusivity of species (incl. Soret), giving impermeable walls, and of
  // temperature unless prob.isothermal_walls = 1 (then T is held at
  // prob.wall_T by bcnormal). Velocity and AngMom keep their Dirichlet no-slip
  // value.
  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void zero_visc(
    int i,
    int j,
    int k,
    amrex::Array4<amrex::Real> const& beta,
    amrex::GeometryData const& geomdata,
    amrex::Box const& domainBox,
    const int dir,
    const int beta_comp,
    const int nComp,
    MyProbParm const& prob_parm)
  {
    // beta holds only the nComp requested components, starting at 0.
    // Identify the caller by (beta_comp, nComp) in the diff_cc layout:
    // species [0, NUM_SPECIES), lambda at NUM_SPECIES, Soret at NUM_SPECIES+2.
    const bool species =
      (nComp == NUM_SPECIES) && (beta_comp == 0 || beta_comp == NUM_SPECIES + 2);
    const bool temperature = (nComp == 1) && (beta_comp == NUM_SPECIES) &&
                             (prob_parm.isothermal_walls == 0);
    if (!species && !temperature) {
      return;
    }

    const amrex::Real* prob_lo = geomdata.ProbLo();
    const amrex::Real* dx = geomdata.CellSize();
    bool wall = false;
    if (dir == 1 && j == domainBox.smallEnd(1)) { // z-low faces
      const amrex::Real r = prob_lo[0] + (i + 0.5) * dx[0];
      wall = !zlo_is_inflow(r, prob_parm);
    } else if (dir == 0 && i == domainBox.bigEnd(0)) { // r-high faces
      const amrex::Real z = prob_lo[1] + (j + 0.5) * dx[1];
      wall = !rhi_is_main_inflow(z, prob_parm) &&
             !rhi_is_quench_inflow(z, prob_parm);
    }
    if (wall) {
      for (int n = 0; n < nComp; n++) {
        beta(i, j, k, n) = 0.0;
      }
    }
  }

  static void modify_ext_sources(
    amrex::Real time,
    amrex::Real /*dt*/,
    const amrex::MultiFab& state_old,
    const amrex::MultiFab& state_new,
    std::unique_ptr<amrex::MultiFab>& ext_src,
    const amrex::GeometryData& geomdata,
    const MyProbParm* prob_parm_d,
    const int sdcIter); 
};

using ProblemSpecificFunctions = MyProblemSpecificFunctions;
using ProbParm = MyProbParm;
#endif
