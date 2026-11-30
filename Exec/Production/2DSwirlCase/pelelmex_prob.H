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

  amrex::Real uz = 0.0;
  amrex::Real inlet_utheta = 0.0; // z-low inlet swirl: uniform u_theta [m/s]
  amrex::Real inlet_omega = 0.0;  // or solid-body rotation [rad/s] (not both)
  amrex::Real inletcenter = 0.01;
  amrex::Real inletdelta = 0.002;

  amrex::Real ur = 0.0;
  amrex::Real utheta = 0.0;
  amrex::Real main_center = 0.070;
  amrex::Real main_delta = 0.001;

  amrex::Real ur_quench  = 0.0;
  amrex::Real quench_center  = 0.192;
  amrex::Real quench_delta  = 0.001;
  bool quench_flag = false;
  int isothermal_walls = 0; // wall sections of inflows: 0 adiabatic, 1 isothermal

  amrex::Real x_O2_main = 0.5;
  amrex::Real x_O2_quench = 0.5;

  amrex::Real standoff = 0.0;
  amrex::Real pertmag = 0.0004;
  int meanFlowDir = 1;

  amrex::Real sponge_gamma = 1;
  amrex::Real sponge_zstart = 0.27;
  amrex::Real sponge_zend = 0.32;

  amrex::Real total_power = 0.0;
  amrex::Real z_center_waveguide = 0.14;
  int flag_power_shape = 1;

  #ifdef PELE_USE_MWSOLVER

  amrex::Real EM_t_start = 0.15;
  int plot_harps_int = 100;
  int harps_verbose = 1;
  bool flag_solve_EM = false;
  bool flag_optimize_reflector = false;
  bool normalize_power = true;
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
    molefrac[N2_ID] = 1 - prob_parm.x_O2_main;
    molefrac[O2_ID] = prob_parm.x_O2_main;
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

  // Inflow zones of the Inflow-type boundaries (z-low, r-high). A section
  // with no inward normal velocity is a wall. Shared by bcnormal_aux and
  // zero_visc so both use the same zones.
  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static bool zlo_is_inflow(const amrex::Real r, MyProbParm const& pp)
  {
    return (r > pp.inletcenter - pp.inletdelta) &&
           (r < pp.inletcenter + pp.inletdelta) && (pp.uz > 0.0);
  }

  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static bool rhi_is_main_inflow(const amrex::Real z, MyProbParm const& pp)
  {
    return (std::abs(z - pp.main_center) < 0.5 * pp.main_delta) &&
           (pp.ur < 0.0);
  }

  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  static bool rhi_is_quench_inflow(const amrex::Real z, MyProbParm const& pp)
  {
    return pp.quench_flag &&
           (std::abs(z - pp.quench_center) < 0.5 * pp.quench_delta) &&
           (pp.ur_quench < 0.0);
  }

  AMREX_GPU_DEVICE
  AMREX_FORCE_INLINE
  static void bcnormal_aux(
    const amrex::Real x[AMREX_SPACEDIM],
    amrex::CellData<amrex::Real>& aux_ext,
    const int idir,
    const int sgn,
    const amrex::Real time,
    amrex::GeometryData const& geomdata,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* pmf_data)
  {
    auto eos = pele::physics::PhysicsType::eos();
    amrex::Real molefrac[NUM_SPECIES] = {0.0};
    amrex::Real massfrac[NUM_SPECIES] = {0.0};
    int naux = aux_ext.ncomp-1;


    if (idir == 1 && sgn == 1) {
      // Inflow section: swirl given as a uniform u_theta or a solid-body
      // omega (r varies along this boundary). Wall sections: no-slip,
      // u_theta = 0 (Dirichlet, like the velocity).
      aux_ext[naux] = 0.0;
      amrex::Real utheta = 0.0;
      amrex::Real r = x[0];
      if (zlo_is_inflow(r, prob_parm)) {
        utheta = prob_parm.inlet_utheta + prob_parm.inlet_omega * r;
      }
      
      amrex::Real temp = 300;
      molefrac[N2_ID] = 1 - prob_parm.x_O2_main;
      molefrac[O2_ID] = prob_parm.x_O2_main;
      eos.X2Y(molefrac, massfrac);

      amrex::Real rho_cgs, P_cgs, RhoH_temp;
      P_cgs = prob_parm.P_mean*10.0;

      eos.PYT2R(P_cgs, massfrac, temp, rho_cgs);
      amrex::Real density = rho_cgs*1.0e3;
      
      aux_ext[naux] = density * r * utheta;
    } else if (idir == 0 && sgn == -1){
      aux_ext[naux] = 0.0;

      if (rhi_is_main_inflow(x[1], prob_parm)){ // Main injection
        amrex::Real utheta = 0.0;
        amrex::Real temp = 300;
        molefrac[N2_ID] = 1 - prob_parm.x_O2_main;
        molefrac[O2_ID] = prob_parm.x_O2_main;
        eos.X2Y(molefrac, massfrac);

        amrex::Real rho_cgs, P_cgs, RhoH_temp;
        P_cgs = prob_parm.P_mean*10.0;

        eos.PYT2R(P_cgs, massfrac, temp, rho_cgs);
        amrex::Real density = rho_cgs*1.0e3;

        utheta = prob_parm.utheta;
        // ext_dir values live on the boundary face: use the wall radius,
        // not the ghost-cell centre x[0]
        const amrex::Real r_wall = geomdata.ProbHi()[0];
        aux_ext[naux] = density * r_wall * utheta;
      } else if (x[1]>prob_parm.quench_center - 0.5*prob_parm.quench_delta && x[1]<prob_parm.quench_center + 0.5*prob_parm.quench_delta && prob_parm.quench_flag){ // Radial injection
        aux_ext[naux] = 0.0;
      }else{
        aux_ext[naux] = 0.0;
      }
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
    const amrex::Real time,
    amrex::GeometryData const& geomdata,
    MyProbParm const& prob_parm,
    pele::physics::PMF::PmfData::DataContainer const* /*pmf_data*/)
  {
    const amrex::Real* prob_lo = geomdata.ProbLo();
    amrex::GpuArray<amrex::Real, NUM_SPECIES + 4> pmf_vals = {0.0};
    amrex::Real molefrac[NUM_SPECIES] = {0.0};
    amrex::Real massfrac[NUM_SPECIES] = {0.0};

    auto eos = pele::physics::PhysicsType::eos();

        
    if (idir == 1 && sgn == 1) {
      amrex::Real r = x[0];
      
      AMREX_D_TERM(
          s_ext[VELX] = 0.0;, s_ext[VELY] = 0.0;
          , s_ext[VELZ] = 0.0);
     
      amrex::Real center = prob_parm.inletcenter;
      amrex::Real deltac = prob_parm.inletdelta;
      amrex::Real ymin = center-deltac;
      amrex::Real ymax = center+deltac;


      if (x[0]<ymax && x[0]>ymin){
        AMREX_D_TERM(
            s_ext[VELX] = 0.0; //*std::cos(0.5*3.14159*(x[1]-center)/deltac);
          , s_ext[VELY] = prob_parm.uz; //*std::sin(0.5*3.14159*(x[1]-center)/deltac);
          , s_ext[VELZ] = 0.0);
      }
      
      s_ext[TEMP] = 300;// pmf_vals[0];
                        //
      molefrac[N2_ID] = 1 - prob_parm.x_O2_main;
      molefrac[O2_ID] = prob_parm.x_O2_main;
      eos.X2Y(molefrac, massfrac);

      amrex::Real rho_cgs, P_cgs, RhoH_temp;
      P_cgs = prob_parm.P_mean * 10.0;

      eos.PYT2R(P_cgs, massfrac, s_ext[TEMP], rho_cgs);
      s_ext[DENSITY] = rho_cgs * 1.0e3;

      eos.TY2H(s_ext[TEMP], massfrac, RhoH_temp);
      s_ext[RHOH] =
        RhoH_temp * 1.0e-4 * s_ext[DENSITY]; // CGS -> MKS conversion

      for (int n = 0; n < NUM_SPECIES; n++) {
        s_ext[FIRSTSPEC + n] = massfrac[n] * s_ext[DENSITY];
      }
    }else if (idir == 0){
      AMREX_D_TERM(
          s_ext[VELX] = 0.0;, s_ext[VELY] = 0.0;
          , s_ext[VELZ] = 0.0);

      s_ext[TEMP] = 300;// pmf_vals[0];
      molefrac[N2_ID] = 1 - prob_parm.x_O2_main;
      molefrac[O2_ID] = prob_parm.x_O2_main;

      if (x[1]>prob_parm.main_center - 0.5*prob_parm.main_delta && x[1]<prob_parm.main_center + 0.5*prob_parm.main_delta){
        AMREX_D_TERM(
            s_ext[VELX] = prob_parm.ur; //*std::cos(0.5*3.14159*(x[1]-center)/deltac); // equivalent to 5 slm
          , s_ext[VELY] = 0.0; //*std::sin(0.5*3.14159*(x[1]-center)/deltac);
          , s_ext[VELZ] = 0.0);
        
        s_ext[TEMP] = 300;// pmf_vals[0];
        molefrac[N2_ID] = 1 - prob_parm.x_O2_main;
        molefrac[O2_ID] = prob_parm.x_O2_main;
      } else if (x[1]>prob_parm.quench_center - 0.5*prob_parm.quench_delta && x[1]<prob_parm.quench_center + 0.5*prob_parm.quench_delta && prob_parm.quench_flag) {
        AMREX_D_TERM(
            s_ext[VELX] = prob_parm.ur_quench; 
          , s_ext[VELY] = 0.0;
          , s_ext[VELZ] = 0.0);
        
        s_ext[TEMP] = 300;// pmf_vals[0];

        molefrac[N2_ID] =  1.00 - prob_parm.x_O2_quench;  // Quench gas
        molefrac[O2_ID] =  prob_parm.x_O2_quench;
      }

      eos.X2Y(molefrac, massfrac);
      amrex::Real rho_cgs, P_cgs, RhoH_temp;
      P_cgs = prob_parm.P_mean * 10.0;

      eos.PYT2R(P_cgs, massfrac, s_ext[TEMP], rho_cgs);
      s_ext[DENSITY] = rho_cgs * 1.0e3;

      eos.TY2H(s_ext[TEMP], massfrac, RhoH_temp);
      s_ext[RHOH] = RhoH_temp * 1.0e-4 * s_ext[DENSITY]; // CGS -> MKS conversion

      for (int n = 0; n < NUM_SPECIES; n++) {
        s_ext[FIRSTSPEC + n] = massfrac[n] * s_ext[DENSITY];
      }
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
  // temperature unless prob.isothermal_walls = 1 (then T is held at the
  // bcnormal value, 300 K). Velocity and AngMom keep their Dirichlet no-slip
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
