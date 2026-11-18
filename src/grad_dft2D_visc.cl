/*------------------------------------------------------------------------
 * Copyright (C) 2016 For the list of authors, see file AUTHORS.
 *
 * This file is part of SeisCL.
 *
 * SeisCL is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, version 3.0 of the License only.
 *
 * SeisCL is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See file COPYING
 * and/or <http://www.gnu.org/licenses/gpl-3.0.html>.
 --------------------------------------------------------------------------*/

/* Frequency-domain (BACK_PROP_TYPE==2) gradient correlation, 2D P-SV,
 * VISCOELASTIC (LVE>0).
 *
 * The viscoelastic counterpart of grad_dft2D.cl. Until this existed, an L>0
 * DFT gradient fell back to the host calc_grad(), which is #ifdef __SEISCL__
 * and a no-op stub in the CUDA build -- so a viscoelastic gradient came back
 * identically zero under CUDA, silently, and SeisCL.torch (CUDA-only) could
 * not do viscoelastic FWI at all. back_prop_type=1 is not an alternative: it
 * rejects L>0, because reverse-time reconstruction of a dissipative medium is
 * unconditionally unstable.
 *
 * A separate file rather than an #if branch inside grad_dft2D.cl, because
 * prog_args_list() (clprogram.c) parses the *raw* kernel signature text for
 * argument names before any preprocessing. Arguments guarded by #if would
 * still be listed and bound, desynchronising every argument index after them.
 * Same reason grad_dft2D_SH.cl is its own file.
 *
 * Transcribed from calc_grad()'s ND==2, L>0 block, which stays the reference
 * oracle (SEISCL_DFT_HOST=1 / SEISCL_DFT_CHECK=1) -- on an OpenCL build,
 * since that host path does not exist under CUDA.
 *
 * Conventions match grad_dft2D.cl: everything in double, one work item per
 * model cell, scalar padded extents NZS/NXS, the FP16 wavefield scaling undone
 * with src_scale/res_scale/par_scale, and the *internal* (M, mu, rho, taup,
 * taus) gradient emitted -- chain_rule_par_type() applies the parameterization
 * on the host.
 *
 * The shear stress sxz is driven by the staggered muipkp/tausipkp, not the
 * cell-centred mu/taus, so its correlation's coefficients are evaluated at
 * that staggered position and its gradient stored there (gradmuipkp,
 * gradtausipkp), exactly as grad_dft2D.cl already does for its elastic c[2].
 * Likewise the two velocity correlations go to rip/rkp rather than a
 * cell-centred gradrho. average_grad_transpose() folds all four back onto
 * the cell-centred mu/rho/taus. This closes the same material-averaging gap
 * that grad_dft3D.cl's elastic case had (notes/3d-gradient-findings.md,
 * "Item 6") for the viscoelastic 2D path.
 */

#ifdef __OPENCL_VERSION__
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

/* Scalar padded extents -- not NZ/NX, which are halved on the fastest axis
 * when FP16>0. See grad_dft2D.cl. */
#define NZM (NZS - 2*FDOH)
#define NXM (NXS - 2*FDOH)
#define NPAD (NXS*NZS)
#define indf(f,i,k) ((f)*NPAD + ((i)+FDOH)*NZS + ((k)+FDOH))
/* Memory-variable spectra carry an extra mechanism axis, laid out
 * f -> l -> x -> z (calc_grad.c's indL). */
#define indr(f,l,i,k) ((f)*NPAD*LVE + (l)*NPAD + ((i)+FDOH)*NZS + ((k)+FDOH))

/* Scalar half load for the parameter buffers when FP16>1 -- see grad_dft2D.cl
 * for why this is not __pprec/__pconv. */
#if FP16>1
    #define PARARG half
    #ifdef __OPENCL_VERSION__
        #define PARCONV(x) (x)
    #else
        #define PARCONV(x) __half2float(x)
    #endif
#else
    #define PARARG float
    #define PARCONV(x) (x)
#endif

#ifdef __OPENCL_VERSION__
    #define COSPIF(x) cospi(x)
    #define SINPIF(x) sinpi(x)
#else
    #define COSPIF(x) cospif(x)
    #define SINPIF(x) sinpif(x)
#endif

/* itreal(a,b) = Re(conj(a)*i*b), the form <sigma~, dt sigma> needs (dt <-> i*w).
 * The eq. (26a) source term <sigma~, s> has no time derivative and so needs the
 * plain Re(conj(a)*b). */
LFUNDEF double rreal(float2 a, float2 b)
{
    return (double)a.x*(double)b.x + (double)a.y*(double)b.y;
}

LFUNDEF double itreal(float2 a, float2 b)
{
    return (double)a.y*(double)b.x - (double)a.x*(double)b.y;
}

/* calc_grad.c's cl_rm: the memory-variable correlation. */
/* calc_grad.c's cl_rm: Re(conj(a)*(tausig + 1/(i*w))*b), i.e. <r~, tausig*r + R>
 * with R the alternative memory variable dt(R) = r (thesis eq. 3.16). That IS
 * A2b's <R~, (1+tausig*dt)r> integrated by parts, using r~ = -dt(R~)
 * (thesis eq. 3.33) -- so the operator itself was never wrong.
 *
 * What was wrong is the DISCRETIZATION. The memory variables are advanced by
 * CRANK-NICOLSON (thesis eq. 2.47), not by the leapfrog centred differences
 * the stresses and velocities use, and CN is the bilinear (Tustin) transform:
 *     i*w  <->  i*(2/dt)*tan(w*dt/2),
 * so the discrete integral is
 *     1/(i*w)  <->  -i*(dt/2)*cot(w*dt/2).
 * That is PURELY IMAGINARY -- CN introduces no real part -- so only 1/w is
 * replaced and tausig is untouched. (An earlier attempt used the inverse of
 * the leapfrog forward-difference operator instead, which does carry a real
 * part, and made taup/taus worse: interior 1.4436 -> 1.9555.)
 *
 * The leapfrog variables keep their own symbol (see sdt/s2dt in the d-terms):
 * two discretizations, two symbols. */
LFUNDEF double rmreal(float2 a, float2 b, double tausig, double w)
{
    double th  = 0.5*w*(double)DT;
    double iwd = 0.5*(double)DT*cos(th)/sin(th);   /* discrete 1/w */
    return tausig*((double)a.x*(double)b.x + (double)a.y*(double)b.y)
         + ((double)a.x*(double)b.y - (double)a.y*(double)b.x)*iwd;
}

/* calc_grad.c's cl_integral: divide the spectrum by i*w. */
/* calc_grad.c's cl_integral: a/(i*w). Crank-Nicolson's discrete integral is
 * -i*(dt/2)*cot(w*dt/2) -- same form, warped frequency, no real part. See
 * rmreal above. */
/* The memory variable enters the stress as the AVERAGE (r^n + r^{n+1})/2 (see
 * update_s2D.cl: DT2*sum(r) is added both before and after the update), whose
 * symbol is
 *     (1+z)/2 = cos(th)*e^{-i*th},   th = w*dt/2,  z = e^{-i*w*dt}
 * while savefreqs DFTs r at INTEGER steps and therefore stores plain R. The
 * stored spectrum has to be corrected by that factor before it is correlated.
 * SEISCL_HALFSTEP_SGN flips the sign of the phase for the time-reversed field. */
#ifndef HSGN
#define HSGN (-1.0)
#endif
#define ADJSUB 4
LFUNDEF float2 halfstep(float2 a, double w, double sgn)
{
    double th = 0.5*w*(double)DT;
    double cr = cos(th)*cos(th);
    double ci = sgn*sin(th)*cos(th);
    float2 o;
    o.x = (float)((double)a.x*cr - (double)a.y*ci);
    o.y = (float)((double)a.x*ci + (double)a.y*cr);
    return o;
}

LFUNDEF float2 integ(float2 a, double w)
{
    double th  = 0.5*w*(double)DT;
    double iwd = 0.5*(double)DT*cos(th)/sin(th);   /* discrete 1/w */
    float2 o;
    o.x = (float)((double)a.y*iwd);
    o.y = (float)(-(double)a.x*iwd);
    return o;
}

/* grad_coefvisc_1's c[2]/c[5]/c[10]/c[13] group -- the shear-stress
 * correlation's own coefficients -- depends only on mu and taus, evaluated
 * at the staggered muipkp/tausipkp rather than the cell-centred ones. See
 * calc_grad.c's shear_stag_coef, which this mirrors exactly. */
LFUNDEF void shear_stag_coef(double mu_s, double taus_s, double al, double L,
                              double *c2, double *c5, double *c10, double *c13)
{
    *c2=0.0; *c5=0.0; *c10=0.0; *c13=0.0;
    if (mu_s>=1.0){
        if (L>0.0 && taus_s!=0.0){
            double Lst  = 1.0+L*taus_s;
            double ist  = 1.0+al*taus_s;
            double imu2 = 1.0/(mu_s*mu_s);
            *c2  = ist*imu2/Lst;
            *c5  = ist*imu2/taus_s;
            *c10 = (L-al)/(mu_s*Lst*Lst);
            *c13 = 1.0/(mu_s*taus_s*taus_s);
        } else {
            *c2 = 1.0/(mu_s*mu_s);
        }
    }
}

FUNDEF void calc_grad_dft(GLOBARG float * gradfreqsn,
                          GLOBARG float * FL,
                          GLOBARG PARARG * M,
                          GLOBARG PARARG * mu,
                          GLOBARG PARARG * rho,
                          GLOBARG PARARG * taup,
                          GLOBARG PARARG * taus,
                          GLOBARG PARARG * muipkp,
                          GLOBARG PARARG * tausipkp,
                          GLOBARG float * gradM,
                          GLOBARG float * gradmu,
                          GLOBARG float * gradrho,
                          GLOBARG float * gradtaup,
                          GLOBARG float * gradtaus,
                          GLOBARG float * gradmuipkp,
                          GLOBARG float * gradrip,
                          GLOBARG float * gradrkp,
                          GLOBARG float * gradtausipkp,
                          GLOBARG float2 * fvx_f,
                          GLOBARG float2 * fvz_f,
                          GLOBARG float2 * fsxx_f,
                          GLOBARG float2 * fszz_f,
                          GLOBARG float2 * fsxz_f,
                          GLOBARG float2 * frxx_f,
                          GLOBARG float2 * frzz_f,
                          GLOBARG float2 * frxz_f,
                          GLOBARG float2 * fvx,
                          GLOBARG float2 * fvz,
                          GLOBARG float2 * fsxx,
                          GLOBARG float2 * fszz,
                          GLOBARG float2 * fsxz,
                          GLOBARG float2 * frxx,
                          GLOBARG float2 * frzz,
                          GLOBARG float2 * frxz,
                          GLOBARG float * src,
                          GLOBARG float * src_pos,
                          int nsrc,
                          int src_scale,
                          int res_scale,
                          int par_scale)
{

    #ifdef __OPENCL_VERSION__
    int gid = get_global_id(0);
    #else
    int gid = blockIdx.x*blockDim.x + threadIdx.x;
    #endif

    if (gid >= NXM*NZM)
        return;

    int i = gid/NZM;
    int k = gid - i*NZM;
    int f, l;

    /* Undo the internal non-dimensionalization; the coefficients below are in
     * physical units. taup/taus are dimensionless and are not scaled. */
    double s2    = pow(2.0, -(double)par_scale);
    double dhdt  = (double)DH/(double)DT;
    double lrho  = (double)PARCONV(rho[gid]);
    double rho_p = (lrho!=0.0) ? (1.0/lrho)*((double)DT/(double)DH)*s2 : 0.0;
    double M_p   = (double)PARCONV(M[gid])*dhdt*s2;
    double mu_p  = (double)PARCONV(mu[gid])*dhdt*s2;
    double taup_p = (double)PARCONV(taup[gid]);
    double taus_p = (double)PARCONV(taus[gid]);
    /* sxz's own staggered mu/taus -- see the file header. */
    double muipkp_p = (double)PARCONV(muipkp[gid])*dhdt*s2;
    double tausipkp_p = (double)PARCONV(tausipkp[gid]);

    double dftdf  = 1.0/((double)NTNYQ*(double)DT*(double)DTNYQ);
    double dftnorm = (double)NTNYQ*(double)DTNYQ;

    /* FP16>0 keeps the wavefield in scaled units -- see grad_dft2D.cl. The
     * memory variables are stresses and carry no extra scaler, so they take
     * the same stress-stress factor. */
    double sc_ss = pow(2.0, -(double)src_scale - (double)res_scale);
    double sc_vv = sc_ss*pow(2.0, 2.0*(double)par_scale);

    const double NDd = (double)ND;
    const double Ld  = (double)LVE;
    /* calc_grad.c sets al=0 unconditionally (its only assignment), so every
     * (1+al*tau) factor in grad_coefvisc_1 is 1. Kept named rather than
     * folded away so the expressions stay comparable with the host. */
    /* The GSLS phase-velocity normalization. M()/mu() (assign_modeling_case.c)
     * divide the stored moduli by (1 + alpha*tau) so that the phase velocity
     * at f0 equals the vp/vs the user supplied -- the elastic convention. The
     * gradient with respect to tau at fixed vp therefore has to carry that
     * dependence, and it enters the coefficients as calc_grad.c's `al`:
     *
     *     al = sum_l r^2/(1+r^2),   r = f0/FL[l]
     *
     * It is NOT zero. calc_grad.c initialises `al=0` and then accumulates
     * into it a few lines later, which is easy to miss; hardcoding 0 here
     * scaled the c[8]/c[10]/c[11]/c[12] group -- i.e. gradtaup and gradtaus --
     * by exactly (1-al), verified against the host oracle at f0/FL = 0.5, 1
     * and 2. */
    double al = 0.0;
    for (l=0; l<LVE; l++){
        double r = (double)FREQ0/(double)FL[l];
        al += r*r/(1.0 + r*r);
    }
    /* EXPERIMENT (exp/visco-paper-M): GJI 2017 Appendix A is written for the
     * paper's moduli M = rho vp^2 and mu = rho vs^2; SeisCL stores them
     * divided by (1 + alpha tau) (phase velocity at f0). */
    M_p      *= (1.0 + al*taup_p);
    mu_p     *= (1.0 + al*taus_p);
    muipkp_p *= (1.0 + al*tausipkp_p);

    /* grad_coefvisc_1: the *internal* (M, mu, taup, taus) coefficients, i.e.
     * grad_coefvisc_0 with the parameterization chain rule factored out.
     * c[16..23] do not exist here -- chain_rule_par_type() derives the density
     * contribution from gradM/gradmu instead. */
    double f1 = NDd*M_p*(1.0+Ld*taup_p)*(1.0+al*taus_p)
              - 2.0*(NDd-1.0)*mu_p*(1.0+Ld*taus_p)*(1.0+al*taup_p);
    double f2 = NDd*M_p*taup_p*(1.0+al*taus_p)
              - 2.0*(NDd-1.0)*mu_p*taus_p*(1.0+al*taup_p);
    double fact1 = f1*f1;
    double fact2 = f2*f2;

    double c0=0.0,c1=0.0,c3=0.0,c4=0.0,c6=0.0,c7=0.0;
    double c8=0.0,c9=0.0,c11=0.0,c12=0.0,c14=0.0,c15=0.0;

    /* sxz's own coefficients (c2/c5/c10/c13 in the host naming), evaluated at
     * muipkp_p/tausipkp_p rather than the cell-centred mu_p/taus_p above. */
    double c2xz,c5xz,c10xz,c13xz;
    shear_stag_coef(muipkp_p, tausipkp_p, al, Ld, &c2xz, &c5xz, &c10xz, &c13xz);

    int live = (rho_p>0.0) && (fact1>0.0) && (fact2>0.0) && (mu_p>=1.0)
               && (taus_p!=0.0) && (taup_p!=0.0);
    if (live){
        double ipt = 1.0+al*taup_p;
        double ist = 1.0+al*taus_p;
        double Lst = 1.0+Ld*taus_p;
        double imu2 = 1.0/(mu_p*mu_p);

        c0  = (1.0+Ld*taup_p)*ipt*ist*ist/fact1;
        c1  = taup_p*ipt*ist*ist/fact2;
        c3  = (NDd+1.0)/3.0*Lst*ist*ipt*ipt/fact1;
        c4  = ist*imu2/(2.0*NDd*Lst);
        c6  = (NDd+1.0)/3.0*taus_p*ist*ipt*ipt/fact2;
        c7  = ist*imu2/(2.0*NDd*taus_p);

        c8  = M_p*(Ld-al)*ist*ist/fact1;
        c9  = M_p*ist*ist/fact2;
        c11 = (NDd+1.0)/3.0*mu_p*(Ld-al)*ipt*ipt/fact1;
        c12 = (Ld-al)/(2.0*NDd*mu_p*Lst*Lst);
        c14 = (NDd+1.0)/3.0*mu_p*ipt*ipt/fact2;
        c15 = 1.0/(2.0*NDd*mu_p*taus_p*taus_p);

    }

    /* Which source, if any, sits in this cell (eq. 26a source term). */
    /* A FORCE source is the mirror case: velocity block only, so it
     * corrects d8x/d8y/d8z (hence the STAGGERED buoyancy slots) and
     * leaves every stress correlation alone. The two are mutually
     * exclusive. Types index kernel_sources()'s src_names[] =
     * {vx,vy,vz,p,...}; 100 is the "p" trans_var. */
    int ssrc = -1, sstype = -1;
    for (int q=0; q<nsrc; q++){
        int st = (int)src_pos[4+5*q];
        if ((st==100 || st==0 || st==1 || st==2)
            && (int)(src_pos[0+5*q]/DH)==i
            && (int)(src_pos[2+5*q]/DH)==k){
            ssrc = q; sstype = st; break;
        }
    }

    double GM=0.0, Gmu=0.0, Gtaup=0.0, Gtaus=0.0;
    double Gmuipkp=0.0, Grip=0.0, Grkp=0.0, Gtausipkp=0.0;

    for (f=0; f<NFREQS; f++){

        double w = 2.0*3.14159265358979323846*dftdf*(double)gradfreqsn[f];
        /* Exact discrete equivalent of BACK_PROP_TYPE==1's quadrature.
         *
         * bpt1 accumulates sum_t phi(t)*[psi(t) - psi(t+1)], i.e. it pairs the
         * forward field at an integer step against an adjoint INCREMENT
         * spanning t->t+1. Shifting psi by one sample multiplies its spectrum
         * by exp(i*w*dt), so the exact frequency-domain equivalent carries
         *     1 - exp(-i*w*dt) = 2*sin^2(w*dt/2) + i*sin(w*dt),
         * which is sdt*itreal(.) + s2dt*rreal(.) below.
         *
         * Using a plain `w` instead keeps only the imaginary half and
         * mis-scales it: it is the CONTINUUM derivative, not the scheme's. The
         * dropped rreal term is O(w*dt) relative -- 41% of the itreal term at
         * 125 Hz for dt=1e-3 -- and being FIRST order it does not vanish under
         * refinement the way a symbol error would. It showed up as a large
         * error confined to source cells, where the field is impulsive and the
         * two halves nearly cancel: measured src/bpt1 = 1.4054 (2D force) and
         * 0.8040 (3D pressure), both halving exactly when dt was halved. */
        double wdt  = w*(double)DT;
        double sdt  = sin(wdt)/(double)DT;
        double s2dt = 2.0*sin(0.5*wdt)*sin(0.5*wdt)/(double)DT;
        int id = indf(f,i,k);

        float2 Fxx = fsxx_f[id], Fzz = fszz_f[id], Fxz = fsxz_f[id];
        float2 Axx = fsxx[id],   Azz = fszz[id],   Axz = fsxz[id];

        double d1=0.0, d5=0.0, d7=0.0;

        for (l=0; l<LVE; l++){
            int il = indr(f,l,i,k);
            /* tausig = 1/(2*pi*FL[l]), calc_grad.c's tausigl. */
            double tausig = 1.0/(2.0*3.14159265358979323846*(double)FL[l]);

            float2 Rxx_f = halfstep(frxx_f[il], w, HSGN);
            float2 Rzz_f = halfstep(frzz_f[il], w, HSGN);
            float2 Rxz_f = halfstep(frxz_f[il], w, HSGN);
            float2 Rxx_a = frxx[il],   Rzz_a = frzz[il],   Rxz_a = frxz[il];

            /* The stored stress spectrum still contains the memory-variable
             * contribution; each mechanism's integral is subtracted off,
             * cumulatively over l, before the elastic-form dots below. The
             * host does this in place in its own buffers; locals here. */
            float2 ixx_f = integ(Rxx_f, w), izz_f = integ(Rzz_f, w);
            float2 ixz_f = integ(Rxz_f, w);
#if ADJSUB==2 || ADJSUB==3   /* EXPERIMENT: half-step on the adjoint memory variables in sigma~' only */
            float2 ixx_a = integ(halfstep(Rxx_a, w, ADJSUB==2 ? -1.0 : 1.0), w);
            float2 izz_a = integ(halfstep(Rzz_a, w, ADJSUB==2 ? -1.0 : 1.0), w);
            float2 ixz_a = integ(halfstep(Rxz_a, w, ADJSUB==2 ? -1.0 : 1.0), w);
#else
            float2 ixx_a = integ(Rxx_a, w), izz_a = integ(Rzz_a, w);
            float2 ixz_a = integ(Rxz_a, w);
#endif
#if ADJSUB==1               /* EXPERIMENT: no adjoint subtraction */
            ixx_a.x = ixx_a.y = izz_a.x = izz_a.y = ixz_a.x = ixz_a.y = 0.0f;
#endif
#if ADJSUB==4               /* EXPERIMENT: R~ = -integ(r~) (thesis eq. 3.33): sigma~' = sigma~ + integ(r~) */
            ixx_a.x = -ixx_a.x; ixx_a.y = -ixx_a.y; izz_a.x = -izz_a.x; izz_a.y = -izz_a.y;
            ixz_a.x = -ixz_a.x; ixz_a.y = -ixz_a.y;
#endif
            Fxx.x -= ixx_f.x; Fxx.y -= ixx_f.y;
            Fzz.x -= izz_f.x; Fzz.y -= izz_f.y;
            Fxz.x -= ixz_f.x; Fxz.y -= ixz_f.y;
            Axx.x -= ixx_a.x; Axx.y -= ixx_a.y;
            Azz.x -= izz_a.x; Azz.y -= izz_a.y;
            Axz.x -= ixz_a.x; Axz.y -= ixz_a.y;

            float2 Rpp_f, Rpp_a, Rmm_f, Rmz_f;
            Rpp_f.x = Rxx_f.x + Rzz_f.x;  Rpp_f.y = Rxx_f.y + Rzz_f.y;
            Rpp_a.x = Rxx_a.x + Rzz_a.x;  Rpp_a.y = Rxx_a.y + Rzz_a.y;
            Rmm_f.x = Rxx_f.x - Rzz_f.x;  Rmm_f.y = Rxx_f.y - Rzz_f.y;
            Rmz_f.x = Rzz_f.x - Rxx_f.x;  Rmz_f.y = Rzz_f.y - Rxx_f.y;

            d1 += sc_ss*rmreal(Rpp_a, Rpp_f, tausig, w)/dftnorm;
            d5 += sc_ss*rmreal(Rxz_a, Rxz_f, tausig, w)/dftnorm;
            d7 += sc_ss*(rmreal(Rxx_a, Rmm_f, tausig, w)
                       + rmreal(Rzz_a, Rmz_f, tausig, w))/dftnorm;
        }
        double d6 = d1;

        float2 Fpp, App, Fmm, Fmz;
        /* S(w): transform of the injected source, savefreqs' convention.
         * See grad_dft2D.cl for the derivation and why the two uses below take
         * DIFFERENT weights. */
        /* A force source goes into vx/vy/vz, stored in units 2^(src_scale -
         * par_scale) (kernel_sources): its amplitude carries that shift too. */
        int vshift = (sstype>=0 && sstype<=2) ? par_scale : 0;
        float2 S; S.x = 0.0f; S.y = 0.0f;
        /* Sd: the same transform on the samples savefreqs keeps (t >= TMIN,
         * every DTNYQ steps). It restores the source in a FIELD spectrum,
         * which savefreqs sampled; S (every step) is the eq. (26a) source
         * term. With DTNYQ>1, restoring with S added DTNYQ times the missing
         * increment: test_dft_osamp_convergence errors of 1.45 (DTNYQ-1). */
        float2 Sd; Sd.x = 0.0f; Sd.y = 0.0f;
        if (ssrc>=0){
            for (int t=0; t<NT; t++){
                float ang = 2.0f*gradfreqsn[f]*(float)(t-TMIN)
                            /((float)NTNYQ*(float)DTNYQ);
                #if FP16==0
                float amp = DT*src[ssrc*NT+t];
                #elif defined(__OPENCL_VERSION__)
                float amp = ldexp(DT*src[ssrc*NT+t], src_scale - vshift);
                #else
                float amp = scalbnf(DT*src[ssrc*NT+t], src_scale - vshift);
                #endif
                S.x +=  amp*COSPIF(ang);
                S.y += -amp*SINPIF(ang);
                if (t>=TMIN && (t-TMIN)%DTNYQ==0){
                    Sd.x +=  amp*COSPIF(ang);
                    Sd.y += -amp*SINPIF(ang);
                }
            }
        }

        Fpp.x = Fxx.x + Fzz.x;  Fpp.y = Fxx.y + Fzz.y;
        /* savefreqs runs BEFORE the source injection (time_stepping.c), so the
         * stored forward spectrum lacks this step's source while
         * BACK_PROP_TYPE==1 correlates the field after it. Restore it with
         * savefreqs' own per-sample FIELD weight DT*DTNYQ -- a different
         * scaling from S's use in the eq. (26a) term below, where S is the
         * source as a RATE. Only the trace is affected. */
        if (sstype==100){
            Fpp.x += (float)((double)DT*(double)DTNYQ)*Sd.x;
            Fpp.y += (float)((double)DT*(double)DTNYQ)*Sd.y;
        }
        App.x = Axx.x + Azz.x;  App.y = Axx.y + Azz.y;
        Fmm.x = Fxx.x - Fzz.x;  Fmm.y = Fxx.y - Fzz.y;
        Fmz.x = Fzz.x - Fxx.x;  Fmz.y = Fzz.y - Fxx.y;

        /* P1 with the eq. (26a) bracket intact: <sigma~, dt sigma - s>.
         * d0 also feeds gradtaup (c1taup) and gradtaus (c2taus) via d3,
         * exactly as A1c/A1e reuse P1, so they are corrected too. */
        double d0 = sc_ss*((sdt*itreal(App, Fpp) + s2dt*rreal(App, Fpp)) - (sstype==100 ? rreal(App, S) : 0.0))/dftnorm;
        double d2 = sc_ss*(sdt*itreal(Axz, Fxz) + s2dt*rreal(Axz, Fxz))/dftnorm;
        double d3 = d0;
        double d4 = sc_ss*((sdt*itreal(Axx, Fmm) + s2dt*rreal(Axx, Fmm))
                     + (sdt*itreal(Azz, Fmz) + s2dt*rreal(Azz, Fmz)))/dftnorm;
        /* vx sits at rip, vz at rkp: different parameters, so kept apart
         * rather than summed, same as grad_dft2D.cl. */
        /* Velocity block: a FORCE source's eq. (26a) term, mirroring the
         * trace above. savefreqs omits the injection here too, so the forward
         * velocity spectrum gets the source restored with the FIELD weight
         * DT*DTNYQ (kernel_sources() adds `amp` straight into vx/vy/vz, with
         * no material factor), and the eq. (26a) term itself is the
         * rate-weighted rreal. dJ/drho has no c-factor (A1a). Each component
         * feeds its own STAGGERED buoyancy slot, which is what lets
         * average_grad_transpose() apply the averaging Jacobian. */
        float2 Fvx = fvx_f[id], Avx = fvx[id];
        float2 Fvz = fvz_f[id], Avz = fvz[id];
        if (sstype==0){ Fvx.x += (float)((double)DT*(double)DTNYQ)*Sd.x; Fvx.y += (float)((double)DT*(double)DTNYQ)*Sd.y; }
        if (sstype==2){ Fvz.x += (float)((double)DT*(double)DTNYQ)*Sd.x; Fvz.y += (float)((double)DT*(double)DTNYQ)*Sd.y; }
        double d8x = sc_vv*((sdt*itreal(Avx, Fvx) + s2dt*rreal(Avx, Fvx))
                     - (sstype==0 ? rreal(Avx, S) : 0.0))/dftnorm;
        double d8z = sc_vv*((sdt*itreal(Avz, Fvz) + s2dt*rreal(Avz, Fvz))
                     - (sstype==2 ? rreal(Avz, S) : 0.0))/dftnorm;

        GM   += -c0*d0 + c1*d1;
        Gmu  += c3*d3 - c4*d4 - c6*d6 + c7*d7;
        Gmuipkp += -c2xz*d2 + c5xz*d5;
        Gtaup+= -c8*d0 + c9*d1;
        Gtaus+= c11*d3 - c12*d4 - c14*d6 + c15*d7;
        Gtausipkp += -c10xz*d2 + c13xz*d5;
        Grip += -d8x;
        Grkp += -d8z;
    }

    /* gradrho/gradmu get no shear or velocity correlation at all: those
     * physics act at the staggered rip/rkp and muipkp positions, filled
     * above and folded back onto the cell-centred parameters by
     * average_grad_transpose() -- the same split grad_dft2D.cl already does
     * for its elastic case. */
    gradM[gid]    += (float)GM;
    gradmu[gid]   += (float)Gmu;
    gradtaup[gid] += (float)Gtaup;
    gradtaus[gid] += (float)Gtaus;
    gradmuipkp[gid]   += (float)Gmuipkp;
    gradtausipkp[gid] += (float)Gtausipkp;
    gradrip[gid] += (float)Grip;
    gradrkp[gid] += (float)Grkp;
}
