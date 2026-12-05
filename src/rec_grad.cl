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
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with SeisCL. See file COPYING and/or
 * <http://www.gnu.org/licenses/gpl-3.0.html>.
 --------------------------------------------------------------------------*/

/* Residual terms of the gradient at the receiver cells (BACK_PROP_TYPE 1; storage from header_vec.cl).

   The adjoint kernels accumulate the gradient in the summation-by-parts form,
   forward field x the adjoint increment; at a receiver cell the increment also
   holds the residual injected this step, which their own increment misses. These
   terms used to be computed in update_adjv / update_adjs by a loop over all the
   receivers IN EVERY CELL at every time step: with 196 receivers in 2-D, 115 s
   for update_adjv against 1 s without. Here: one work-item per receiver. Two
   receivers can share a cell; to avoid a write race without atomics, only the
   first receiver of a cell (lowest index) does work, and it adds the terms of
   every receiver of that cell in increasing index order (table reccell, see
   REC_OWNER), the order of the former one-work-item loop: the result is
   bit-identical to it.

   rec_grad_v runs at the start of the adjoint step, before update_adjs: the
   forward velocity is still v(t+1) (the velocity recorded by the residual of this
   step), as (vx+fvx) was in update_adjv:   gradrip += -v(t+1) * res.
   rec_grad_s runs after update_adjs, which has just rebuilt the forward stresses
   to s(t), as in update_adjs:  dM = c1 * trace(s) * res; gradM -= dM; gradmu += a dM.
   The rows under a stress-image free surface computed in the direct form by
   surface_grad (which already holds the residual) are skipped. */

#ifndef SURFROWS
#define SURFROWS (FDOH+1)
#endif

#if ND==3
#define INDV(z,y,x) ((x)*NY*NZS+(y)*NZS+(z))
#define INDP(z,y,x) (((x)-FDOH)*(NY-2*FDOH)*(NZS-2*FDOH)+((y)-FDOH)*(NZS-2*FDOH)+((z)-FDOH))
#else
#define INDV(z,y,x) ((x)*NZS+(z))
#define INDP(z,y,x) (((x)-FDOH)*(NZS-2*FDOH)+((z)-FDOH))
#endif


/* Cell (k, j, i) of receiver g, padded indices of this subdomain (x shifted by
   OFFSET, the first x cell of the subdomain; 0 with one device and process). */
#if ND==3
#define REC_CELL(g, k, j, i) do{ i = (int)(rec_pos[0+8*(g)]/DH)+FDOH-OFFSET; \
                                 j = (int)(rec_pos[1+8*(g)]/DH)+FDOH; \
                                 k = (int)(rec_pos[2+8*(g)]/DH)+FDOH; } while(0)
#else
#define REC_CELL(g, k, j, i) do{ i = (int)(rec_pos[0+8*(g)]/DH)+FDOH-OFFSET; j = 0; \
                                 k = (int)(rec_pos[2+8*(g)]/DH)+FDOH; } while(0)
#endif

/* This work-item's receiver g0, and whether it owns its cell: it returns if g0
   is past the last receiver, outside this subdomain (domain decomposition along
   x), or if it is not the first receiver of its cell. The owner then follows
   reccell (kernel_reccells, written once per shot: [2g] first of its cell,
   [2g+1] next receiver of the cell or -1) through the receivers of its cell in
   increasing index order. Until 2026-12-04 every work-item searched all the
   receivers of lower index at every step: O(nrec^2) per step, 4.6 s of an
   8.6 s gradient with 10000 receivers (notes dup-receivers.md). */
#ifdef __OPENCL_VERSION__
#define REC_GID get_global_id(0)
#else
#define REC_GID (blockIdx.x*blockDim.x + threadIdx.x)
#endif
#define REC_OWNER(g0, k0, j0, i0) \
    int g0 = REC_GID; \
    if (g0 >= nrec) return; \
    int k0, j0, i0; \
    REC_CELL(g0, k0, j0, i0); \
    if (i0<FDOH || i0>NX-FDOH-1) return; \
    if (!reccell[2*g0]) return;

FUNDEF void rec_grad_v(GLOBARG STO *vx,        GLOBARG STO *vy,        GLOBARG STO *vz,
                       GLOBARG float *vxout,   GLOBARG float *vyout,   GLOBARG float *vzout,
                       GLOBARG float *rec_pos, int nrec,               int nt,
                       GLOBARG int *reccell,
                       GLOBARG float *taper,
                       GLOBARG float *gradrip, GLOBARG float *gradrjp, GLOBARG float *gradrkp,
                       int src_scale,          int res_scale, int par_scale)
{
#if GRADOUT==1 && VELOUT==1
    REC_OWNER(g0, k0, j0, i0)
    for (int g=g0; g>=0; g=reccell[2*g+1]){
        int k, j, i;
        REC_CELL(g, k, j, i);
        if (k!=k0 || j!=j0 || i!=i0) continue;
        #if FREESURF==1
        if (k-FDOH < FDOH) continue;          /* direct form (surface_grad) */
        #endif
        /* v(t+1) without the taper of this step: the residual measures the
           recorded velocity, the update before the taper is what the
           summation form pairs (v_old / taper in update_adjv). */
        float gt = 1.0f;
        #if ABS_TYPE==2
        #if FREESURF==0
        if (k-FDOH<NAB) gt*=taper[k-FDOH];
        #endif
        if (k>NZS-NAB-FDOH-1) gt*=taper[NZS-FDOH-k-1];
        #if ND==3
        if (j-FDOH<NAB) gt*=taper[j-FDOH];
        if (j>NY-NAB-FDOH-1) gt*=taper[NY-FDOH-j-1];
        #endif
        /* x layers only in the first and last subdomains */
        if (DEVID==0 && MYLOCALID==0 && i-FDOH<NAB) gt*=taper[i-FDOH];
        if (DEVID==NUM_DEVICES-1 && MYLOCALID==NLOCALP-1 && i>NX-NAB-FDOH-1) gt*=taper[NX-FDOH-i-1];
        #endif
        int iv = INDV(k,j,i), ip = INDP(k,j,i);
        #if VXOUT==1
        gradrip[ip] += GSCALE(-ldf(vx, iv)/gt * pow2s(vxout[NT*g+nt], res_scale));
        #endif
        #if VYOUT==1 && ND==3
        gradrjp[ip] += GSCALE(-ldf(vy, iv)/gt * pow2s(vyout[NT*g+nt], res_scale));
        #endif
        #if VZOUT==1
        gradrkp[ip] += GSCALE(-ldf(vz, iv)/gt * pow2s(vzout[NT*g+nt], res_scale));
        #endif
    }
#endif
}

FUNDEF void rec_grad_s(GLOBARG STO *sxx,       GLOBARG STO *syy,       GLOBARG STO *szz,
                       GLOBARG STO *sxz,       GLOBARG STO *sxy,       GLOBARG STO *syz,
                       GLOBARG float *pout,    GLOBARG float *rec_pos, int nrec,
                       GLOBARG int *reccell,
                       GLOBARG float *sxxout,  GLOBARG float *syyout,  GLOBARG float *szzout,
                       GLOBARG float *sxzout,  GLOBARG float *sxyout,  GLOBARG float *syzout,
                       int nt,                 GLOBARG STO *M,         GLOBARG STO *mu,
                       GLOBARG STO *muipkp,    GLOBARG STO *muipjp,    GLOBARG STO *mujpkp,
                       GLOBARG float *gradM,   GLOBARG float *gradmu,
                       GLOBARG float *gradmuipkp, GLOBARG float *gradmuipjp,
                       GLOBARG float *gradmujpkp,
                       int src_scale,          int res_scale, int par_scale)
{
#if GRADOUT==1 && (PRESOUT==1 || SOUT>0)
    REC_OWNER(g0, k0, j0, i0)
    for (int g=g0; g>=0; g=reccell[2*g+1]){
        int k, j, i;
        REC_CELL(g, k, j, i);
        if (k!=k0 || j!=j0 || i!=i0) continue;
        #if FREESURF==1
        if (k-FDOH < SURFROWS) continue;      /* direct form (surface_grad) */
        #endif
        int iv = INDV(k,j,i), ip = INDP(k,j,i);
        float lM = ldf(M, ip), lmu = ldf(mu, ip);
        #if ND==3
        float den = 3.0f*lM-4.0f*lmu;
        #else
        float den = 2.0f*lM-2.0f*lmu;
        #endif
        #if PRESOUT==1
        {
        float res = pow2s(pout[NT*g+nt], res_scale);
        #if ND==3
        float c1 = (den!=0.0f) ? 1.0f/(den*den) : 0.0f;
        float dM = c1*(ldf(sxx, iv)+ldf(syy, iv)+ldf(szz, iv))*res;
        gradM[ip]  += GSCALE(-dM);
        gradmu[ip] += GSCALE(4.0f/3.0f*dM);
        #else
        float c1 = (den!=0.0f) ? 1.0f/(den*den) : 0.0f;
        float dM = c1*(ldf(sxx, iv)+ldf(szz, iv))*res;
        gradM[ip]  += GSCALE(-dM);
        gradmu[ip] += GSCALE(dM);
        #endif
        }
        #endif
        #if SOUT>0
        /* Stress receivers (kernel_residuals): the adjoint source of a residual
           R of stress c is C e_c Rt, Rt = R/md (md: the modulus res_scale
           scaled it by, g = M for a normal stress, the node's shear modulus
           for a shear stress). Its term, as the pressure's above, is
           -eps^T (dC/dm) e_c Rt with eps the forward strain of the cell:
             normal c: gradM -= theta Rt, gradmu += 2 (theta - eps_c) Rt,
                       theta = trace(s)/den, eps_c = (s_c - (M-2mu) theta)/(2mu);
             shear c:  gradmu_node -= s_c/mu_node Rt. */
        {
            #if ND==3
            float tr = ldf(sxx, iv)+ldf(syy, iv)+ldf(szz, iv);
            #else
            float tr = ldf(sxx, iv)+ldf(szz, iv);
            #endif
            float th = (den!=0.0f) ? tr/den : 0.0f;
            float lam = lM-2.0f*lmu;
            float iM = (lM!=0.0f) ? 1.0f/lM : 0.0f;
            #define REC_NORMAL(sname, outname) { \
                float Rt = pow2s(outname[NT*g+nt], res_scale)*iM; \
                float ec = (lmu!=0.0f) ? (ldf(sname, iv)-lam*th)/(2.0f*lmu) : th/(float)NDIM; \
                gradM[ip]  += GSCALE(-th*Rt); \
                gradmu[ip] += GSCALE(2.0f*(th-ec)*Rt); }
            #define REC_SHEAR(sname, outname, mname, gname) { \
                float lm = ldf(mname, ip); \
                if (lm!=0.0f){ \
                    float Rt = pow2s(outname[NT*g+nt], res_scale)/lm; \
                    gname[ip] += GSCALE(-ldf(sname, iv)/lm*Rt); } }
            #if SOUT & 1
            REC_NORMAL(sxx, sxxout)
            #endif
            #if (SOUT & 2) && ND==3
            REC_NORMAL(syy, syyout)
            #endif
            #if SOUT & 4
            REC_NORMAL(szz, szzout)
            #endif
            #if SOUT & 8
            REC_SHEAR(sxz, sxzout, muipkp, gradmuipkp)
            #endif
            #if (SOUT & 16) && ND==3
            REC_SHEAR(sxy, sxyout, muipjp, gradmuipjp)
            #endif
            #if (SOUT & 32) && ND==3
            REC_SHEAR(syz, syzout, mujpkp, gradmujpkp)
            #endif
            #undef REC_NORMAL
            #undef REC_SHEAR
        }
        #endif
    }
#endif
}
