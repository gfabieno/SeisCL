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



#include "F.h"
#ifdef __SEISCL__
int get_platform(model * m, cl_platform_id* clplateform, int * cl_plat_numid)
{
    /* Find all platforms , and select the first with the desired device type */
    char chBuffer[1024];
    cl_uint num_platforms=0;
    cl_platform_id* clPlatformIDs=NULL;
    int state=0;
    int i,j,k;
    cl_int device_found;
    cl_uint nalldevices;
    
    //Check that a suitable device type was given
    if (m->pref_device_type!=CL_DEVICE_TYPE_GPU &&
        m->pref_device_type!=CL_DEVICE_TYPE_CPU &&
        m->pref_device_type!=CL_DEVICE_TYPE_ACCELERATOR ){
        fprintf(stdout,"    Warning: invalid prefered device type,"
                       " defaulting to GPU\n");
        m->pref_device_type=CL_DEVICE_TYPE_GPU;
    }
    
    // Get OpenCL platform count
    __GUARD clGetPlatformIDs (0, NULL, &num_platforms);
    if(num_platforms == 0){
        fprintf(stderr,"Error: No OpenCL platform found!\n\n");
        return 1;
    }
    

    fprintf(stdout,"    Found %u OpenCL platforms:\n", num_platforms);
    // Allocate the number of platforms
    GMALLOC(clPlatformIDs,num_platforms * sizeof(cl_platform_id));
    
    // Get platform info for each platform and the platform containing the
    // prefered device type if found
    __GUARD clGetPlatformIDs (num_platforms, clPlatformIDs, NULL);

    // Try to find a platform with the prefered device type first
    for(i = 0; i < num_platforms; ++i){
        device_found = clGetDeviceIDs(clPlatformIDs[i],
                                      m->pref_device_type,
                                      0,
                                      NULL,
                                      &nalldevices);
        
        if(device_found==CL_SUCCESS && nalldevices>0){
            //Check if any GPU is flagged not to be used
            for (j=0;j<nalldevices;j++){
                for (k=0;k<m->n_no_use_GPUs;k++){
                    if (m->no_use_GPUs[k]==j)
                        nalldevices-=1;
                }
            }
            
            if (nalldevices<1){
                fprintf(stdout,"    Warning: No allowed devices could be found");
                return 1;
            }
            else{
                *clplateform = clPlatformIDs[i];
                * cl_plat_numid = i;
                m->device_type=m->pref_device_type;
                break;
            }
        }
    }
    // Then if not found, fall back on a platform with GPUs
    if(*clplateform == NULL){
        for(i = 0; i < num_platforms; ++i){
            device_found = clGetDeviceIDs(clPlatformIDs[i],
                                          CL_DEVICE_TYPE_GPU,
                                          0,
                                          NULL,
                                          &nalldevices);
            if(device_found == CL_SUCCESS && nalldevices>0){
                *clplateform = clPlatformIDs[i];
                * cl_plat_numid = i;
                m->device_type=CL_DEVICE_TYPE_GPU;
                break;
            }
        }
    }
    // Then if not found, fall back on a platform with accelerators
    if(*clplateform == NULL){
        for(i = 0; i < num_platforms; ++i){
            device_found = clGetDeviceIDs(clPlatformIDs[i],
                                          CL_DEVICE_TYPE_ACCELERATOR,
                                          0,
                                          NULL,
                                          &nalldevices);
            if(device_found == CL_SUCCESS && nalldevices>0){
                *clplateform = clPlatformIDs[i];
                * cl_plat_numid = i;
                m->device_type=CL_DEVICE_TYPE_ACCELERATOR;
                break;
            }
        }
    }
    // Finally, fall back on a platform with CPUs
    if(*clplateform == NULL){
        for(i = 0; i < num_platforms; ++i){
            device_found = clGetDeviceIDs(clPlatformIDs[i],
                                          CL_DEVICE_TYPE_CPU,
                                          0,
                                          NULL,
                                          &nalldevices);
            if(device_found == CL_SUCCESS && nalldevices>0){
                *clplateform = clPlatformIDs[i];
                * cl_plat_numid = i;
                m->device_type=CL_DEVICE_TYPE_CPU;
                break;
            }
        }
    }
    if(*clplateform == NULL)
    {
        fprintf(stderr,"Error: No usable platforms could be found\n\n");
        state=1;
    }
    else{
        __GUARD clGetPlatformInfo (*clplateform,
                                   CL_PLATFORM_NAME,
                                   1024,
                                   &chBuffer,
                                   NULL);
        fprintf(stdout,"    Connection to platform %d: %s\n", i, chBuffer);
        
    }
    
    GFree(clPlatformIDs);
    if (state !=CL_SUCCESS) fprintf(stderr,"Error: %s\n",clerrors(state));
    
    return state;
}
#endif

CL_INT connect_devices(device ** dev, model * m)
{
    /*Routine to connect all computing devices, create context and queues*/
    
    int state = 0;
    #ifdef __SEISCL__
    CL_UINT nalldevices=0;
    #else
    int nalldevices=0;
    #endif
    DEVICE *devices=NULL;
    int *allow_devs=NULL;
    CL_CHAR vendor_name[1024] = {0};
    CL_CHAR device_name[1024] = {0};
    int i,j,n, devid;
    int allowed;

    if (m->nmax_dev<1){
        fprintf(stdout,"    Warning: maximum number of devices too small,"
                       "default to 1\n");
        m->nmax_dev=1;
    }
    #ifdef __SEISCL__
        cl_platform_id  clplateform = NULL;
        int cl_plat_numid;
        __GUARD get_platform(m, &clplateform, &cl_plat_numid);

        // Find the number of prefered devices
        __GUARD clGetDeviceIDs(clplateform, m->device_type,
                               0, NULL, &nalldevices);
        if (m->device_type==CL_DEVICE_TYPE_GPU)
            fprintf(stdout,"    Found %d GPU, ", nalldevices);
        else if (m->device_type==CL_DEVICE_TYPE_ACCELERATOR)
            fprintf(stdout,"    Found %d Accelerator, ", nalldevices);
        else if (m->device_type==CL_DEVICE_TYPE_CPU)
            fprintf(stdout,"     Found %d CPU, ", nalldevices);

    #else
        __GUARD cuInit(0);
        __GUARD cuDeviceGetCount(&nalldevices);
    #endif
    
    GMALLOC(allow_devs,sizeof(int)*nalldevices);
    //Collect all allowed devices
    n=0;
    
    if (!state){
        for (i=0;i<nalldevices;i++){
            devid = (m->LID + i) % nalldevices ;
            allowed=1;
            for (j=0;j<m->n_no_use_GPUs;j++){
                if (m->no_use_GPUs[j]==devid){
                    allowed=0;
                }
            }
            if (allowed){
                allow_devs[n]=devid;
                n++;
            }
            
        }
    }
    
    //Verify that we do not use more than the allowed number of devices
    m->NUM_DEVICES = n;
    if (m->NUM_DEVICES > m->nmax_dev)
        m->NUM_DEVICES=m->nmax_dev;
    GMALLOC(*dev, sizeof(device)*m->NUM_DEVICES);
    
    // Print some information about the returned devices
    fprintf(stdout,"Process %d connecting to %d devices:",
            m->GID, m->NUM_DEVICES);
    
    #ifdef __SEISCL__
    
        GMALLOC(devices,sizeof(cl_device_id)*nalldevices);
        __GUARD clGetDeviceIDs(clplateform,
                               m->device_type,
                               nalldevices,
                               devices,
                               NULL);
        DEVICE *selected_devices=NULL;
        GMALLOC(selected_devices, sizeof(cl_device_id)*m->NUM_DEVICES);
    
        for (i=0;i<m->NUM_DEVICES;i++){
            selected_devices[i] = devices[allow_devs[i]];
            __GUARD clGetDeviceInfo(selected_devices[i],
                                    CL_DEVICE_VENDOR,
                                    sizeof(vendor_name),
                                    vendor_name,
                                    NULL);
            __GUARD clGetDeviceInfo(selected_devices[i],
                                    CL_DEVICE_NAME,
                                    sizeof(device_name),
                                    device_name,
                                    NULL);
            fprintf(stdout,"Device %d( %s %s)",
                    allow_devs[i], vendor_name, device_name);
            if (i<m->NUM_DEVICES-1){
                fprintf(stdout,",");
            }
            else{
                fprintf(stdout,"\n");
            }
        }

        // Create a context with the specified devices
        if (!state) m->context = clCreateContext(NULL,
                                                 m->NUM_DEVICES,//1,
                                                 selected_devices,
                                                 NULL,
                                                 NULL,
                                                 &state);
    
        // Create command queues for each devices
        for (i=0;i<m->NUM_DEVICES;i++){
            (*dev)[i].cudev = selected_devices[i];
            (*dev)[i].context_ptr = &m->context;
            if (!state)
                (*dev)[i].queue = clCreateCommandQueue(m->context,
                                                   selected_devices[i],
                                                   0 ,
                                                   &state);
            if (!state)
                (*dev)[i].queuecomm = clCreateCommandQueue(m->context,
                                                       selected_devices[i],
                                                       0 ,
                                                       &state);
        }
        GFree(devices);
        GFree(selected_devices);
    #else

        // Create command queues for each devices
        for (i=0;i<m->NUM_DEVICES;i++){
            // Attach to the device's primary context rather than creating a
            // private one. The primary context is what the CUDA runtime API
            // uses, so this is the context PyTorch allocates its tensors in
            // -- sharing it is what makes a device pointer from one usable
            // by the other (SeisCL/torch/). Balanced by
            // cuDevicePrimaryCtxRelease() in device_free() (Free_OpenCL.c).
            __GUARD cuDeviceGet(&(*dev)[i].cudev, allow_devs[i]);
            __GUARD cuDevicePrimaryCtxRetain(&(*dev)[i].context,
                                             (*dev)[i].cudev);
            __GUARD cuCtxSetCurrent((*dev)[i].context);
            (*dev)[i].context_ptr = &(*dev)[i].context;
            __GUARD cuDeviceGetName(device_name,
                                    sizeof(vendor_name),
                                    (*dev)[i].cudev);
            fprintf(stdout,"    Device %d (%s)", allow_devs[i], device_name);
            if (i<m->NUM_DEVICES-1){
                fprintf(stdout,",");
            }
            else{
                fprintf(stdout,"\n");
            }
            __GUARD cuStreamCreate(&(*dev)[i].queue, CU_STREAM_NON_BLOCKING);
            __GUARD cuStreamCreate(&(*dev)[i].queuecomm,CU_STREAM_NON_BLOCKING);
        }
    
    #endif
    
    if (state !=CUCL_SUCCESS) fprintf(stderr,
                                      "Error: Devices connection failed: %s\n",
                                      clerrors(state));
    GFree(allow_devs);
    
    return state;
    
}


/* Launch the material-averaging kernels (average_params.cl) of one device and
   read the averages back to the host, because res_scale() (residuals.c)
   reads the host rip/rkp. The kernels are created once by Init_CUDA /
   Init_OpenCL; this runs at build time and again every time the parameters
   are uploaded anew (the PyTorch engine's engine_refresh_params), since the
   averages depend on rho and mu. Does nothing when the host averages
   (use_gpu_average() false). The device must be current (CUDA). */
int var_is_half(model * m, const char * name){
    if (m->FP16<2) return 0;
    if (m->FP16==2 && (m->ND==2 || m->ND==3) && strncmp(name, "psi_", 4)==0) return 0;
    return 1;
}

/* Whether the host needs its copy of the prepared parameters: the host
   res_scale (not dev_res) and the host gradient post-processing (a gradient
   without dev_grad). */
int host_needs_par(model * m){
    return !m->dev_res || (m->GRADOUT && !m->dev_grad);
}

int param_average_run(model * m, device * di){
    int state = 0;
    if (!use_gpu_average(m)) return 0;
    const char * names2[3] = {"rip", "rkp", "muipkp"};
    const char * names3[3] = {"rjp", "muipjp", "mujpkp"};
    __GUARD prog_launch(&di->queue, &di->par_avg.rip);
    __GUARD prog_launch(&di->queue, &di->par_avg.rkp);
    __GUARD prog_launch(&di->queue, &di->par_avg.muipkp);
    if (m->ND==3){
        __GUARD prog_launch(&di->queue, &di->par_avg.rjp);
        __GUARD prog_launch(&di->queue, &di->par_avg.muipjp);
        __GUARD prog_launch(&di->queue, &di->par_avg.mujpkp);
    }
    /* only for a host consumer: res_scale and calc_grad, when not on the device */
    if (!host_needs_par(m)) return state;
    for (int i=0; i<3; i++){
        parameter * p = get_par(di->pars, di->npars, names2[i]);
        __GUARD clbuf_read(&di->queue, &p->cl_par);
        if (m->ND==3){
            p = get_par(di->pars, di->npars, names3[i]);
            __GUARD clbuf_read(&di->queue, &p->cl_par);
        }
    }
    return state;
}

/* ---- Parameter preparation on the device (prep_params.cl) ----------------
   The raw parameters (M, mu, rho, taup, taus as the user gives them: the HDF5
   values or the SeisCL.torch tensors) are copied to the device once per call,
   whole, into cl_raw; prep_reduce gives the scalars the host needs (par_scale,
   the stability check), prep_store and prep_tau* write this device's cl_par.
   Bit-identical to the host path (SEISCL_HOST_PREP=1, Init_model_values). */
static int is_raw_par(parameter * p){
    return p->to_read != NULL;
}

/* Programs and buffers of one device (once, at build time) */
int param_prep_create(model * m, device * di){
    int state = 0;
    int i;
    size_t nloc = (size_t)di->pars[0].num_ele;
    for (i=0;i<m->npars;i++){
        if (!is_raw_par(&m->pars[i])) continue;
        di->pars[i].cl_raw.size = sizeof(float)*m->pars[i].num_ele;
        di->pars[i].cl_raw.host = m->pars[i].gl_par;
        di->pars[i].cl_raw.free_host = 0;
        __GUARD clbuf_create(di->context_ptr, &di->pars[i].cl_raw);
    }
    di->par_avg.prep_red.size = sizeof(unsigned int)*8;
    GMALLOC(di->par_avg.prep_red.host, di->par_avg.prep_red.size);
    di->par_avg.prep_red.free_host = 1;
    __GUARD clbuf_create(di->context_ptr, &di->par_avg.prep_red);
    di->par_avg.prep_cst.size = sizeof(float)*PREP_NCST;
    GMALLOC(di->par_avg.prep_cst.host, di->par_avg.prep_cst.size);
    di->par_avg.prep_cst.free_host = 1;
    __GUARD clbuf_create(di->context_ptr, &di->par_avg.prep_cst);

    clprogram * pp[5] = {&di->par_avg.prep_reduce, &di->par_avg.prep_store,
                         &di->par_avg.tausipkp, &di->par_avg.tausipjp, &di->par_avg.tausjpkp};
    clprogram * mp[5] = {&m->par_avg.prep_reduce, &m->par_avg.prep_store,
                         &m->par_avg.tausipkp, &m->par_avg.tausipjp, &m->par_avg.tausjpkp};
    for (i=0;i<5;i++){
        if (!mp[i]->name) continue;
        *pp[i] = *mp[i];
        __GUARD prog_create(m, di, pp[i]);
        pp[i]->wdim = 1;
        pp[i]->lsize[0] = 256;
        /* prep_reduce: a fixed grid, each work-item loops over the model */
        pp[i]->gsize[0] = (i==0) ? 256*128 : ((nloc + 255)/256)*256;
    }
    return state;
}

/* Raw values to the device: from raw_src when set (SeisCL.torch: a device
   or host pointer of the whole model), from gl_par otherwise (HDF5). */
int param_prep_upload(model * m, device * di){
    int state = 0;
    int i;
    for (i=0;i<m->npars;i++){
        if (!is_raw_par(&m->pars[i]) || !di->pars[i].cl_raw.mem) continue;
        if (m->pars[i].raw_src){
            #ifdef __SEISCL__
            fprintf(stderr, "Error: device raw parameters need the CUDA build\n");
            return 1;
            #else
            /* on the queue of the kernels that read it: a copy between
               device pointers is asynchronous with respect to the host, and
               the legacy stream of cuMemcpy does not order the engine's
               non-blocking queues */
            __GUARD cuMemcpyAsync((CUdeviceptr)di->pars[i].cl_raw.mem,
                                  (CUdeviceptr)m->pars[i].raw_src,
                                  di->pars[i].cl_raw.size, di->queue);
            #endif
        }
        else {
            __GUARD clbuf_send(&di->queue, &di->pars[i].cl_raw);
        }
    }
    return state;
}

static unsigned int prep_bits(float v){ unsigned int u; memcpy(&u, &v, 4); return u; }
static float prep_float(unsigned int u){ float v; memcpy(&v, &u, 4); return v; }
static void prep_seti(float * c, int k, int v){ memcpy(&c[k], &v, 4); }

/* Transforms, scaling and storage on one device. The first device (DEVID 0)
   also reduces and sets par_scale, the velocity scalers and the source
   scales; the others reuse them. The device must be current (CUDA). */
int param_prep_run(model * m, device * di){
    int state = 0;
    int l;
    float * c = di->par_avg.prep_cst.host;
    memset(c, 0, sizeof(float)*PREP_NCST);
    c[0] = m->dt;
    c[1] = m->dh;
    /* the constants of the phase-velocity correction, as M() and mu() */
    if (m->L>0){
        if (16 + m->L > PREP_NCST){
            fprintf(stderr, "Error: L=%d too large for prep_params\n", m->L);
            return 1;
        }
        float * eta = get_cst(m->csts, m->ncsts, "eta")->gl_cst;
        float ws=2.0*PI*m->f0;
        float sumu=0.0;
        for (l=0;l<m->L;l++){
            float pts = m->dt/eta[l];
            c[16+l] = pts;
            sumu+= ((ws*ws*pts*pts)/(1.0+ws*ws*pts*pts));
        }
        c[2] = ws;
        c[3] = sumu;
    }
    int ncell = 1, nz = m->N[0], ny = 1, nx = 1;
    for (l=0;l<m->NDIM;l++) ncell *= m->N[l];
    if (m->NDIM==3){ ny = m->N[1]; nx = m->N[2]; }
    else { nx = m->N[1]; }
    prep_seti(c, 6, m->par_type);
    prep_seti(c, 7, m->halfpar);
    prep_seti(c, 8, di->OFFSET*nz*ny);
    prep_seti(c, 9, di->pars[0].num_ele);
    prep_seti(c, 10, ncell);
    prep_seti(c, 11, nz);
    prep_seti(c, 12, ny);
    prep_seti(c, 13, nx);

    if (di->DEVID==0){
        unsigned int * r = (unsigned int *)di->par_avg.prep_red.host;
        r[0] = 0; r[1] = 0; r[2] = prep_bits(99999.0f); r[3] = 0; r[4] = prep_bits(99999.0f);
        r[5] = r[6] = r[7] = 0;
        __GUARD clbuf_send(&di->queue, &di->par_avg.prep_red);
        __GUARD clbuf_send(&di->queue, &di->par_avg.prep_cst);
        __GUARD prog_launch(&di->queue, &di->par_avg.prep_reduce);
        __GUARD clbuf_read(&di->queue, &di->par_avg.prep_red);
        __GUARD WAITQUEUE(di->queue);
        if (state) return state;
        __GUARD set_par_scale_value(m, prep_float(r[0]));
        __GUARD check_stability_values(m, prep_float(r[1]), prep_float(r[2]),
                                       prep_float(r[3]), prep_float(r[4]));
        __GUARD Init_src_scales(m);
    }
    c[4] = ldexpf(1.0f, m->par_scale);
    c[5] = ldexpf(1.0f, -m->par_scale);
    __GUARD clbuf_send(&di->queue, &di->par_avg.prep_cst);
    __GUARD prog_launch(&di->queue, &di->par_avg.prep_store);
    if (di->par_avg.tausipkp.name) __GUARD prog_launch(&di->queue, &di->par_avg.tausipkp);
    if (di->par_avg.tausipjp.name) __GUARD prog_launch(&di->queue, &di->par_avg.tausipjp);
    if (di->par_avg.tausjpkp.name) __GUARD prog_launch(&di->queue, &di->par_avg.tausjpkp);
    return state;
}

/* Until the residual scaling and the gradient run on the device (plan
   gpu-param-pipeline, steps 2 and 3), the host keeps a copy of the prepared
   parameters, as Init_model_values left it. */
int param_prep_readback(model * m, device * di){
    int state = 0;
    int i;
    for (i=0;i<m->npars;i++){
        __GUARD clbuf_read(&di->queue, &di->pars[i].cl_par);
    }
    __GUARD WAITQUEUE(di->queue);
    return state;
}

int Init_CUDA(model * m, device ** dev)  {
    /* Function that intialize model decomposition on multiple devices on one
       host. All OpenCL buffers and kernels are created and are contained in a
       device structure (one for each devices)
     */
    //TODO domain decomposition for float2 and half2
    int state=0;
    int dimbool;
    int i,j,d;
    int parsize=0;
    int fdsize=0;
    int slicesize=0;
    #ifdef __SEISCL__
    cl_device_id device=0;
    cl_ulong local_mem_size=0;
    cl_ulong required_local_mem_size=0;
    int required_work_size=0;
    size_t workitem_size[MAX_DIMS];
    size_t workgroup_size=0;
    #else
    int local_mem_size=0;
    int required_local_mem_size=0;
    int required_work_size=0;
    int workgroup_size=0;
    #endif
    int workdim = 0;
    int lsize[MAX_DIMS];
    int gsize[MAX_DIMS];
    int gsize_com[MAX_DIMS];
    int LCOMM=0;
    int offcom1=0;
    int offcom2=0;
    int bufoff, bufoff2;
    struct device * di;
    
    // Connect all OpenCL devices that can be used in a single context
    __GUARD connect_devices(dev, m);


    
    //For each device, create the memory buffers and programs on the GPU
    for (d=0; d<m->NUM_DEVICES; d++) {
        
        di=&(*dev)[d];
        #ifndef __SEISCL__
        __GUARD cuCtxSetCurrent(di->context);
        __GUARD cuMemAlloc( &di->cuda_null , sizeof(float));
        #endif
        di->FP16=m->FP16;
        /* The domain of the FD simulation is decomposed between the devices and
        *  MPI processes along the X direction. We must compute the subdomain 
        *  size, and its location in the domain*/
        if (!state){
            di->DEVID=d;
            di->NDIM=m->NDIM;
            //Only the last dimensions changes due to domain decomposition
            for (i=0;i<m->NDIM-1;i++){
                di->N[i]=m->N[i];
            }
            for (i=0;i<m->NDIM;i++){
                di->N_names[i]=m->N_names[i];
            }
            //We first decompose between MPI processess
            if (m->MYLOCALID<m->N[m->NDIM-1]%m->NLOCALP){
                di->N[m->NDIM-1]=m->N[m->NDIM-1]/m->NLOCALP+1;
                m->NXP=m->N[m->NDIM-1]/m->NLOCALP+1;
            }
            else{
                di->N[m->NDIM-1]=m->N[m->NDIM-1]/m->NLOCALP;
                m->NXP=m->N[m->NDIM-1]/m->NLOCALP;
            }
            //Then decompose between devices
            if (d<di->N[m->NDIM-1]%m->NUM_DEVICES)
                di->N[m->NDIM-1]= di->N[m->NDIM-1]/m->NUM_DEVICES+1;
            else
                di->N[m->NDIM-1]= di->N[m->NDIM-1]/m->NUM_DEVICES;

            bufoff=0;
            di->OFFSET=0;

            //Some useful sizes can now be computed for this device
            parsize=1;
            fdsize=1;
            slicesize=1;
            for (i=0;i<m->NDIM;i++){
                fdsize*=di->N[i]+m->FDORDER;
                parsize*=di->N[i];
            }
            for (i=0;i<m->NDIM-1;i++){
                slicesize*=di->N[i];
            }
            
            //Offset is the location in the model for this device from address 0
            // OFFSET is the x location of the first element for this device
            for (i=0;i<m->MYLOCALID;i++){
                if (i<m->N[m->NDIM-1]%m->NLOCALP){
                    bufoff+=(m->N[m->NDIM-1]/m->NLOCALP+1)*slicesize;
                    di->OFFSET+=(m->N[m->NDIM-1]/m->NLOCALP+1);
                }
                else{
                    bufoff+=(m->N[m->NDIM-1]/m->NLOCALP)*slicesize;
                    di->OFFSET+=(m->N[m->NDIM-1]/m->NLOCALP);
                }
                
            }
            for (i=0;i<d;i++){
                di->OFFSET+=(*dev)[i].N[m->NDIM-1];
                bufoff+=(*dev)[i].N[m->NDIM-1]*slicesize;
            }
            if (m->FP16>1){
                bufoff2=bufoff/2;
            }
            else{
                bufoff2=bufoff;
            }
                
            
        }

        // Get some properties of the device, to define the work sizes
        {
            #ifdef __SEISCL__
            __GUARD clGetCommandQueueInfo( di->queue, CL_QUEUE_DEVICE,
                                           sizeof(cl_device_id), &device, NULL);
            __GUARD clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES,
                                    sizeof(workitem_size), &workitem_size,NULL);
            __GUARD clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                                   sizeof(workgroup_size),&workgroup_size,NULL);
            __GUARD clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE,
                                   sizeof(local_mem_size),&local_mem_size,NULL);
            
            // Intel SDK doesn't give the right max work_group_size our kernels,
            // we force it here!
            if (!state && m->pref_device_type==CL_DEVICE_TYPE_CPU)
                workgroup_size= workgroup_size>1024 ? 1024:workgroup_size;
            if (!state && m->pref_device_type==CL_DEVICE_TYPE_ACCELERATOR)
                workgroup_size= workgroup_size>1024 ? 1024:workgroup_size;
            #else
            __GUARD  cuDeviceGetAttribute(&workgroup_size,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  di->cudev );
            __GUARD  cuDeviceGetAttribute(&local_mem_size,
                                          CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                                          di->cudev );
            __GUARD  cuDeviceGetAttribute(&di->cuda_arc[0],
                                          CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                          di->cudev );
            __GUARD  cuDeviceGetAttribute(&di->cuda_arc[1],
                                          CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                          di->cudev );
            #endif
            if (state !=CUCL_SUCCESS) fprintf(stderr,"Error: %s\n",clerrors(state));
            
        }

        // Define the local work size of the update kernels.
        //By default, it is 32 elements long to have coalesced memory in cuda
        //Local memory usage must fit the size of local memory of the device
        if (!state){
            lsize[0]=32;
            if (m->NDIM==2){
                lsize[1]=16;
            }
            else{
                for (i=1;i<m->NDIM;i++){
                    lsize[i]=(m->FDORDER)/2;
                }
            }
            #ifdef __SEISCL__
            dimbool=0;
            for (i=0;i<m->NDIM;i++){
                if (workitem_size[i]<2)
                    dimbool=1;
            }
            if (workitem_size[0]<m->FDORDER || dimbool){
                fprintf(stdout,"    Maximum device work item size of device "
                               "%d doesn't support 3D local memory\n"
                               "    Switching off local memory optimization\n",
                               d);
                di->LOCAL_OFF = 1;
                
            }
            else {
            #endif
                if (di->FP16==1){
                    required_local_mem_size =2*sizeof(float);
                }
                else{
                    required_local_mem_size = sizeof(float);
                }
                for (i=0;i<m->NDIM;i++){
                    required_local_mem_size *= (lsize[i]+m->FDORDER);
                }
                required_work_size=1;
                for (i=0;i<m->NDIM;i++){
                    required_work_size*=lsize[i];
                }
                while ( (lsize[1]>(m->FDORDER)/2
                         &&  required_local_mem_size>local_mem_size)
                         || required_work_size>workgroup_size ){
                       if (di->FP16==1){
                           required_local_mem_size =2*sizeof(float);
                       }
                       else{
                           required_local_mem_size = sizeof(float);
                       }
                    required_work_size=1;
                    for (i=0;i<m->NDIM;i++){
                        if (i>0)
                            lsize[i]-=2;
                        required_local_mem_size *= (lsize[i]+m->FDORDER);
                        required_work_size*=lsize[i];
                    }
                }
                for (j=0;j<m->NDIM;j++){
                    if (required_local_mem_size>local_mem_size){
                        while ( (lsize[j]>(m->FDORDER)/4
                                 &&  required_local_mem_size>local_mem_size)
                                 || required_work_size>workgroup_size ){
                            if (di->FP16==1){
                                required_local_mem_size =2*sizeof(float);
                            }
                            else{
                                required_local_mem_size = sizeof(float);
                            }
                            required_work_size=1;
                            lsize[j]-=2;
                            for (i=0;i<m->NDIM;i++){
                                required_local_mem_size*=(lsize[i]+m->FDORDER);
                                required_work_size*=lsize[i];
                            }
                        }
                    }
                }
            #ifdef __SEISCL__
            }
            #endif

            //Check if too many GPUS are used in the domain decomposition
            if  (di->N[m->NDIM-1]<3*lsize[m->NDIM-1]){
                di->LOCAL_OFF = 1;
                fprintf(stdout,"    Warning: Too many GPUs for domain decompositon,"
                        "Switching off local memory optimization\n");
            }
            //Check if the local memory is big enough, else turn it off
            if (required_local_mem_size>local_mem_size){
                fprintf(stdout,"    Warning: Local memory needed to perform seismic "
                        "modeling (%llu bits) exceeds the local "
                        "memory capacity of device %d (%llu bits)\n"
                        "Switching off local memory optimization\n",
                        required_local_mem_size, d, local_mem_size );
                di->LOCAL_OFF = 1;
            }
            
            
            if (di->LOCAL_OFF==1){
                lsize[0] = 1;
            }
            /* No update kernel supports the LOCAL_OFF fallback (one-
               dimensional launch): the unified kernels would decode a 2-D/3-D
               index from it and address far outside the grid (Xid 13 on
               cgm-geo1, 2026-11-21). The acoustic kernels (ND 22) were exempt,
               but their CUDA branch decodes a 2-D index too, with no bound
               check: refused for every mode. */
            if (di->LOCAL_OFF==1){
                state=1;
                fprintf(stderr,"Error: device %d (process %d) cannot run "
                        "the update kernels: it has %d cells along x (at "
                        "least %d needed: 3 work groups of %d), or its local "
                        "memory is too small (see the warnings above). With "
                        "a split shot, use fewer GPUs or processes per shot, "
                        "or a wider grid.\n",
                        d, m->GID, di->N[m->NDIM-1],
                        3*(int)lsize[m->NDIM-1], (int)lsize[m->NDIM-1]);
                /* stop here: the blocks below fill tables that GMALLOC no longer allocates
                   once state is set (segmentation fault, 2026-11-24); Free_OpenCL frees
                   what was made */
                return state;
            }
            
        }
        
        /* Experiment: SEISCL_LSIZE=a,b[,c] sets the work-group size of the
           update kernels (z, then x in 2D / y, x in 3D). */
        {
            const char * v = getenv("SEISCL_LSIZE");
            if (v && !di->LOCAL_OFF){
                int l[3] = {0,0,0};
                int nl = sscanf(v, "%d,%d,%d", &l[0], &l[1], &l[2]);
                if (nl == m->NDIM){
                    for (i=0;i<m->NDIM;i++) lsize[i] = l[i];
                    fprintf(stdout, "    SEISCL_LSIZE: work group %s\n", v);
                }
            }
        }

        // Define the global work size of the update kernels.
        // To overlap computations and communications, we have 3 kernels:
        // One for the interior (no communications) and 2 for the front and back
        // We define here de sizes of those region (offcom1, offcom2)
        if (!state){
            if (di->LOCAL_OFF==1){
                // If we turn off local memory usage, use one dimension worksize
                LCOMM=0;
                offcom1=0;
                offcom2=0;
                if (d>0 || m->MYLOCALID>0){
                    LCOMM+=m->FDOH;
                    offcom1=m->FDOH;
                    
                }
                if (d<m->NUM_DEVICES-1 || m->MYLOCALID<m->NLOCALP-1){
                    LCOMM+=m->FDOH;
                    offcom2=di->N[m->NDIM-1]-m->FDOH;
                }
                if (d>0 || m->MYLOCALID>0
                        || d<m->NUM_DEVICES-1
                        || m->MYLOCALID<m->NLOCALP-1){
                    if (m->FP16==0){
                        gsize_com[0] = slicesize*m->FDOH;
                    }
                    else{
                        gsize_com[0] = slicesize*m->FDOH/2;
                    }
                }
                if (m->FP16==0){
                    gsize[0] = (di->N[m->NDIM-1]-LCOMM)*slicesize;
                }
                else{
                    gsize[0] = (di->N[m->NDIM-1]-LCOMM)*slicesize/2;
                }
                workdim=1;
                
            }
            else{

                // When using local work sizes in OpenCL,
                // global work size must be a multiple of local work size
                if (m->FP16==0){
                    for (i=0;i<m->NDIM-1;i++){
                        gsize[i]=di->N[i]
                                +(lsize[i]-di->N[i]%lsize[i])%lsize[i];
                    }
                }
                else{
                    //We use half2 and float2 in kernels, and must divide by 2 the
                    //global size of dim 0
                    {   /* two cells per thread, aligned pairs of the padded grid: with an odd
       FDOH the first pair starts in the halo, so one more pair */
    int npair = (di->N[0] + m->FDOH%2 + 1)/2;
    gsize[0]=npair+(lsize[0]-npair%lsize[0])%lsize[0];
}
                    for (i=1;i<m->NDIM-1;i++){
                        gsize[i]=di->N[i]
                                +(lsize[i]-di->N[i]%lsize[i])%lsize[i];
                    }
                }
                
                LCOMM=0;
                offcom1=0;
                offcom2=0;
                if (d>0 || m->MYLOCALID>0){
                    LCOMM+=lsize[m->NDIM-1];
                    offcom1=(int)lsize[m->NDIM-1];
                    
                }
                if (d<m->NUM_DEVICES-1 || m->MYLOCALID<m->NLOCALP-1){
                    LCOMM+=lsize[m->NDIM-1];
                    offcom2=di->N[m->NDIM-1]-(int)lsize[m->NDIM-1];
                }
                if (d>0 || m->MYLOCALID>0
                        || d<m->NUM_DEVICES-1
                        || m->MYLOCALID<m->NLOCALP-1){
                    
                    for (i=0;i<m->NDIM-1;i++){
                        gsize_com[i] = gsize[i];
                    }
                    gsize_com[m->NDIM-1] = lsize[m->NDIM-1];
                    
                }

                gsize[m->NDIM-1] = di->N[m->NDIM-1]-LCOMM
                               +(lsize[m->NDIM-1]-(di->N[m->NDIM-1]-LCOMM)
                                  %lsize[m->NDIM-1])%lsize[m->NDIM-1];
                
                workdim=m->NDIM;
            }
        }
        
        //Create the required updates struct and assign the working size
        {
            //Struct for the forward modeling
            GMALLOC(di->ups_f, m->nupdates*sizeof(update));
            for (i=0;i<m->nupdates;i++){
                di->ups_f[i]=m->ups_f[i];
                GMALLOC(di->ups_f[i].v2com,m->nvars*sizeof(variable*));
            }
            
            for (i=0;i<m->nupdates;i++){
                for (j=0;j<workdim;j++){
                    di->ups_f[i].center.wdim=workdim;
                    di->ups_f[i].center.gsize[j]=gsize[j];
                    di->ups_f[i].center.lsize[j]=lsize[j];
                    di->ups_f[i].com1.wdim=workdim;
                    di->ups_f[i].com1.gsize[j]=gsize_com[j];
                    di->ups_f[i].com1.lsize[j]=lsize[j];
                    di->ups_f[i].com2.wdim=workdim;
                    di->ups_f[i].com2.gsize[j]=gsize_com[j];
                    di->ups_f[i].com2.lsize[j]=lsize[j];
                    di->ups_f[i].fcom1_in.wdim=workdim;
                    di->ups_f[i].fcom1_in.gsize[j]=gsize_com[j];
                    di->ups_f[i].fcom1_in.lsize[j]=lsize[j];
                    di->ups_f[i].fcom2_in.wdim=workdim;
                    di->ups_f[i].fcom2_in.gsize[j]=gsize_com[j];
                    di->ups_f[i].fcom2_in.lsize[j]=lsize[j];
                    di->ups_f[i].fcom1_out.wdim=workdim;
                    di->ups_f[i].fcom1_out.gsize[j]=gsize_com[j];
                    di->ups_f[i].fcom1_out.lsize[j]=lsize[j];
                    di->ups_f[i].fcom2_out.wdim=workdim;
                    di->ups_f[i].fcom2_out.gsize[j]=gsize_com[j];
                    di->ups_f[i].fcom2_out.lsize[j]=lsize[j];
                }
            }
            //Struct for the adjoint modeling
            if (m->GRADOUT){
                GMALLOC(di->ups_adj, m->nupdates*sizeof(update));
                for (i=0;i<m->nupdates;i++){
                    di->ups_adj[i]=m->ups_adj[i];
                    GMALLOC(di->ups_adj[i].v2com,m->nvars*sizeof(variable*));
                }
                for (i=0;i<m->nupdates;i++){
                    for (j=0;j<workdim;j++){
                        di->ups_adj[i].center.wdim=workdim;
                        di->ups_adj[i].center.gsize[j]=gsize[j];
                        di->ups_adj[i].center.lsize[j]=lsize[j];
                        di->ups_adj[i].com1.wdim=workdim;
                        di->ups_adj[i].com1.gsize[j]=gsize_com[j];
                        di->ups_adj[i].com1.lsize[j]=lsize[j];
                        di->ups_adj[i].com2.wdim=workdim;
                        di->ups_adj[i].com2.gsize[j]=gsize_com[j];
                        di->ups_adj[i].com2.lsize[j]=lsize[j];
                        di->ups_adj[i].fcom1_in.wdim=workdim;
                        di->ups_adj[i].fcom1_in.gsize[j]=gsize_com[j];
                        di->ups_adj[i].fcom2_in.wdim=workdim;
                        di->ups_adj[i].fcom2_in.gsize[j]=gsize_com[j];
                        di->ups_adj[i].fcom1_out.wdim=workdim;
                        di->ups_adj[i].fcom1_out.gsize[j]=gsize_com[j];
                        di->ups_adj[i].fcom2_out.wdim=workdim;
                        di->ups_adj[i].fcom2_out.gsize[j]=gsize_com[j];
                    }
                }
            }
        }

        // Create parameter structure for this device, its buffers and transfer
        {
            di->npars=m->npars;
            GMALLOC(di->pars, sizeof(parameter)*m->npars);

            // Create a pointer at the right position (bufoff) of the decomposed
            // model and assign memory buffers on the host side for each device
            // grad and Hessian buffers are always floats, so we use bufoff
            // instead of bufoff2
            if (!state){
                for (i=0;i<m->npars;i++){
                    di->pars[i]=m->pars[i];
                    di->pars[i].cl_par.host=&m->pars[i].gl_par[bufoff2];
                    di->pars[i].num_ele=parsize;
                    if (m->pars[i].to_grad){
                        di->pars[i].cl_grad.host=&m->pars[i].gl_grad[bufoff];
                        if (m->pars[i].gl_H){
                            di->pars[i].cl_H.host=&m->pars[i].gl_H[bufoff];
                        }
                    }
                }
                
            }
            
            // Create buffers for all parameters and their gradient,
            // and transfer to device parameters
            if (!state){
                for (i=0;i<m->npars;i++){
                    di->pars[i].num_ele=parsize;
                    di->pars[i].cl_par.size=sizeof(float)*parsize;
                    if (m->FP16>1){
                        di->pars[i].cl_par.size/=2;
                    }
                    __GUARD clbuf_create(di->context_ptr,&di->pars[i].cl_par);
                    /* gpu_prep: filled on the device below (param_prep_run) */
                    if (!m->gpu_prep){
                        __GUARD clbuf_send(&di->queue,&di->pars[i].cl_par);
                    }
                    /* Also for BACK_PROP_TYPE==2 now: the DFT correlation
                     * accumulates into the same device gradient buffer as the
                     * boundary-saving path, so both share one output path. */
                    if (m->GRADOUT){
                        di->pars[i].cl_grad.size=sizeof(float)*parsize;
                        __GUARD clbuf_create(di->context_ptr, &di->pars[i].cl_grad);
                    }
                    /* Created for both back_prop_types: the gradinit kernel,
                     * which now runs for both, zeroes these buffers, so they
                     * must exist. */
                    if (m->HOUT){
                        di->pars[i].cl_H.size=sizeof(float)*parsize;
                        __GUARD clbuf_create(di->context_ptr, &di->pars[i].cl_H);
                    }

                }
            }

            // GPU port of the material-parameter averaging (elastic only --
            // see src/average_params.cl and
            // notes/vacuum-freesurface-plan.md, Phase 8). M/mu/rho are
            // already on-device above (uploaded in their final,
            // post-Init_model()-transform units); this overwrites
            // rip/rjp/rkp/muipkp/muipjp/mujpkp's just-uploaded (garbage,
            // since their host transform is NULL -- see
            // assign_modeling_case.c's append_par calls) device buffers
            // with the correct GPU-computed values, then reads them back
            // to host because res_scale() (residuals.c) reads rip/rkp's
            // *host* gl_par directly. All kernels launch with wdim=3
            // (gsize[1]=1 for ND==2, since average_params.cl's kernels are
            // dimension-generic and always read a gidy) -- matches
            // PARNY's build-time value from clprogram.c's
            // get_build_options. No explicit lsize: matches savebnd's
            // launch (Init_OpenCL.c, below), which also leaves it to
            // prog_launch's own defaults.
            // FP16>1: the kernels read and write half (average_params.cl).
            /* gpu_prep: the raw model goes to the device and the kernels of
               prep_params.cl compute what the host did (Init_model_values). */
            if (!state && m->gpu_prep){
                __GUARD param_prep_create(m, di);
                __GUARD param_prep_upload(m, di);
                __GUARD param_prep_run(m, di);
            }
            if (!state && use_gpu_average(m)){
                int par_NY = (m->ND==3) ? di->N[1] : 1;
                int par_NX = (m->ND==3) ? di->N[2] : di->N[1];

                di->par_avg.rip=m->par_avg.rip;
                di->par_avg.rkp=m->par_avg.rkp;
                di->par_avg.muipkp=m->par_avg.muipkp;
                __GUARD prog_create(m, di, &di->par_avg.rip);
                __GUARD prog_create(m, di, &di->par_avg.rkp);
                __GUARD prog_create(m, di, &di->par_avg.muipkp);
                di->par_avg.rip.wdim=3;
                di->par_avg.rip.gsize[0]=di->N[0];
                di->par_avg.rip.gsize[1]=par_NY;
                di->par_avg.rip.gsize[2]=par_NX;
                di->par_avg.rkp.wdim=3;
                di->par_avg.rkp.gsize[0]=di->N[0];
                di->par_avg.rkp.gsize[1]=par_NY;
                di->par_avg.rkp.gsize[2]=par_NX;
                di->par_avg.muipkp.wdim=3;
                di->par_avg.muipkp.gsize[0]=di->N[0];
                di->par_avg.muipkp.gsize[1]=par_NY;
                di->par_avg.muipkp.gsize[2]=par_NX;


                if (m->ND==3){
                    di->par_avg.rjp=m->par_avg.rjp;
                    di->par_avg.muipjp=m->par_avg.muipjp;
                    di->par_avg.mujpkp=m->par_avg.mujpkp;
                    __GUARD prog_create(m, di, &di->par_avg.rjp);
                    __GUARD prog_create(m, di, &di->par_avg.muipjp);
                    __GUARD prog_create(m, di, &di->par_avg.mujpkp);
                    di->par_avg.rjp.wdim=3;
                    di->par_avg.rjp.gsize[0]=di->N[0];
                    di->par_avg.rjp.gsize[1]=par_NY;
                    di->par_avg.rjp.gsize[2]=par_NX;
                    di->par_avg.muipjp.wdim=3;
                    di->par_avg.muipjp.gsize[0]=di->N[0];
                    di->par_avg.muipjp.gsize[1]=par_NY;
                    di->par_avg.muipjp.gsize[2]=par_NX;
                    di->par_avg.mujpkp.wdim=3;
                    di->par_avg.mujpkp.gsize[0]=di->N[0];
                    di->par_avg.mujpkp.gsize[1]=par_NY;
                    di->par_avg.mujpkp.gsize[2]=par_NX;
                }
                __GUARD param_average_run(m, di);
            }
            if (!state && m->gpu_prep){
                if (host_needs_par(m)) __GUARD param_prep_readback(m, di);
                /* dev_grad keeps them: the physical parameters of gpost_run */
                if (!m->keep_raw && !m->dev_grad){
                    for (i=0;i<m->npars;i++) clbuf_free(di, &di->pars[i].cl_raw);
                }
            }

        }
        
        //Set the sources and receivers structure for this device
        {
            di->src_recs=m->src_recs;
            di->src_recs.cl_src_pos.size=sizeof(float) * 5 * m->src_recs.nsmax;
            di->src_recs.cl_rec_pos.size=sizeof(float) * 8 * m->src_recs.ngmax;
            di->src_recs.cl_src.size=sizeof(float) * m->NT * m->src_recs.nsmax;
            __GUARD clbuf_create(di->context_ptr, &di->src_recs.cl_src_pos);
            __GUARD clbuf_create(di->context_ptr, &di->src_recs.cl_rec_pos);
            __GUARD clbuf_create(di->context_ptr, &di->src_recs.cl_src);
            if (rec_mod_needed(m)){
                di->src_recs.cl_recmod.size=sizeof(float)*REC_NMOD*m->src_recs.ngmax;
                di->src_recs.cl_recmod.host=NULL;
                __GUARD clbuf_create(di->context_ptr, &di->src_recs.cl_recmod);
            }
            if (m->GRADSRCOUT){
                di->src_recs.cl_grad_src.size=sizeof(float)
                * m->NT * m->src_recs.nsmax;
                __GUARD clbuf_create(di->context_ptr,&di->src_recs.cl_grad_src);
            }
        }
        
        //Allocate the variables structure for this device and create buffers
        di->nvars=m->nvars;
        di->ntvars=m->ntvars;
        GMALLOC(di->vars, sizeof(variable)*m->nvars);
        if (di->ntvars){
            GMALLOC(di->trans_vars, sizeof(variable)*m->nvars);
        }
        for (i=0;i<m->nvars;i++){
            di->vars[i]=m->vars[i];
            //Set the size of the local variables
            di->vars[i].set_size(di->N, (void*) m, &di->vars[i]);
        }
        for (i=0;i<m->ntvars;i++){
            di->trans_vars[i]=m->trans_vars[i];
        }

        //Create OpenCL buffers with the right size
        for (i=0;i<m->nvars;i++){
            
            //Add the variable to variables to communicate during update
            if (di->vars[i].to_comm>0){
                j=di->vars[i].to_comm-1;
                di->ups_f[j].v2com[di->ups_f[j].nvcom]=&di->vars[i];
                di->ups_f[j].nvcom++;
            }
            
            //Create variable buffers for the interior domain
            di->vars[i].cl_var.size=sizeof(float)*di->vars[i].num_ele;
            if (var_is_half(m, di->vars[i].name))
                di->vars[i].cl_var.size/=2;
            __GUARD clbuf_create(di->context_ptr, &di->vars[i].cl_var);
            //Create variable buffers for the boundary of the domain
            if (di->vars[i].to_comm && (m->NUM_DEVICES > 1 || m->NLOCALP >1)){
                //On the device side
                di->vars[i].cl_buf1.size=sizeof(float)*m->FDOH*slicesize;
                if (m->FP16 >1){
                    di->vars[i].cl_buf1.size/=2;
                }
                __GUARD clbuf_create_pin(di->context_ptr,
                                         &di->queuecomm,
                                         &di->vars[i].cl_buf1);
                di->vars[i].cl_buf2.size=sizeof(float)*m->FDOH*slicesize;
                if (m->FP16 >1){
                    di->vars[i].cl_buf2.size/=2;
                }
                __GUARD clbuf_create_pin(di->context_ptr,
                                         &di->queuecomm,
                                         &di->vars[i].cl_buf2);
            }
            
            // Create the buffers to output variables at receivers locations
            if (di->vars[i].to_output){
                
                //Memory for recordings for this device on host side
                di->vars[i].cl_varout.size=sizeof(float)
                                          * m->NT * m->src_recs.ngmax;
                __GUARD clbuf_create( di->context_ptr, &di->vars[i].cl_varout);
                GMALLOC(di->vars[i].cl_varout.host, di->vars[i].cl_varout.size);
                di->vars[i].cl_varout.free_host=1;
                
            }
            
            // If we use the DFT for gradient computation,
            // we create the buffers to hold each frequency
            if (m->GRADOUT
                && m->BACK_PROP_TYPE==2
                && di->vars[i].for_grad){
                

                di->vars[i].cl_fvar.size=2*sizeof(float)
                                        * di->vars[i].num_ele * m->NFREQS;
                __GUARD clbuf_create(di->context_ptr,&di->vars[i].cl_fvar);
                GMALLOC(di->vars[i].cl_fvar.host,di->vars[i].cl_fvar.size);
                di->vars[i].cl_fvar.free_host=1;
                di->vars[i].cl_fvar_adj.size= di->vars[i].cl_fvar.size;
                GMALLOC(di->vars[i].cl_fvar_adj.host,di->vars[i].cl_fvar.size);
                di->vars[i].cl_fvar_adj.free_host=1;
                /* Second device buffer holding the forward spectrum, so both
                 * spectra are resident and the correlation can run on the
                 * device. Doubles the DFT memory; see the pre-flight check
                 * below. */
                di->vars[i].cl_fvar_f.size= di->vars[i].cl_fvar.size;
                __GUARD clbuf_create(di->context_ptr,&di->vars[i].cl_fvar_f);
                /* Viscoelastic: the forward final state, copied before the
                 * adjoint run reuses cl_var (time_stepping.c, initialize_adj).
                 * One wavefield, not one per frequency. */
                if (m->L>0){
                    di->vars[i].cl_var_e.size= di->vars[i].cl_var.size;
                    __GUARD clbuf_create(di->context_ptr,&di->vars[i].cl_var_e);
                }
            }
            
            // If we want the movie, allocate memory for variables
            if (m->MOVOUT){
                if (m->vars[i].to_output){
                    di->vars[i].gl_mov=&m->vars[i].gl_mov[bufoff];
                    GMALLOC(di->vars[i].cl_var.host,
                            di->vars[i].num_ele*sizeof(float));
                    di->vars[i].cl_var.free_host=1;
                }
            }
            // We need to create the checkpoints if we input the residuals
            if (m->INPUTRES){
                if (!di->vars[i].cl_var.host){
                    GMALLOC(di->vars[i].cl_var.host,
                            di->vars[i].num_ele * sizeof(float));
                }
                di->vars[i].cl_var.free_host=1;
            }
            
        }

        //Create OpenCL buffers for transformed varibales
        for (i=0;i<m->ntvars;i++){
            // Create the buffers to output variables at receivers locations
            if (di->trans_vars[i].to_output){
                
                //Memory for recordings for this device on host side
                di->trans_vars[i].cl_varout.size=sizeof(float)
                * m->NT * m->src_recs.ngmax;
                __GUARD clbuf_create( di->context_ptr, &di->trans_vars[i].cl_varout);
                GMALLOC(di->trans_vars[i].cl_varout.host, di->trans_vars[i].cl_varout.size);
                di->trans_vars[i].cl_varout.free_host=1;
            }
        }
        
        //Create constants structure and buffers, transfer to device
        di->ncsts=m->ncsts;
        GMALLOC(di->csts, sizeof(constants)*m->ncsts);
        for (i=0;i<m->ncsts;i++){
            di->csts[i]=m->csts[i];
            //Size of constants does not depend of domain decomposition
            di->csts[i].cl_cst.size=sizeof(float)*di->csts[i].num_ele;
            di->csts[i].cl_cst.host=m->csts[i].gl_cst;
            __GUARD clbuf_create( di->context_ptr, &di->csts[i].cl_cst);
            __GUARD clbuf_send( &di->queue, &di->csts[i].cl_cst);
            
        }
        
        
        // Determine the size of the outside boundary used for the back
        // propagation of the seismic wavefield
        // TODO: this is ugly and model specific, find a better way
        if (m->BACK_PROP_TYPE==1 && m->GRADOUT) {

            GMALLOC(di->vars_adj, sizeof(variable) * m->nvars);
            for (i = 0; i < m->nvars; i++) {
                di->vars_adj[i] = di->vars[i];
                di->vars_adj[i].cl_varout.free_host = 0;
                di->vars_adj[i].cl_var.mem = 0;
                di->vars_adj[i].cl_varout.mem = 0;
                di->vars_adj[i].cl_varbnd.mem = 0;
                di->vars_adj[i].cl_fvar.mem = 0;
                di->vars_adj[i].cl_fvar_adj.mem = 0;
                di->vars_adj[i].cl_buf1.mem = 0;
                di->vars_adj[i].cl_buf2.mem = 0;
                di->vars_adj[i].cl_var_res.mem = 0;
                di->vars_adj[i].cl_var.free_host = 0;
                di->vars_adj[i].cl_varout.free_host = 0;
                di->vars_adj[i].cl_varbnd.free_host = 0;
                di->vars_adj[i].cl_fvar.free_host = 0;
                di->vars_adj[i].cl_fvar_adj.free_host = 0;
                di->vars_adj[i].cl_buf1.free_host = 0;
                di->vars_adj[i].cl_buf2.free_host = 0;
                di->vars_adj[i].cl_var_res.free_host = 0;
                /* The copy shares the forward host pointers: it must not
                   free them (clbuf_free). Its own pinned buffers are
                   created below and set free_pin again. */
                di->vars_adj[i].cl_var.free_pin = 0;
                di->vars_adj[i].cl_varout.free_pin = 0;
                di->vars_adj[i].cl_varbnd.free_pin = 0;
                di->vars_adj[i].cl_fvar.free_pin = 0;
                di->vars_adj[i].cl_fvar_adj.free_pin = 0;
                di->vars_adj[i].cl_buf1.free_pin = 0;
                di->vars_adj[i].cl_buf2.free_pin = 0;
                di->vars_adj[i].cl_var_res.free_pin = 0;
            }

            for (i = 0; i < m->nvars; i++) {
                //Add the variable to variables to communicate during update
                if (di->vars_adj[i].to_comm > 0) {
                    j = di->vars_adj[i].to_comm - 1;
                    di->ups_adj[j].v2com[di->ups_adj[j].nvcom] = &di->vars_adj[i];
                    di->ups_adj[j].nvcom++;
                }
                /* SEISCL_CPMLINL (clprogram.c, cpml_inline): the adjoint CPML
                   memories are double buffered (header_vec.cl, CPMLINL); the
                   doubled num_ele makes vars_init zero both halves. */
                if (cpml_inline(m) && strncmp(di->vars_adj[i].name, "psi_", 4)==0){
                    di->vars_adj[i].num_ele *= 2;
                    di->vars_adj[i].cl_var.size *= 2;
                }
                __GUARD clbuf_create(di->context_ptr, &di->vars_adj[i].cl_var);
                if (di->vars[i].to_comm && (m->NUM_DEVICES > 1
                                            || m->NLOCALP >1)) {

                    __GUARD clbuf_create_pin(di->context_ptr,
                                             &di->queuecomm,
                                             &di->vars_adj[i].cl_buf1);
                    __GUARD clbuf_create_pin(di->context_ptr,
                                             &di->queuecomm,
                                             &di->vars_adj[i].cl_buf2);
                }
            }
        }
        if (m->BACK_PROP_TYPE==1 && (m->GRADOUT || m->INPUTRES)){
            {
                /* Frame of stored forward values (savebnd2D/3D.cl,
                   header_injectbnd.cl, FR_* macros): cells between an outer
                   box OL cells inside the grid edge and an inner box W cells
                   further in, stored as scalar cells for every FP16. With
                   GRADABS the whole layers (OL = 0); without, the FDOH band
                   plus the last layer cell (OL = NAB-1), whose averaged
                   parameters straddle the band. On a free-surface top: FDOH
                   rows from the surface. With domain decomposition along x,
                   each subdomain stores the global frame clipped to its x
                   range: the low x face on the first subdomain only, the high
                   one on the last only. */
                int first = (d==0 && m->MYLOCALID==0);
                int last = (d==m->NUM_DEVICES-1
                            && m->MYLOCALID==m->NLOCALP-1);
                int OL = m->GRADABS ? 0 : (m->NAB>0 ? m->NAB-1 : 0);
                int W = m->NAB+m->FDOH-OL;
                int OT = m->FREESURF ? 0 : OL;
                int Wt = m->FREESURF ? m->FDOH : W;
                int W0 = first ? W : 0, W1 = last ? W : 0;
                int nzo = di->N[0]-OT-OL;
                int nxo = (m->ND==3 ? di->N[2] : di->N[1])
                          - (first ? OL : 0) - (last ? OL : 0);
                int nyo = m->ND==3 ? di->N[1]-2*OL : 1;
                int nxm = nxo-W0-W1;
                if (m->GRADABS==1 && (m->NUM_DEVICES!=1 || m->NLOCALP!=1)){
                    state=1;
                    fprintf(stderr,"Error: gradabs=1 requires a single "
                                   "device and a single process per shot\n");
                }
                if ((first && last ? nxm<=0 : nxm<0)
                    || nzo<=Wt+W || (m->ND==3 && nyo<=2*W)){
                    state=1;
                    fprintf(stderr,"Error: grid (or subdomain %d) too small "
                                   "for the absorbing layers and the stored "
                                   "band\n", d);
                }
                if (m->ND==3)
                    di->NBND = (W0+W1)*nyo*nzo + nxm*2*W*nzo
                             + nxm*(nyo-2*W)*(Wt+W);
                else
                    di->NBND = (W0+W1)*nzo + nxm*(Wt+W);
                /* scalar cells; even, so that the half offsets
                   (NBND*t/2 floats, FP16 > 1) stay exact */
                di->NBND += di->NBND % 2;
                di->frame_cells = 1;
            }
            for (i=0;i<m->nvars;i++){
                if (di->vars[i].to_comm){
                    di->vars[i].cl_varbnd.size=sizeof(float) * di->NBND;
                    di->vars[i].cl_varbnd.sizepin=sizeof(float) *di->NBND*m->NT;
                    if (m->FP16>1){
                        di->vars[i].cl_varbnd.size/=2;
                        di->vars[i].cl_varbnd.sizepin/=2;
                    }
                    __GUARD clbuf_create_pin( di->context_ptr,
                                              &di->queuecomm,
                                              &di->vars[i].cl_varbnd);
                    #ifndef __SEISCL__
                    /* Two halves: the adjoint pass uploads the boundary of the
                       next step into one while the kernels read the other
                       (time_stepping.c, bnd_async). size stays one step. */
                    if (BND_ASYNC(m)){
                        __GUARD cuMemFree(di->vars[i].cl_varbnd.mem);
                        __GUARD cuMemAlloc(&di->vars[i].cl_varbnd.mem,
                                           2*di->vars[i].cl_varbnd.size);
                    }
                    #endif
                }
            }
        }
        // Residual scaling on the device (residuals.c, dio_*)
        if (!state && m->dev_res){
            __GUARD dio_create(m, di);
        }

        // Create the update kernels
        di->nupdates=m->nupdates;
        for (i=0;i<m->nupdates;i++){
            di->ups_f[i].center.OFFCOMM=offcom1;
            di->ups_f[i].center.LCOMM=LCOMM;
            __GUARD prog_create(m, di,  &di->ups_f[i].center);
            if (d>0 || m->MYLOCALID>0){
                di->ups_f[i].com1.OFFCOMM=0;
                di->ups_f[i].com1.LCOMM=LCOMM;
                di->ups_f[i].com1.COMM=1;
                __GUARD prog_create(m, di,  &di->ups_f[i].com1);
                
                __GUARD kernel_fcom_out( di ,di->vars,
                                        &di->ups_f[i].fcom1_out, i+1, 1, 0);
                __GUARD prog_create(m, di,  &di->ups_f[i].fcom1_out);
                __GUARD kernel_fcom_in( di ,di->vars,
                                       &di->ups_f[i].fcom1_in, i+1, 1, 0);
                __GUARD prog_create(m, di,  &di->ups_f[i].fcom1_in);
            }
            if (d<m->NUM_DEVICES-1 || m->MYLOCALID<m->NLOCALP-1){
                di->ups_f[i].com2.OFFCOMM=offcom2;
                di->ups_f[i].com2.LCOMM=LCOMM;
                di->ups_f[i].com2.COMM=1;
                __GUARD prog_create(m, di,  &di->ups_f[i].com2);
                
                __GUARD kernel_fcom_out( di, di->vars,
                                     &di->ups_f[i].fcom2_out, i+1, 2, 0);
                __GUARD prog_create(m, di,  &di->ups_f[i].fcom2_out);
                __GUARD kernel_fcom_in(di ,di->vars,
                                   &di->ups_f[i].fcom2_in, i+1, 2, 0);
                __GUARD prog_create(m, di,  &di->ups_f[i].fcom2_in);
            }
        }
        if (m->GRADOUT){
            for (i=0;i<m->nupdates;i++){
                di->ups_adj[i].center.OFFCOMM=offcom1;
                di->ups_adj[i].center.LCOMM=LCOMM;
                __GUARD prog_create(m, di,  &di->ups_adj[i].center);
                if (d>0 || m->MYLOCALID>0){
                    di->ups_adj[i].com1.OFFCOMM=0;
                    di->ups_adj[i].com1.LCOMM=LCOMM;
                    di->ups_adj[i].com1.COMM=1;
                    __GUARD prog_create(m, di,  &di->ups_adj[i].com1);
                    
                    if (m->BACK_PROP_TYPE==1){
                        __GUARD kernel_fcom_out( di ,di->vars,
                                                &di->ups_adj[i].fcom1_out, i+1, 1, 1);
                        __GUARD prog_create(m, di,  &di->ups_adj[i].fcom1_out);
                        __GUARD kernel_fcom_in( di ,di->vars,
                                               &di->ups_adj[i].fcom1_in, i+1, 1, 1);
                        __GUARD prog_create(m, di,  &di->ups_adj[i].fcom1_in);

                    }
                }
                if (d<m->NUM_DEVICES-1 || m->MYLOCALID<m->NLOCALP-1){
                    di->ups_adj[i].com2.OFFCOMM=offcom2;
                    di->ups_adj[i].com2.LCOMM=LCOMM;
                    di->ups_adj[i].com2.COMM=1;
                    __GUARD prog_create(m, di,  &di->ups_adj[i].com2);
                    
                    if (m->BACK_PROP_TYPE==1){
                        __GUARD kernel_fcom_out(di, di->vars,
                                                &di->ups_adj[i].fcom2_out, i+1, 2, 1);
                        __GUARD prog_create(m, di,  &di->ups_adj[i].fcom2_out);
                        __GUARD kernel_fcom_in(di ,di->vars,
                                               &di->ups_adj[i].fcom2_in, i+1, 2, 1);
                        __GUARD prog_create(m, di,  &di->ups_adj[i].fcom2_in);
                    }
                }
            }
        }
        
        //Create automaticly kernels for gradient, variable inti, sources ...
        /* the sources of each cell (F.h, cl_srccell), before the source
           injection that reads it is created */
        di->src_recs.cl_srccell.size=sizeof(int)*2*m->src_recs.nsmax;
        di->src_recs.cl_srccell.host=NULL;
        __GUARD clbuf_create(di->context_ptr, &di->src_recs.cl_srccell);
        __GUARD kernel_srccells(di, &di->src_recs.srccells);
        __GUARD prog_create(m, di,  &di->src_recs.srccells);
        __GUARD kernel_sources(m, di,  &di->src_recs.sources);
        __GUARD prog_create(m, di,  &di->src_recs.sources);
        
        if (m->VARSOUT>0 || m->GRADOUT || m->RMSOUT || m->RESOUT){
            __GUARD kernel_varout(di, &di->src_recs.varsout);
            __GUARD prog_create(m, di,  &di->src_recs.varsout);
            
            __GUARD kernel_varoutinit(di, &di->src_recs.varsoutinit);
            __GUARD prog_create(m, di,  &di->src_recs.varsoutinit);
        }
        
        __GUARD kernel_varinit(di, m, di->vars, &di->bnd_cnds.init_f, 0);
        __GUARD prog_create(m, di,  &di->bnd_cnds.init_f);
        
        if (m->GRADOUT){
            /* the receivers of each cell (F.h, cl_reccell), before the
               kernels that read it are created */
            di->src_recs.cl_reccell.size=sizeof(int)*2*m->src_recs.ngmax;
            di->src_recs.cl_reccell.host=NULL;
            __GUARD clbuf_create(di->context_ptr, &di->src_recs.cl_reccell);
            __GUARD kernel_reccells(di, &di->src_recs.reccells);
            __GUARD prog_create(m, di,  &di->src_recs.reccells);
            __GUARD kernel_residuals(di,
                                     &di->src_recs.residuals,
                                     m->BACK_PROP_TYPE,
                                     rec_mod_needed(m));
            __GUARD prog_create(m, di,  &di->src_recs.residuals);
            
            /* The gradient-zeroing kernel is needed by both methods now:
             * the DFT correlation accumulates into the same cl_grad buffers. */
            __GUARD kernel_gradinit(di, di->pars, &di->grads.init);
            __GUARD prog_create(m, di,  &di->grads.init);

            if (m->BACK_PROP_TYPE==1){
                __GUARD kernel_varinit(di,m,
                                       di->vars_adj,
                                       &di->bnd_cnds.init_adj, 1);
                __GUARD prog_create(m, di,  &di->bnd_cnds.init_adj);
            }
            else if(m->BACK_PROP_TYPE==2){
                __GUARD kernel_initsavefreqs(di, di->vars,
                                                      &di->grads.initsavefreqs);
                __GUARD prog_create(m, di,  &di->grads.initsavefreqs);
                
                
                kernel_savefreqs(di, di->vars, &di->grads.savefreqs);
                __GUARD prog_create(m, di,  &di->grads.savefreqs);

                /* On-device correlation (assign_modeling_case refuses a case
                 * that has none). */
                if (m->grads.calc_grad.src[0]){
                    di->grads.calc_grad=m->grads.calc_grad;
                    __GUARD prog_create(m, di,  &di->grads.calc_grad);
                    di->grads.calc_grad.wdim=1;
                    di->grads.calc_grad.gsize[0]=parsize;
                }
            }
            
            if (m->GRADSRCOUT){
                __GUARD kernel_init_gradsrc( &di->src_recs.init_gradsrc);
                __GUARD prog_create(m, di,  &di->src_recs.init_gradsrc);
            }
        }
    
        
        /* Receiver-cell residual terms of the gradient: one work-item per
           receiver; the size is set per shot (time_stepping.c). */
        if (m->bnd_cnds.rec_grad_v.name){
            di->bnd_cnds.rec_grad_v=m->bnd_cnds.rec_grad_v;
            __GUARD prog_create(m, di, &di->bnd_cnds.rec_grad_v);
            di->bnd_cnds.rec_grad_v.wdim=1;
            di->bnd_cnds.rec_grad_v.gsize[0]=1;
            if (m->bnd_cnds.rec_grad_s.name){      /* none in SH */
                di->bnd_cnds.rec_grad_s=m->bnd_cnds.rec_grad_s;
                __GUARD prog_create(m, di, &di->bnd_cnds.rec_grad_s);
                di->bnd_cnds.rec_grad_s.wdim=1;
                di->bnd_cnds.rec_grad_s.gsize[0]=1;
            }
        }
        /* Exact CPML adjoint filters (cpml_adj2D.cl): one thread per cell. With
           several subdomains, also the x halo of each inner cut, where they copy
           the exchanged adjoint field (header_vec.cl, CPML_XH0 / CPML_XH1). */
        if (m->bnd_cnds.cpml_adj_v.name){
            di->bnd_cnds.cpml_adj_v=m->bnd_cnds.cpml_adj_v;
            __GUARD prog_create(m, di, &di->bnd_cnds.cpml_adj_v);
            di->bnd_cnds.cpml_adj_s=m->bnd_cnds.cpml_adj_s;
            __GUARD prog_create(m, di, &di->bnd_cnds.cpml_adj_s);
            di->bnd_cnds.cpml_adj_v.wdim=m->NDIM;
            di->bnd_cnds.cpml_adj_s.wdim=m->NDIM;
            for (i=0;i<m->NDIM;i++){
                di->bnd_cnds.cpml_adj_v.gsize[i]=di->N[i];
                di->bnd_cnds.cpml_adj_s.gsize[i]=di->N[i];
            }
            {
                int nhx = ((d>0 || m->MYLOCALID>0) ? m->FDOH : 0)
                        + ((d<m->NUM_DEVICES-1 || m->MYLOCALID<m->NLOCALP-1) ? m->FDOH : 0);
                di->bnd_cnds.cpml_adj_v.gsize[m->NDIM-1]+=nhx;
                di->bnd_cnds.cpml_adj_s.gsize[m->NDIM-1]+=nhx;
            }
        }
        //TODO Boundary conditions should be included in the update kernel
        //TODO Adjoint free surface
        if (m->FREESURF==1){
            di->bnd_cnds.surf=m->bnd_cnds.surf;
            __GUARD prog_create(m, di,  &di->bnd_cnds.surf);
            di->bnd_cnds.surf.wdim=m->NDIM-1;
            for (i=1;i<m->NDIM;i++){
                di->bnd_cnds.surf.gsize[i-1]=di->N[i];
            }
            if (m->GRADOUT){
                di->bnd_cnds.surf_adj=m->bnd_cnds.surf_adj;
                __GUARD prog_create(m, di,  &di->bnd_cnds.surf_adj);
                di->bnd_cnds.surf_adj.wdim=m->NDIM-1;
                for (i=1;i<m->NDIM;i++){
                    di->bnd_cnds.surf_adj.gsize[i-1]=di->N[i];
                }
                if (m->bnd_cnds.surf_grad.name){
                    di->bnd_cnds.surf_grad=m->bnd_cnds.surf_grad;
                    __GUARD prog_create(m, di, &di->bnd_cnds.surf_grad);
                    di->bnd_cnds.surf_grad.wdim=m->NDIM-1;
                    for (i=1;i<m->NDIM;i++){
                        di->bnd_cnds.surf_grad.gsize[i-1]=di->N[i];
                    }
                }
                if (m->bnd_cnds.surf_adj_fold.name){
                    di->bnd_cnds.surf_adj_fold=m->bnd_cnds.surf_adj_fold;
                    __GUARD prog_create(m, di, &di->bnd_cnds.surf_adj_fold);
                    di->bnd_cnds.surf_adj_fold.wdim=m->NDIM-1;
                    for (i=1;i<m->NDIM;i++){
                        di->bnd_cnds.surf_adj_fold.gsize[i-1]=di->N[i];
                    }
                }
            }
        }
        
        //TODO Create automatically the kernel for saving boundary
        //TODO Implement random boundaries instead
        if ((m->GRADOUT || m->INPUTRES) && m->BACK_PROP_TYPE==1){
            di->grads.savebnd=m->grads.savebnd;
            __GUARD prog_create(m, di,  &di->grads.savebnd);
            if (m->FP16==0 || di->frame_cells){
                di->grads.savebnd.gsize[0]=di->NBND;    // one work-item per cell
            }
            else{
                di->grads.savebnd.gsize[0]=di->NBND/2;
            }
            di->grads.savebnd.wdim=1;
        }
        if (!state && m->printkernels == 1){
            fprintf(stdout, "Printing kernels for device %d\n\n", d);
            for (i=0; i < di->nprogs; i++){
                fprintf(stdout, "Kernel %s\n\n", di->progs[i]->name);
                fprintf(stdout, "%s\n\n", di->progs[i]->src);
            }
        }
    }
    
    int adj = 0;
    if (m->GRADOUT && m->BACK_PROP_TYPE==1){
        adj=1;
    }
    __GUARD event_dependency(m, dev, adj);

    /* (A broadcast of state by the failed process alone was here: a collective the others never
       entered. The processes now agree on start-up errors in main, SeisCL_MPI.c.) */


    return state;


}
