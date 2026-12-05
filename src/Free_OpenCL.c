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

void clbuf_free(device *dev, clbuf *buf){

    if (buf->mem) MEMFREE(buf->mem);
    buf->mem = NULL;
    
    #ifdef __SEISCL__
    
    if (buf->free_pin && buf->pin){
        clEnqueueUnmapMemObject(dev->queuecomm,
                                              buf->pin,
                                              buf->host,
                                              0,
                                              NULL,
                                              NULL);
        clReleaseMemObject(buf->pin);
    }
    else if (buf->free_host){
        GFree(buf->host);
    }
    buf->pin = NULL;
    #else
    /* Free only what this buffer owns: malloc'd memory (free_host) or pinned
       memory from clbuf_create_pin (free_pin). Other host pointers are
       borrowed (model parameters, constants, sources, the forward copy in
       vars_adj); calling cuMemFreeHost on them is an invalid free. */
    if (buf->free_host){
        GFree(buf->host);
    }
    else if (buf->free_pin && buf->host){
        cuMemFreeHost(buf->host);
    }
    #endif
    // Reset, so that a second clbuf_free on the same buffer does nothing.
    buf->host = NULL;
    buf->free_host = 0;
    buf->free_pin = 0;


}

void clprogram_freeCL(clprogram * prog){
    
    #ifdef __SEISCL__
    if (prog->kernel ) clReleaseKernel(prog->kernel);
    if (prog->prog) clReleaseProgram(prog->prog);
    #else
    if (prog->module) cuModuleUnload(prog->module);
    if (prog->prog) free(prog->prog);
    #endif
    
}

void clprogram_freeGL(clprogram * prog){
    int i;
    if (prog->input_list){
        for (i=0;i<prog->ninputs;i++){
            GFree(prog->input_list[i]);
        }
        GFree(prog->input_list);
    }
}

void variable_freeCL(device *dev, variable * var){
    
    clbuf_free(dev, &var->cl_var);
    clbuf_free(dev, &var->cl_varout);
    clbuf_free(dev, &var->cl_varbnd);
    clbuf_free(dev, &var->cl_fvar);
    clbuf_free(dev, &var->cl_fvar_f);
    clbuf_free(dev, &var->cl_var_e);
    clbuf_free(dev, &var->cl_fvar_adj);
    clbuf_free(dev, &var->cl_buf1);
    clbuf_free(dev, &var->cl_buf2);
    clbuf_free(dev, &var->cl_var_res);
    clbuf_free(dev, &var->cl_out_all);
    clbuf_free(dev, &var->cl_res_all);
    
}
void variable_adj_freeCL(device *dev, variable * var){
    
    clbuf_free(dev, &var->cl_var);
    clbuf_free(dev, &var->cl_varbnd);
    clbuf_free(dev, &var->cl_fvar);
    clbuf_free(dev, &var->cl_fvar_f);
    clbuf_free(dev, &var->cl_var_e);
    clbuf_free(dev, &var->cl_fvar_adj);
    clbuf_free(dev, &var->cl_buf1);
    clbuf_free(dev, &var->cl_buf2);
    clbuf_free(dev, &var->cl_var_res);
    
}

void variable_freeGL(variable * var){


    GFree(var->gl_varout);
    if (var->gl_varin){
        GFree(var->gl_varin[0]);
    }
    GFree(var->gl_varin);
    if (var->gl_var_res){
        GFree(var->gl_var_res[0]);
    }
    GFree(var->gl_var_res);
    GFree(var->gl_mov);
    GFree(var->var2ave);
    
}

void parameter_freeCL(device *dev, parameter * par){
    
    clbuf_free(dev, &par->cl_par);
    clbuf_free(dev, &par->cl_raw);
    clbuf_free(dev, &par->cl_gradrec);
    clbuf_free(dev, &par->cl_pwork);
    clbuf_free(dev, &par->cl_gwork);
    clbuf_free(dev, &par->cl_grad);
    clbuf_free(dev, &par->cl_H);
}

void parameter_freeGL(parameter * par){
    
    GFree(par->gl_par);
    GFree(par->gl_grad);
    GFree(par->gl_gradrec);
    GFree(par->gl_H);
}

void constants_freeCL(device *dev, constants *cst){
    
    clbuf_free(dev, &cst->cl_cst);
}

void constants_freeGL(constants *cst){
    
    GFree(cst->gl_cst);
}

void sources_records_freeCL(device *dev, sources_records * src_rec){
    
    clbuf_free(dev, &src_rec->cl_src);
    clbuf_free(dev, &src_rec->cl_src_pos);
    clbuf_free(dev, &src_rec->cl_rec_pos);
    clbuf_free(dev, &src_rec->cl_recmod);
    clbuf_free(dev, &src_rec->cl_reccell);
    clbuf_free(dev, &src_rec->cl_srccell);
    clbuf_free(dev, &src_rec->cl_grad_src);
    
    clprogram_freeCL(&src_rec->sources);
    clprogram_freeCL(&src_rec->reccells);
    clprogram_freeCL(&src_rec->srccells);
    clprogram_freeCL(&src_rec->varsout);
    clprogram_freeCL(&src_rec->varsoutinit);
    clprogram_freeCL(&src_rec->residuals);
    clprogram_freeCL(&src_rec->init_gradsrc);
    
}

void sources_records_freeGL(sources_records * src_rec){
    
   
    clprogram_freeGL(&src_rec->sources);
    clprogram_freeGL(&src_rec->varsout);
    clprogram_freeGL(&src_rec->varsoutinit);
    clprogram_freeGL(&src_rec->residuals);
    clprogram_freeGL(&src_rec->init_gradsrc);
    
    GFree(src_rec->nsrc);
    GFree(src_rec->nrec);
    if  (src_rec->src){
        GFree(src_rec->src[0]);
    }
    GFree(src_rec->src);
    if  (src_rec->gradsrc){
        GFree(src_rec->gradsrc[0]);
    }
    GFree(src_rec->gradsrc);
    if  (src_rec->src_pos){
        GFree(src_rec->src_pos[0]);
    }
    GFree(src_rec->src_pos);
    if  (src_rec->rec_pos){
        GFree(src_rec->rec_pos[0]);
    }
    GFree(src_rec->rec_pos);
    GFree(src_rec->src_scales);
    GFree(src_rec->res_scales);
    GFree(src_rec->recmod);
    
}

void update_freeCL(update * up){
    
    clprogram_freeCL(&up->center);
    clprogram_freeCL(&up->com1);
    clprogram_freeCL(&up->com2);
    clprogram_freeCL(&up->fcom1_out);
    clprogram_freeCL(&up->fcom2_out);
    clprogram_freeCL(&up->fcom1_in);
    clprogram_freeCL(&up->fcom2_in);
    GFree(up->v2com)
}

void update_freeGL(update * up){
    
    clprogram_freeGL(&up->center);
    clprogram_freeGL(&up->com1);
    clprogram_freeGL(&up->com2);
    clprogram_freeGL(&up->fcom1_out);
    clprogram_freeGL(&up->fcom2_out);
    clprogram_freeGL(&up->fcom1_in);
    clprogram_freeGL(&up->fcom2_in);
    GFree(up->v2com)
}

void boundary_conditions_freeCL(boundary_conditions * bnd){
    
    clprogram_freeCL(&bnd->surf);
    clprogram_freeCL(&bnd->surf_adj);
    clprogram_freeCL(&bnd->surf_adj_fold);
    clprogram_freeCL(&bnd->cpml_adj_v);
    clprogram_freeCL(&bnd->rec_grad_v);
    clprogram_freeCL(&bnd->rec_grad_s);
    clprogram_freeCL(&bnd->surf_grad);
    clprogram_freeCL(&bnd->cpml_adj_s);
    clprogram_freeCL(&bnd->init_f);
    clprogram_freeCL(&bnd->init_adj);

}

void boundary_conditions_freeGL(boundary_conditions * bnd){
    
    clprogram_freeGL(&bnd->surf);
    clprogram_freeGL(&bnd->surf_adj);
    clprogram_freeGL(&bnd->surf_adj_fold);
    clprogram_freeGL(&bnd->cpml_adj_v);
    clprogram_freeGL(&bnd->rec_grad_v);
    clprogram_freeGL(&bnd->rec_grad_s);
    clprogram_freeGL(&bnd->surf_grad);
    clprogram_freeGL(&bnd->cpml_adj_s);
    clprogram_freeGL(&bnd->init_f);
    clprogram_freeGL(&bnd->init_adj);
    
}

void gradients_freeCL(gradients * grad){
    
    clprogram_freeCL(&grad->init);
    clprogram_freeCL(&grad->savefreqs);
    clprogram_freeCL(&grad->initsavefreqs);
    clprogram_freeCL(&grad->savebnd);
    clprogram_freeCL(&grad->calc_grad);
    
}

void gradients_freeGL(gradients * grad){
    
    clprogram_freeGL(&grad->init);
    clprogram_freeGL(&grad->savefreqs);
    clprogram_freeGL(&grad->initsavefreqs);
    clprogram_freeGL(&grad->savebnd);
    clprogram_freeGL(&grad->calc_grad);
    
}

void device_free(device * dev){
    #ifndef __SEISCL__
    /* Module unloads and frees act on the current context: make it this
       device's one (the caller, e.g. PyTorch, may have another current). */
    if (dev->context) cuCtxSetCurrent(dev->context);
    #endif
    int i;
    
    if (dev->vars){
        for (i=0;i<dev->nvars;i++){
            variable_freeCL(dev, &(dev->vars[i]));
        }
        GFree(dev->vars);
    }
    if (dev->vars_adj){
        for (i=0;i<dev->nvars;i++){
            variable_adj_freeCL(dev, &dev->vars_adj[i]);
        }
        GFree(dev->vars_adj);
    }
    if (dev->pars){
        for (i=0;i<dev->npars;i++){
            parameter_freeCL(dev, &dev->pars[i]);
        }
        GFree(dev->pars);
    }
    if (dev->csts){
        for (i=0;i<dev->ncsts;i++){
            constants_freeCL(dev, &dev->csts[i]);
        }
        GFree(dev->csts);
    }
    if (dev->trans_vars){
        for (i=0;i<dev->ntvars;i++){
            variable_freeCL(dev, &dev->trans_vars[i]);
        }
        GFree(dev->trans_vars);
    }
    if (dev->ups_f){
        for (i=0;i<dev->nupdates;i++){
            update_freeCL(&dev->ups_f[i]);
        }
        GFree(dev->ups_f);
    }
    if (dev->ups_adj){
        for (i=0;i<dev->nupdates;i++){
            update_freeCL(&dev->ups_adj[i]);
        }
        GFree(dev->ups_adj);
    }
    
    sources_records_freeCL(dev, &dev->src_recs);
    gradients_freeCL(&dev->grads);
    boundary_conditions_freeCL(&dev->bnd_cnds);
    clprogram_freeCL(&dev->par_avg.prep_reduce);
    clprogram_freeCL(&dev->par_avg.prep_store);
    clprogram_freeCL(&dev->par_avg.tausipkp);
    clprogram_freeCL(&dev->par_avg.tausipjp);
    clprogram_freeCL(&dev->par_avg.tausjpkp);
    clbuf_free(dev, &dev->par_avg.prep_red);
    clbuf_free(dev, &dev->par_avg.prep_cst);
    clprogram_freeCL(&dev->dio.gather);
    clprogram_freeCL(&dev->dio.res_scale);
    clprogram_freeCL(&dev->dio.recgrad);
    clprogram_freeCL(&dev->dio.recgrad_add);
    clprogram_freeCL(&dev->dio.add_out);
    clprogram_freeCL(&dev->dio.recmod);
    clbuf_free(dev, &dev->dio.recpar);
    clbuf_free(dev, &dev->dio.recpar_all);
    clbuf_free(dev, &dev->dio.stage);
    clbuf_free(dev, &dev->dio.red);
    clbuf_free(dev, &dev->dio.cst);
    clbuf_free(dev, &dev->dio.acc);
    clprogram * gpp[12] = {&dev->gp.cvt, &dev->gp.addrec, &dev->gp.scale, &dev->gp.unbuoy,
                           &dev->gp.trho, &dev->gp.tmu_w, &dev->gp.tmu_pass, &dev->gp.ttau_pass,
                           &dev->gp.edge, &dev->gp.sn_pre, &dev->gp.sn_post, &dev->gp.chain};
    for (int k=0;k<12;k++) clprogram_freeCL(gpp[k]);
    clbuf_free(dev, &dev->gp.cst);
    clbuf_free(dev, &dev->gp.w);
    clbuf_free(dev, &dev->gp.valid);
    clbuf_free(dev, &dev->gp.gm);
    clbuf_free(dev, &dev->gp.gt);
    clbuf_free(dev, &dev->gp.cm);
    clbuf_free(dev, &dev->gp.ct);
    clbuf_free(dev, &dev->gp.stage);
    
    if (dev->queue) QUEUEFREE(dev->queue);
    if (dev->queuecomm) QUEUEFREE(dev->queuecomm);
    if (dev->cuda_null) MEMFREE(dev->cuda_null);
    #ifndef __SEISCL__
    // Release, not destroy: connect_devices() retained the device's primary
    // context, which is shared with anything else in this process using CUDA
    // (e.g. PyTorch). Destroying it would pull it out from under them.
    if (dev->context) cuDevicePrimaryCtxRelease(dev->cudev);
    #endif
    
}

void model_free(model * m){
    int i;
    
    if (m->vars){
        for (i=0;i<m->nvars;i++){
            variable_freeGL(&m->vars[i]);
        }
        GFree(m->vars);
    }
    if (m->vars_adj){
        for (i=0;i<m->nvars;i++){
            variable_freeGL(&m->vars_adj[i]);
        }
        GFree(m->vars_adj);
    }
    if (m->pars){
        for (i=0;i<m->npars;i++){
            parameter_freeGL(&m->pars[i]);
        }
        GFree(m->pars);
    }
    if (m->csts){
        for (i=0;i<m->ncsts;i++){
            constants_freeGL(&m->csts[i]);
        }
        GFree(m->csts);
    }
    if (m->trans_vars){
        for (i=0;i<m->ntvars;i++){
            variable_freeGL(&m->trans_vars[i]);
        }
        GFree(m->trans_vars);
    }
    if (m->ups_f){
        for (i=0;i<m->nupdates;i++){
            update_freeGL(&m->ups_f[i]);
        }
        GFree(m->ups_f);
    }
    if (m->ups_adj){
        for (i=0;i<m->nupdates;i++){
            update_freeGL(&m->ups_adj[i]);
        }
        GFree(m->ups_adj);
    }

    sources_records_freeGL(&m->src_recs);
    gradients_freeGL(&m->grads);
    boundary_conditions_freeGL(&m->bnd_cnds);
    
    GFree(m->no_use_GPUs);
    #ifdef __SEISCL__
    if (m->context) clReleaseContext(m->context);
    #endif
    
}

int Free_OpenCL(model * m, device * dev)  {
    // Free all memory contained in all structures listed in F.h
    int d;
    if (dev){
        /* Drain every device before freeing anything. After a failed launch
           on one device (error path), the other devices may still have
           asynchronous copies queued that read or write pinned host buffers
           (boundary frames, halo staging); freeing those buffers first makes
           the copy engine fault on an unmapped page (Xid 31), which can wedge
           the driver. Errors are ignored here: a device in an error state
           returns at once, and the others really wait. */
        for (d=0;d<m->NUM_DEVICES;d++){
            #ifdef __SEISCL__
            if (dev[d].queue) clFinish(dev[d].queue);
            if (dev[d].queuecomm) clFinish(dev[d].queuecomm);
            #else
            if (dev[d].context){
                cuCtxSetCurrent(dev[d].context);
                cuCtxSynchronize();
            }
            #endif
        }
        for (d=0;d<m->NUM_DEVICES;d++){
            device_free( &dev[d]);
        }
    }
    GFree(dev);
    model_free(m);
    
    return 0;
}
