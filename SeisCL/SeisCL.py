#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interface to SeisCL
"""
import h5py as h5
import numpy as np
import subprocess
import os
import shutil
from obspy.core import Trace, Stream
from obspy.io.segy.segy import _read_segy

import matplotlib as mpl
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
mpl.rcParams['hatch.linewidth'] = 0.5

class SeisCLError(Exception):
    pass

csts = [ 'N', 'ND', 'dh', 'dt', 'NT', 'freesurf', 'FDORDER', 'MAXRELERROR',
        'L', 'f0', 'FL', 'src_pos', 'rec_pos', 'src', 'abs_type', 'VPPML',
        'NPOWER', 'FPML', 'K_MAX_CPML', 'nab', 'abpc', 'pref_device_type',
        'no_use_GPUs', 'MPI_NPROC_SHOT', 'nmax_dev', 'back_prop_type',
        'param_type', 'gradfreqs', 'tmax', 'tmin', 'scalerms',
        'scalermsnorm', 'scaleshot',
        'fmin', 'fmax', 'gradout', 'Hout', 'gradsrcout', 'seisout', 'resout',
        'rmsout', 'movout', 'restype', 'inputres', 'FP16', 'dftout', 'gradabs',
        'dft_osamp', 'dft_step']

SOURCE_TYPES = {
    "Fx": 0,
    "Fy": 1,
    "Fz": 2,
    "pressure": 100,
    "explosive": 100,
    "Sxx": 4,
    "Syy": 5,
    "Szz": 6,
    "Sxz": 7,
    "Sxy": 8,
    "Syz": 9,
}


class SeisCL:
    """ A class that implements an interface to SeisCL
        (https://github.com/gfabieno/SeisCL.git)
    """

    def __init__(self,

                 N:  np.ndarray = None, ND: int = 2, dh: float = 10,
                 dt: float = 0.0008, NT: int = 875,

                 L: int = 0, f0: float = 15, FL: np.ndarray = np.array(15),

                 FDORDER: int = 8, MAXRELERROR: int = 1, FP16: int = 0,

                 src_pos_all:  np.ndarray = np.empty((5, 0)),
                 rec_pos_all:  np.ndarray = np.empty((8, 0)),
                 src_all:  np.ndarray = None,

                 freesurf: int = 0, abs_type: int = 1,
                 VPPML: float = 3500, NPOWER: float = 2,  FPML: float = 15,
                 K_MAX_CPML: float = 2, nab: int = 16, abpc: float = 6,

                 with_docker: bool = False, with_mpi: bool = False,
                 NP: int = 1, pref_device_type: int = 4,
                 MPI_NPROC_SHOT: int = 1, nmax_dev: int = 1,
                 no_use_GPUs:  np.ndarray = np.array([-1]),

                 gradout: int = 0, Hout: int = 0, gradsrcout: int = 0,
                 back_prop_type: int = 1, cropgrad=True, gradabs: int = 0,
                 gradfreqs:  np.ndarray = np.empty((1, 0)), param_type: int = 0,
                 tmax: float = 0, tmin: float = 0, fmin: float = 0,
                 fmax: float = 0, filter_offset: bool = False,
                 offmin: float = -float('Inf'), offmax: float = float('Inf'),
                 inputres: int = 0, restype: int = 0, scalerms: int = 0,
                 scalermsnorm: int = 0, scaleshot: int = 0,

                 seisout: int = 2, resout: int = 0, rmsout: int = 0,
                 movout: int = 0, dftout: int = 0,
                 dft_osamp: float = 64.0, dft_step: int = 0,

                 file: str = "SeisCL", workdir: str = "./seiscl",
                 ):
        """
        Parameters defining the spatial and temporal grid

        :param N:   Grid size [NZ, NX] in 2D or [NZ, NY, NX] in 3D
        :param ND:  Flag for dimension. 3: 3D, 2: 2D P-SV, 21: 2D
                    SH, 22: 2D acoustic
        :param dh:  Grid spatial spacing
        :param dt:  Time step size
        :param NT:  Number of time steps


        Parameters for the Generalized Standard linear solid implementing
        seismic attenuation.

        :param L:   Number of attenuation mechanism (L=0 elastic)
        :param f0:  Central frequency of the relaxation. Also used as the peak
                    frequency of the default rickerwavelet source
        :param FL:  Frequencies of the attenuation mechanism


        Parameters of the finite difference stencils

        :param FDORDER:          Order of the finite difference stencil
                                 Values: 2, 4, 6, 8, 10, 12
        :param MAXRELERROR:      Select method to compute FD coefficients
                                 0: Taylor-coeff.
                                 Holberg-coeff with maximum phase velocity error
                                 1: 0.1 % 2: 0.5 % 3: 1.0 % 4: 3.0 %
                                 Holberg coefficients allow fewer points per
                                 wavelength, but their phase-velocity error
                                 does not vanish on a finer grid: with 1, a
                                 wave is off by up to 0.1 % of its travel
                                 time (3-5 % RMS against an exact solution
                                 after 1000 m). Use 0 to compare with an
                                 analytical solution or another code.
        :param FP16:             precision: 0: float; 1: float, two cells per
                                 thread (needs N[0] even); 2: storage in half
                                 precision, computation in float (CUDA, faster
                                 in memory, less accurate). Half-precision
                                 arithmetic (3) is in the tags v1.0.0-v1.1.1
                                 only.


        Parameters controlling the acquisition

        :param src_pos_all:      Position of all shots containted in dataset
                                 Array [sx sy sz srcid src_type] x nb sources
                                 The same srcid are fired simulatneously.
                                 Supported src_type values include:
                                 100: explosive/pressure,
                                 0/1/2: point forces Fx/Fy/Fz,
                                 4-9: stress-rate sources Sxx/Syy/Szz/Sxz/Sxy/Syz
                                 The dictionary SOURCE_TYPES provides a mapping.
                                 See NOTE below for details on source units.
        :param rec_pos_all:      Position of all the receivers in the dataset
                                 Array [gx gy gz srcid recid - - -] x nb traces
                                 srcid is the source number
                                 recid is the trace number in the record
        :param src_all:          Source signals. NT x number of sources.
                                 No scaling is applied: at each time step,
                                 dt * src is added to the source variable of
                                 the source cell (see NOTE below).

        **Source units and scaling**

        NOTE: SeisCL solves the first-order velocity-stress elastic (or
        acoustic) wave equations in the form::

            ∂t v_i  = (1/ρ) ∂j σ_ij   + s_vi
            ∂t σ_ij = λ δ_ij ∂k v_k  + μ (∂i v_j + ∂j v_i) + s_σij

        In the current SeisCL implementation, ``s_vi`` and ``s_σij`` are
        inserted directly into the right-hand side of these equations without
        unit normalization. As a result, reciprocity is not respected. To
        ensure reciprocity, the user should apply the following conversions:

        - For deformation rate density s_σ (1/s) (source_type=3-8, 100)::

              s_σij = -λ Tr(s_ij)δ_ij   + 2μ s_ij

        - For a point force f_i (N) in 3D, or a line force f_i (N/m) in 2D
          (source_type=0,1,2), with ρ at the velocity node::

              s_vi = (1/ρ) f_i / dh^ND

        What a signal sample s means physically (ND = 2 or 3, z down):

        - force (0, 1, 2): s is s_vi (m/s^2), i.e. the force ρ dh^ND s;
        - explosive (100): s/ND is added to each normal stress, i.e. the
          moment rate dM_ii/dt = -dh^ND s/ND (moment per unit length in 2D);
        - stress (4-9): s is added to σ_ij, i.e. dM_ij/dt = -dh^ND s.

        The minus sign is the usual one of a moment tensor source,
        ∂t σ_ij = ... - dM_ij/dt δ(x).

        This scaling solves the reciprocal wave equation given by::

            ρ∂t v_i - ∂j σ_ij = si
            -sijkl ∂t σ_ij + (∂i v_j + ∂j v_i)/2 = s_ij

        with the compliance tensor sijkl defined as the inverse of the
        stiffness, here cijkl = λ δ_ij δ_kl + μ (δ_ik δ_jl + δ_il δ_jk).

        Parameters defining the Boundary conditions

        :param freesurf:         Free surface: 0: none, 1: stress-image
                                 (Levander, 1988), 2: improved vacuum
                                 formulation (Zeng et al., 2012,
                                 doi:10.1190/geo2011-0067.1)
        :param abs_type:         Absorbing boundary type:
                                 1: CPML, 2: Absorbing layer of Cerjan
        :param VPPML:            Vp velocity near CPML boundary
        :param NPOWER:           Exponent used in CMPL frame update
        :param FPML:             Dominant frequency of the wavefield
        :param K_MAX_CPML:       Coefficient involved in CPML
                                 (may influence simulation stability)
        :param nab:              Width in grid points of the absorbing layer
        :param abpc:             Exponential decay for absorbing layer of Cerjan


        Parameters controlling parallelization

        :param with_docker:      If True, use a docker implementation of SeisCL
        :param with_mpi:         Use mpi parallelization (True) or not.
        :param NP:               Number of MPI processes to launch
        :param pref_device_type: Type of processor used (OpenCL version):
                                 2: CPU, 4: GPU, 8: Accelerator
        :param MPI_NPROC_SHOT:   Maximum number of MPI process (nodes or gpus)
                                 involved in domain decomposition
        :param nmax_dev:         Maximum number of GPUs per process
        :param no_use_GPUs:      Array of device numbers that should not be used


        Parameters controlling how the gradient is computed.

        :param gradout:          Output gradient 1:yes, 0: no
        :param Hout:             Output approximate Hessian 1:yes, 0: no
        :param gradsrcout:       Output source gradient 1:yes, 0: no
        :param back_prop_type:   Type of gradient calculation:
                                 1: backpropagation (elastic only)
                                 2: Discrete Fourier transform
        :param cropgrad:         If true, when calling read_grad, the gradient
                                 in the absorbing boundaries are set to 0.
        :param gradabs:          1: with back_prop_type=1, save the forward
                                 wavefield in the whole absorbing layers at
                                 every time step, so that the gradient there
                                 is exact (it is then not cropped). Cerjan
                                 layers (abs_type=2) only. Memory: about
                                 (number of layer cells) x (number of
                                 wavefield variables) x 4 bytes x NT.
        :param gradfreqs:        Frequencies (Hz) of the gradient with
                                 back_prop_type=2 (DFT). Each is used at the
                                 DFT bin floor(f/df), df = 1/(NT*dt); a value
                                 below df falls in bin 0 (zero frequency).
                                 Bin 0 and the Nyquist bin count half (each
                                 other bin stands for +f and -f). To match
                                 the time-domain gradient (accuracy tests),
                                 include bin 0: for L>0 it carries the static
                                 part of the end-of-record terms, and without
                                 it a record that ends with waves in the grid
                                 is off by several % near the receivers. A
                                 band of frequencies for FWI does not need it.
                                 The result is the gradient of the misfit
                                 restricted to these bins, NOT of the
                                 time-domain misfit: it equals
                                 back_prop_type=1 only with every bin up to
                                 the Nyquist frequency of the record. Measured
                                 2-D, 2026-11-14 (FD of the time-domain
                                 misfit): bins 4 df .. 5 f0 give vs -1.2 to 13
                                 and rho 0.4-1.7 with force sources or velocity
                                 receivers (vp within a few %); bins 1 .. 5 f0
                                 give vs 0.79, rho 0.64; every bin gives vs
                                 0.96-0.99, rho 1.01-1.07. With a pressure
                                 source and pressure receivers the choice
                                 matters much less (earlier note, 2026-09-02:
                                 a sparse selection skewed vp/vs/rho by 1.8x).
        :param dft_step:         back_prop_type=2 only. Accumulate the DFT of
                                 the wavefields every dft_step time steps
                                 instead of every step. The DFT accumulation
                                 can be most of the cost of a DFT gradient
                                 (85 % of the GPU time with L=3 and 10
                                 frequencies), so a larger step is faster. Its error is aliasing: the
                                 wavefield energy above the sampling Nyquist
                                 frequency 1/(2 dft_step dt) folds onto the
                                 gradient frequencies. It must therefore be
                                 well above max(gradfreqs) and above most of
                                 the source spectrum; a step with Nyquist
                                 frequency <= max(gradfreqs) is refused.
                                 Measured 2026-11-27 (Quadro P6000,
                                 SeisCL.torch, L=3, 10 gradfreqs 5-23 Hz,
                                 Ricker source, dt 1 ms, FD order 4), time
                                 of one gradient and largest difference to
                                 dft_step=1, relative to the gradient
                                 maximum:
                                   dft_step 1:  2-D 28.1 s, 3-D 63.3 s, 0
                                   dft_step 3:  11.7 s, 27.5 s, 0.14 %
                                   dft_step 6:   7.6 s, 18.6 s, 0.42 %
                                   dft_step 11:  5.8 s, 14.4 s, 0.69 %
                                 (2-D 1000x1000 cells, 2000 steps; 3-D 128^3,
                                 1000 steps.) The gain is smaller with fewer
                                 frequencies or mechanisms, and with this
                                 class, which also pays a start-up per run
                                 (L=1, 7 frequencies, 1000x1000: 1.7x at
                                 dft_step=5). The error is largest at the
                                 source and receiver cells. Make NT (or tmax - tmin) a
                                 multiple of dft_step: otherwise the DFT bins
                                 df = 1/(NTNYQ dft_step dt) differ slightly
                                 from 1/(NT dt) and from one step to another.
                                 Use dft_step=1 for accuracy tests against
                                 back_prop_type=1 or finite differences.
                                 0 (default): automatic, the step is
                                 ceil(1/(dft_osamp max(gradfreqs) dt)), which
                                 is 1 for the usual dt but larger when
                                 max(gradfreqs) dt < 1/64. read_dft()
                                 returns the step used (DTNYQ).
        :param dft_osamp:        back_prop_type=2, when dft_step=0 only:
                                 sampling rate of the DFT as a multiple of
                                 max(gradfreqs) (default 64). Prefer
                                 dft_step.
        :param param_type:       Type of parametrization:
                                 0:(rho,vp,vs,taup,taus)
                                 1:(rho, M, mu, taup, taus),
                                 2:(rho, Ip, Is, taup, taus)
        :param tmax:             Maximum time of gradient computation
        :param tmin:             Minimum time of gradient computation
        :param fmin:             Maximum frequency of gradient. A butterworh
                                 filter is used to remove frequencies lower
                                 than fmin
        :param fmax:             Minimum frequency of gradient. A butterworh
                                 filter is used to remove frequencies lower
                                 than fmin
        :param filter_offset:    If true, will only allow the minimum and
                                 maximum offset during computation
        :param offmin:           Maximum offset to compute
        :param offmax:           Minimum offset to compute
        :param inputres:         If 1, the gradient computation needs the
                                 residuals (adjoint sources) to be provided.
                                 This allows to  compute the cost and adjoint
                                 sources in python, providing more flexibility.
                                 If 0, SeisCL computes the cost and adjoint
                                 sources.


        The rest of these parameters apply if inputres=0

        :param restype:          Type of costfunction
                                 0: l2 cost. 1: Cross-correlation of traces
        :param scalerms:         Scale each modeled and recorded traces
                                 according to its rms value, then scale residual
                                 by recorded trace rms when computing cost
        :param scalermsnorm:     Scale each modeled and recorded traces
                                 according to its rms value before computing
                                 cost
        :param scaleshot:        Scale all of the traces in each shot by the
                                 shot total rms value when computing cost


        Parameters setting the type of outputs

        :param seisout:          Output seismograms
                                 1: output velocities,
                                 2: output pressure,
                                 3: output stresses, output everything
        :param resout:           Output residuals 1:yes, 0: no
        :param rmsout:           Output rms value of the cost 1:yes, 0: no
        :param movout:           Output movie every n frames
        :param dftout:           Debug: 1 to dump the raw forward and adjoint
                                 DFT wavefield buffers accumulated by
                                 savefreqs (back_prop_type=2 only, single
                                 device, single shot). Read with read_dft().
                                 Lets the DFT spectra be validated on their own,
                                 independently of the gradient correlation.


        Parameters for file creation

        :param file:            Base name of the file to create for SeisCL.
                                Created files will be appended thr right suffix,
                                i.e. the model file will be file_model.mat
        :param workdir:         The name of the directory in which to create
                                the file for SeisCL
        """

        self.N = N
        self.ND = ND
        self.dh = dh
        self.dt = dt
        self.NT = NT

        self.L = L
        self.f0 = f0
        self.FL = FL

        self.FDORDER = FDORDER
        self.MAXRELERROR = MAXRELERROR
        self.FP16 = FP16

        self.src_pos_all = src_pos_all
        self.rec_pos_all = rec_pos_all
        self.src_all = src_all
        self.src_pos = None
        self.rec_pos = None
        self.src = None

        self.freesurf = freesurf
        self.abs_type = abs_type
        self.VPPML = VPPML
        self.NPOWER = NPOWER
        self.FPML = FPML
        self.K_MAX_CPML = K_MAX_CPML
        self.nab = nab
        self.abpc = abpc

        self.with_docker = with_docker
        self.with_mpi = with_mpi
        self.NP = NP
        self.pref_device_type = pref_device_type
        self.MPI_NPROC_SHOT = MPI_NPROC_SHOT
        self.nmax_dev = nmax_dev
        self.no_use_GPUs = no_use_GPUs
        # __________Check if SeisCL exists and choose the implementation________
        self.progname = 'SeisCL_MPI'
        self.docker_name = 'seiscl:v0'
        if shutil.which(self.progname):
            if shutil.which("mpirun"):
                self.with_mpi = True
        elif shutil.which("docker"):
            pipes = subprocess.Popen("docker inspect --type=image "
                                     + self.docker_name,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, shell=True)
            stdout, stderr = pipes.communicate()
            if stderr:
                raise SeisCLError("No working SeisCL program found")
            else:
                self.with_docker = True
        else:
            raise SeisCLError("No working SeisCL program found")

        self.gradout = gradout
        self.Hout = Hout
        self.gradsrcout = gradsrcout
        self.back_prop_type = back_prop_type
        self.cropgrad = cropgrad
        self.gradabs = gradabs
        self.gradfreqs = gradfreqs
        self.param_type = param_type
        self.tmax = tmax
        self.tmin = tmin
        self.fmin = fmin
        self.fmax = fmax
        self.filter_offset = filter_offset
        self.offmin = offmin
        self.offmax = offmax
        self.inputres = inputres

        self.restype = restype
        self.scalerms = scalerms
        self.scalermsnorm = scalermsnorm
        self.scaleshot = scaleshot

        self.seisout = seisout
        self.resout = resout
        self.rmsout = rmsout
        self.movout = movout
        self.dftout = dftout
        self.dft_osamp = dft_osamp
        self.dft_step = dft_step

        self.file = file
        self.file_datalist = None
        self.workdir = workdir

        self.wavelet_generator = self.ricker_wavelet
        self.__to_load_names = None

    # _____________________Setters _______________________

    # When setting a file for the datalist, load the datalist from it
    @property
    def workdir(self):
        return self.__workdir
    
    @workdir.setter
    def workdir(self, workdir):
        self.__workdir = workdir
        try:
            os.mkdir(workdir)
        except FileExistsError:
            pass

    # When setting a file for the datalist, load the datalist from it
    @property
    def file_datalist(self):
        return self.__file_datalist

    @file_datalist.setter
    def file_datalist(self, file_datalist):
        self.__file_datalist = file_datalist
        if self.file_datalist:
            mat = h5.File(file_datalist, 'r')
            fields = {'src_pos': 'src_pos_all',
                      'rec_pos': 'rec_pos_all',
                      'src': 'src_all'}
            for word in fields.keys():
                data = mat[word]
                setattr(self, fields[word], np.transpose(data))
    
    # Params returns the list of parameters required by the simulation constants
    @property
    def params(self):
        if self.param_type == 0:
            params = ['vp', 'vs', 'rho']
        elif self.param_type == 1:
            params = ['M', 'mu', 'rho']
        elif self.param_type == 2:
            params = ['Ip', 'Is', 'rho']
        else:
            raise NotImplementedError()
        if self.L > 0:
            params.append('taup')
            params.append('taus')
        
        return params

    # Given the general filename, set the specific filenames of each files
    @property
    def file(self):
        return self.__file

    @file.setter
    def file(self, file):
        self.__file = file
        self.file_model = file+"_model.mat"
        self.file_csts = file+"_csts.mat"
        self.file_dout = file+"_dout.mat"
        self.file_gout = file+"_gout.mat"
        self.file_rms = file+"_rms.mat"
        self.file_movout = file+"_movie.mat"
        self.file_din = file+"_din.mat"
        self.file_res = file + "_res.mat"
        self.file_dft = file + "_dft.mat"

    @property
    def csts(self):
        return self.__dict__

    @property
    def to_load_names(self):

        toload = None
        if self.__to_load_names is not None:
            toload = self.__to_load_names
        elif self.seisout == 1:
            if self.ND == 2:
                toload = ["vx", "vz"]
            if self.ND == 21:
                toload = ["vy"]
            if self.ND == 3:
                toload = ["vx", "vy", "vz"]
        elif self.seisout == 2:
            toload = ["p"]
        elif self.seisout == 3:
            if self.ND == 2:
                toload = ["sxx", "szz", "sxz"]
            if self.ND == 21:
                toload = ["sxy", "syz"]
            if self.ND == 3:
                toload = ["sxx", "syy", "szz", "sxz", "sxy", "syz"]
        elif self.seisout == 4:
            if self.ND == 2:
                toload = ["vx", "vz", "p", "sxx", "szz", "sxz"]
            if self.ND == 21:
                toload = ["vy", "sxy", "syz"]
            if self.ND == 3:
                toload = ["vx", "vy", "vz", "p",
                          "sxx", "syy", "szz", "sxz", "sxy", "syz"]

        return toload

    @to_load_names.setter
    def to_load_names(self, values):
        self.__to_load_names = values
            
    def set_forward(self, jobids, params, workdir=None, withgrad=True):
        """
        Perform actions before doing forward computation (writing files)

        :param jobids: Source ids to compute
        :param params: A dictionary containing material parameters
        :param workdir: The directory in which to write SeisCL files
        :param withgrad: If true, SeisCL will output the gradient
        """

        if workdir is None:
            workdir = self.workdir

        self.N = np.array(params[self.params[0]].shape, dtype=int)
        # Kept so read_grad() can apply the parameterization chain rule, which
        # needs the model it was evaluated at.
        self._last_params = {k: np.asarray(v) for k, v in params.items()}
        self.prepare_data(jobids)
        if withgrad:
            self.gradout = 1
        else:
            self.gradout = 0
        self.write_csts(workdir)
        self.write_model(params, workdir)

    def set_backward(self, residuals=None, workdir=None):
        """
        Set up files to launch SeisCL when inputing residuals for gradient
        computation

        :param residuals: A list of residuals for each seismic variable to
                          output
        :param workdir: The directory in which to write SeisCL files
        :return:
        """

        if workdir is None:
            workdir = self.workdir
        if residuals is not None:
            with h5.File(os.path.join(workdir, self.file_res), "w") as f:
                for n, word in enumerate(self.to_load_names):
                    f[word+"res"] = np.transpose(residuals[n])
            self.inputres = 1
        else:
            self.inputres = 0
        self.gradout = 1
        self.write_csts(workdir)

    def callcmd(self, workdir=None):
        """
        Defines the command to launch SeisCL

        :param workdir: The directory in which to write SeisCL files
        :return: A string containing the command
        """

        if workdir is None:
            workdir = self.workdir
        workdir = os.path.abspath(workdir)
        file_din = os.path.abspath(self.file_din)
        path_din = os.path.dirname(file_din)
        cmd = ''
        if self.with_mpi:
            cmd += 'mpirun -np ' + str(self.NP) + ' '
        elif self.with_docker:
            cmd += 'docker run --gpus all -v ' + workdir + ':' + workdir + ' '
            cmd += '-v ' + path_din + ':' + path_din + ' '
            cmd += ' -w ' + workdir + ' '
            cmd += '--user $(id -u):$(id -g) '
            cmd += self.docker_name + ' '

        cmd += self.progname
        cmd += ' ' + workdir + '/' + self.file
        cmd += ' ' + self.file_din
        return cmd

    def execute(self, workdir=None):
        """
        Launch SeisCL, a wait for it to return

        :param workdir: The directory in which to write SeisCL files

        :return: The stdout of SeisCL
        """

        if workdir is None:
            workdir = self.workdir
        pipes = subprocess.Popen(self.callcmd(workdir),
                                 stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, shell=True)
        stdout, stderr = pipes.communicate()
        if stderr:
            raise SeisCLError(stderr.decode())

        return stdout.decode()

    def read_data(self, workdir=None, filename=None, residuals=False):
        """
        Read the seismogram output by SeisCL

        :param workdir: The directory in which the data file is found
        :param filename: The name of the file containing the data
        :param residuals: If true, read the residuals instead of the data

        :return: A list containing the simulated data (residuals) for each
                 variable to output, given by self.to_load_names
        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_dout
        if residuals:
            suf = "res"
        else:
            suf = "out"
        try:
            mat = h5.File(os.path.join(workdir, filename), 'r')
        except OSError:
            raise SeisCLError('Could not read data')
        output = []
        for word in self.to_load_names:
            if word + suf in mat:
                datah5 = mat[word + suf]
                data = np.transpose(datah5)
                output.append(data)
                
        if not output:
            raise SeisCLError('Could not read data: variables not found')
            
        return output
        
    def read_movie(self, workdir=None, filename=None):
        """
        Read the movie output by SeisCL

        :param workdir: The directory of the movie file
        :param filename: The filename of the movie

        :return: A list containing the movie for each variable to
                 output, given by self.to_load_names
        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_movout
        try:
            mat = h5.File(os.path.join(workdir, filename), 'r')
        except OSError:
            raise SeisCLError('Could not read data')
        output = []
        for word in self.to_load_names:
            if "mov" + word in mat:
                datah5 = np.transpose(mat["mov" + word])
                output.append(datah5)
                
        if not output:
            raise SeisCLError('Could not read movie: variables not found')

        return output

    def _crop_boundary(self, output):
        """Zero the `nab`-deep absorbing-boundary band, in place, on every
        array in `output` -- shared by read_grad() and read_Hessian(), which
        need the exact same crop.

        Whether cropping is actually needed, not just requested via
        `cropgrad`, depends on *why* the boundary's gradient would be wrong,
        which differs by `back_prop_type`:

        - `back_prop_type=1` reconstructs the forward wavefield from a
          saved boundary checkpoint by literally undoing each timestep's
          raw update (`update_adj{v,s}{2D,3D}.cl`'s `BACK_PROP_TYPE==1`
          branch does `vx[indv] -= lvx`, `sxx[indv] -= lsxx`, etc.) -- but
          it never divides out the absorbing boundary's own damping
          (Cerjan's `taper[...]` multiply, or CPML's memory-variable
          recursion) that the *forward* pass applied at that same cell.
          Absorption is lossy/non-invertible by construction, so inside the
          `nab`-deep band the "reconstructed" forward field silently
          diverges from the true one as backpropagation proceeds -- and any
          gradient correlating it against the (correctly computed) adjoint
          field there is invalid. This applies regardless of `abs_type`, so
          it is always cropped.
        - `back_prop_type=2` (the DFT path) never reconstructs anything: the
          true forward field's spectrum is accumulated during one genuine
          forward pass over the *entire* grid (`kernel_savefreqs` has no
          `NAB`-based exclusion), and the adjoint field is likewise computed
          by real time-stepping, not inversion. For `abs_type=2` (Cerjan), a
          taper is just a real per-cell multiplication -- its own adjoint --
          so correlating the two genuine fields inside the tapered band is
          numerically valid (only physically less interesting: it reflects
          sensitivity within an artificially damped medium). This case is
          therefore NOT cropped by default. `abs_type=1` (CPML) is a more
          delicate discrete-adjoint question (its memory-variable recursion
          is not a simple self-adjoint operator, and has not been verified
          the way Cerjan has here) -- kept cropped by default out of
          caution.
        """
        do_crop = self.back_prop_type == 1 or self.abs_type == 1
        # gradabs=1: the forward wavefield is saved in the whole layers, so
        # the back_prop_type=1 gradient there is exact (Cerjan and CPML).
        if self.back_prop_type == 1 and self.abs_type in (1, 2) and self.gradabs:
            # Only the vacuum rows of freesurf=2 are still zeroed: they are not
            # a medium, and the kernels leave 0/0 there.
            if self.freesurf == 2:
                for o in output:
                    o[:self.FDORDER // 2] = 0
            return
        if not do_crop:
            # The vacuum rows of freesurf=2 are not a medium: always zeroed.
            if self.freesurf == 2:
                for o in output:
                    o[:self.FDORDER // 2] = 0
            return
        nab = self.nab
        for o in output:
            threed = o.ndim == 3
            if self.freesurf != 1:
                # freesurf==0: no free surface, top nab rows are real PML,
                # the BACK_PROP_TYPE=1/CPML boundary-inaccuracy crop above
                # applies (nab deep). freesurf==2: improved vacuum
                # formulation -- nab does NOT apply to this edge (CPML is
                # already disabled there for any nonzero freesurf,
                # regardless of nab); the vacuum band itself is only fdoh
                # deep BY CONVENTION -- with freesurf=2 the vacuum is part
                # of the model the caller supplies, not something the engine
                # creates, so this is an assumption about that model rather
                # than a fact about the engine. It matches what the tests
                # build. A caller using topography (a non-flat vacuum) should
                # mask on where the material is actually zero instead; see
                # notes/vacuum-freesurface-plan.md, Phase 3.
                ztop = self.FDORDER // 2 if self.freesurf == 2 else nab
                o[:ztop] = 0
            o[-nab:] = 0
            if threed:
                o[:, :nab, :] = 0
                o[:, -nab:, :] = 0
                o[:, :, :nab] = 0
                o[:, :, -nab:] = 0
            else:
                o[:, :nab] = 0
                o[:, -nab:] = 0

    def read_grad(self, workdir=None, param_names=None, filename=None):
        """

        :param workdir: The directory of the gradient file
        :param param_names: List the variable names to read the gradient
        :param filename: The filename of the gradient

        :return: A list containing the gradient of each parameter
        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_gout
        # The engine always runs par_type=0, so the datasets are gradvp,
        # gradvs, gradrho (plus gradtaup/gradtaus when L>0), whatever
        # parameterization the caller works in.
        native = ['vp', 'vs', 'rho']
        if self.L > 0:
            native += ['taup', 'taus']
        if self.ND == 21:
            # SH has no P-wave physics: no vp (M) and no taup gradient.
            native = ['vs', 'rho'] + (['taus'] if self.L > 0 else [])
        # An explicit param_names is a request for those datasets as the
        # engine wrote them: the chain rule below needs the full (vp, vs,
        # rho) triplet, so applying it to a caller-chosen subset would index
        # past the end, and applying it to an explicit ['vp','vs','rho'] would
        # contradict the escape hatch the error message below documents.
        explicit = param_names is not None
        if param_names is None:
            param_names = native
        toread = ['grad'+name for name in param_names]
        try:
            mat = h5.File(os.path.join(workdir, filename), 'r')
        except OSError:
            raise SeisCLError('Could not read grad')
        output = [np.transpose(mat[v]) for v in toread]
        if self.cropgrad:
            self._crop_boundary(output)
        if self.param_type != 0 and not explicit:
            if getattr(self, "_last_params", None) is None:
                raise SeisCLError(
                    "read_grad() needs the model to convert the gradient into "
                    "param_type=%d; call set_forward() first, or read with "
                    "param_names=['vp','vs','rho'] to get the native gradient."
                    % self.param_type)
            output = self._grad_to_param_type(output, self._last_params)
        return output
    
    def read_dft(self, workdir=None, filename=None):
        """
        Read the raw forward and adjoint DFT wavefield buffers dumped by
        dftout=1 (back_prop_type=2 only, single device, single shot).

        This is a debug facility: it exposes what the savefreqs kernel
        accumulated, before any gradient correlation, so the spectra can be
        checked against a reference DFT on their own.

        :param workdir: The directory of the dft file
        :param filename: The filename of the dft dump

        :return: A dict with the derived DFT parameters DTNYQ, NTNYQ, NFREQS,
                 FDORDER, tminind, tmaxind (ints), gradfreqsn (int array of DFT
                 bin indices), and one complex128 array per variable under the
                 keys 'f_<var>' (forward) and 'a_<var>' (adjoint), shaped
                 (NZ+FDORDER, [NY+FDORDER,] NX+FDORDER, [L,] NFREQS) -- i.e.
                 the padded grid leading in (z, [y,] x) order, matching the
                 convention of read_movie().
        """
        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_dft
        try:
            mat = h5.File(os.path.join(workdir, filename), 'r')
        except OSError:
            raise SeisCLError('Could not read dft dump: is dftout=1 set?')

        out = {}
        for k in ('DTNYQ', 'NTNYQ', 'NFREQS', 'FDORDER', 'tminind', 'tmaxind'):
            out[k] = int(np.array(mat[k]).ravel()[0])
        out['gradfreqsn'] = np.array(mat['gradfreqsn']).ravel().astype(int)
        for v in mat.keys():
            if not (v.startswith('dft_f_') or v.startswith('dft_a_')):
                continue
            # Stored C-order as (NFREQS, [L,] Xpad, [Ypad,] Zpad, 2). A full
            # transpose (as read_movie does) puts the interleaved real/imag
            # pair on axis 0 and the spatial axes first in (z, [y,] x) order.
            a = np.transpose(np.array(mat[v]))
            out[v[4:]] = (a[0] + 1j * a[1]).astype(np.complex128)
        return out

    def read_Hessian(self,  workdir=None, param_names=None, filename=None):
        """
        Read the approximate hessian output by SeisCL

        :param workdir: The directory of the gradient file
         :param param_names: List the variable names to read the gradient
        :param filename: The filename of the gradient

        :return: A list containing the Hessian of each parameter
        """

        if workdir is None:
            workdir = self.workdir
        # As for read_grad: the engine always runs par_type=0, so the datasets
        # are Hvp, Hvs, Hrho whatever parameterization the caller works in.
        native = ['vp', 'vs', 'rho']
        if self.L > 0:
            native += ['taup', 'taus']
        if self.ND == 21:
            # SH has no P-wave physics: no vp (M) and no taup gradient.
            native = ['vs', 'rho'] + (['taus'] if self.L > 0 else [])
        explicit = param_names is not None  # see read_grad()
        if param_names is None:
            param_names = native
        if filename is None:
            filename = self.file_gout
        toread = ['H' + name for name in param_names]
        try:
            mat = h5.File(os.path.join(workdir, filename), 'r')
        except OSError:
            raise SeisCLError('Could not read Hessian')
        missing = [v for v in toread if v not in mat]
        if missing:
            raise SeisCLError(
                'Hessian datasets %s not found in %s (found %s). Was the run '
                'made with Hout=1?' % (missing, filename, sorted(mat.keys())))
        output = [np.transpose(mat[v]) for v in toread]
        if self.cropgrad:
            self._crop_boundary(output)
        if self.param_type != 0 and not explicit:
            if getattr(self, "_last_params", None) is None:
                raise SeisCLError(
                    "read_Hessian() needs the model to convert into "
                    "param_type=%d; call set_forward() first, or read with "
                    "param_names=['vp','vs','rho'] to get the native Hessian."
                    % self.param_type)
            # SeisCL applies the *same* first-order map to the Hessian as to
            # the gradient (transf_grad does Hrho += M/rho*HM and
            # HM = 2*sqrt(rho*M)*HM, calc_grad.c:1029-1062), rather than the
            # squared Jacobian a diagonal Hessian would strictly require. That
            # convention is kept here so the result matches what the engine
            # produced for these parameterizations before the conversion moved
            # to Python.
            output = self._grad_to_param_type(output, self._last_params)
        return output

    def read_rms(self, workdir=None, filename=None):
        """
        Read the cost value output by SeisCL

        :param workdir: The directory of the rms file
        :param filename: Name of the file containing the cost
        :returns:
            rms: the normalized rms values
            rms_norm: Noramlization factor
        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_rms
        try:
            mat = h5.File(os.path.join(workdir, filename), 'r')
        except OSError:
            raise SeisCLError('Forward modeling failed, could not read rms\n')
            
        return mat['rms'][0]/mat['rms_norm'][0], mat['rms_norm'][0]
            
    def write_data(self, data, workdir=None, filename=None):
        """
        Writes the data in hdf5 format

        :param data: A dictionary containing the variables names and the data
        :param workdir: The directory in which to write the data
        :param filename: The filname of the output data

        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_din
        if 'src_pos' not in data:
            data['src_pos'] = self.src_pos
        if 'rec_pos' not in data:
            data['rec_pos'] = self.rec_pos
        if 'src' not in data:
            data['src'] = self.src
        with h5.File(os.path.join(workdir, filename), "w") as f:
            for word in data:
                f[word] = np.transpose(data[word])

    def read_csts(self, workdir=None, filename=None):
        """
        Read the parameters from SeisCL constants file, and replace fields in
        self with values found in the file.

        :param workdir: The directory of the constants files
        :param filename: The filename of the constant files
        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_csts
        try:
            with h5.File(os.path.join(workdir, filename), "r") as f:
                for word in f:
                    if word in csts:
                        self.__dict__[word] = np.transpose(f[word])
        except OSError:
            raise SeisCLError('could not read parameter file \n')

    def write_csts(self, workdir=None, filename=None):
        """
        Write the constants to the constants file

        :param workdir: The directory of the constants files
        :param filename: The filename of the constant files
        """

        if workdir is None:
            workdir = self.workdir
        if filename is None:
            filename = self.file_csts
        if self.dft_step != int(self.dft_step) or self.dft_step < 0:
            raise ValueError("dft_step must be an integer >= 0 (0: automatic),"
                             " got %r" % (self.dft_step,))
        gf = np.asarray(self.gradfreqs, dtype=float).ravel()
        if (self.back_prop_type == 2 and self.dft_step > 0 and gf.size
                and 2.0 * self.dft_step * self.dt * gf.max() >= 1.0):
            raise ValueError(
                "dft_step=%d samples the DFT at %g Hz: its Nyquist frequency "
                "%g Hz must be above max(gradfreqs) = %g Hz. Use dft_step < %g."
                % (self.dft_step, 1.0 / (self.dft_step * self.dt),
                   0.5 / (self.dft_step * self.dt), gf.max(),
                   0.5 / (self.dt * gf.max())))
        try:
            with h5.File(os.path.join(workdir, filename), "w") as f:
                for el in csts:
                    val = self.__dict__[el]
                    # The engine implements only (vp, vs, rho) and rejects
                    # anything else; this class converts the model and the
                    # gradient itself, so it always asks for the native one.
                    if el == 'param_type':
                        val = 0
                    if el == 'dft_step':
                        val = int(val)
                    if isinstance(val, np.ndarray):
                        f[el] = np.transpose(val)
                    else:
                        f[el] = val
        except OSError:
            raise SeisCLError('could not write parameter file \n')

    def invert_source(self, src, datao, datam, srcid=None):
        """
        Invert for the source signature provided observed and modeled data

        :param src: The source function
        :param datao: The observed seismogram. Time should be axis 0.
        :param datam: The modeled seismogram. Time should be axis 0.
        :param srcid: The source id. If provided, will overwrite the source
                         function of srcid in self.src_all,
                         so new modeling will use the updated source.
        :return: An array containing the updated source
        """

        dm = np.fft.fft(datam, axis=0)
        do = np.fft.fft(datao, axis=0)
        s = np.fft.fft(np.squeeze(src), axis=0)
        a = np.sum(np.conj(dm) * do, axis=1) / np.sum(dm * np.conj(dm), axis=1)
        src_new = np.real(np.fft.ifft(a * s[:]))
        if srcid is not None:
            self.src_all[:, srcid] = src_new
        return src_new


    # ------------------------------------------------------------------
    # Parameterization
    #
    # The engine only implements par_type=0, (vp, vs, rho); it errors on
    # anything else so that other wrappers are told rather than silently handed
    # a gradient in the wrong parameterization. The other parameterizations are
    # a pointwise chain rule on the model grid, negligible next to propagation,
    # so they are done here. param_type keeps its previous meaning for callers
    # of this class:
    #
    #   0 : (vp, vs, rho)      native, no conversion
    #   1 : (M, mu, rho)       M = rho*vp**2,  mu = rho*vs**2
    #   2 : (Ip, Is, rho)      Ip = rho*vp,    Is = rho*vs
    # ------------------------------------------------------------------

    def _to_native(self, params):
        """Convert a model in self.param_type to the engine's (vp, vs, rho)."""
        if self.param_type == 0:
            return dict(params)
        rho = np.asarray(params["rho"], dtype=np.float64)
        if self.param_type == 1:
            vp = np.sqrt(np.asarray(params["M"], dtype=np.float64) / rho)
            vs = np.sqrt(np.asarray(params["mu"], dtype=np.float64) / rho)
        elif self.param_type == 2:
            vp = np.asarray(params["Ip"], dtype=np.float64) / rho
            vs = np.asarray(params["Is"], dtype=np.float64) / rho
        else:
            raise NotImplementedError(
                "param_type=%d is not supported. The engine implements only "
                "(vp, vs, rho); this wrapper converts 1 (M, mu, rho) and "
                "2 (Ip, Is, rho)." % self.param_type)
        out = {"vp": vp, "vs": vs, "rho": rho}
        for extra in ("taup", "taus"):
            if extra in params:
                out[extra] = params[extra]
        return out

    def _grad_to_param_type(self, grad, params):
        """Chain-rule a gradient from (vp, vs, rho) into self.param_type.

        :param grad:   [gvp, gvs, grho, ...] as returned by the engine
        :param params: the model, in self.param_type units
        """
        if self.param_type == 0:
            return grad
        nat = self._to_native(params)
        vp, vs = nat["vp"], nat["vs"]
        rho = np.asarray(params["rho"], dtype=np.float64)
        gvp, gvs, grho = grad[0], grad[1], grad[2]
        if self.param_type == 1:
            # vp = sqrt(M/rho) -> dvp/dM = 1/(2*rho*vp), dvp/drho = -vp/(2*rho)
            with np.errstate(divide="ignore", invalid="ignore"):
                g0 = np.where(vp > 0, gvp / (2.0 * rho * vp), 0.0)
                g1 = np.where(vs > 0, gvs / (2.0 * rho * vs), 0.0)
            g2 = grho - (gvp * vp + gvs * vs) / (2.0 * rho)
        elif self.param_type == 2:
            # vp = Ip/rho -> dvp/dIp = 1/rho, dvp/drho = -vp/rho
            g0 = gvp / rho
            g1 = gvs / rho
            g2 = grho - (gvp * vp + gvs * vs) / rho
        else:
            raise NotImplementedError(
                "param_type=%d is not supported." % self.param_type)
        return [g0, g1, g2] + list(grad[3:])


    def misfit(self, dmod, dobs=None, workdir=None):
        """L2 misfit and its adjoint source, computed here rather than in C.

        The engine's own rms scalar is not reproducible from Python -- see
        notes/dft-gradient-findings.md -- and for back_prop_type=2 it is
        evaluated at slightly different discrete frequencies than the gradient
        (residuals.c:364-405 selects bins as gradfreqs*nfft*dt+1 while the
        gradient uses floor(f/df)). Computing the objective here removes both
        problems and makes finite-difference checks straightforward.

        The engine's adjoint source was measured to be exactly proportional to
        (d_obs - d_mod), so feeding back (d_mod - d_obs) through set_backward()
        reproduces the same gradient up to the constant res_scale applies.

        :param dmod: list of modelled data, as returned by read_data()
        :param dobs: list of observed data; defaults to reading file_din
        :return: (J, residuals) with J = 0.5*sum (d_mod - d_obs)**2 and
                 residuals the list of (d_mod - d_obs) arrays
        """
        if dobs is None:
            dobs = self.read_data(workdir=workdir, filename=self.file_din)
        res = [np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
               for a, b in zip(dmod, dobs)]
        J = 0.5 * float(sum((r ** 2).sum() for r in res))
        return J, res

    def write_model(self, params, workdir=None):
        """
        Write model parameters to the model files

        :param params: Dictionary with parameters name and their value
        :param workdir: The directory in which to write SeisCL files
        :return:
        """

        if workdir is None:
            workdir = self.workdir
        for param in self.params:
            if param not in params:
                raise SeisCLError('Parameter with %s not defined\n' % param)
        # The engine only reads (vp, vs, rho); convert here if the caller works
        # in another parameterization.
        towrite = self._to_native(params)
        with h5.File(os.path.join(workdir, self.file_model), "w") as file:
            for param in towrite:
                file[param] = np.transpose(
                    np.asarray(towrite[param]).astype(np.float32))

    def prepare_data(self, srcids):
        """
        Prepares receivers and sources arrays to launch computations

        :param srcids: The source ids of the source to compute
        """

        # Find available source and receiver ids corresponding to srcids
        if np.issubdtype(type(srcids), np.integer):
            srcids = [srcids]
            
        srcels = [ii for ii, el in enumerate(self.src_pos_all[3, :].astype(int))
                  if el in srcids]
        recels = [g for g, s in enumerate(self.rec_pos_all[3, :].astype(int))
                  if s in srcids]
        if len(srcels) <= 0:
            raise ValueError('No shot found')

        # Assign the found sources and reveivers to be computed
        self.src_pos = self.src_pos_all[:, srcels]
        # If no shot signature were provided, fill the source with generated
        # wavelets
        if self.src_all is None:
            self.src_all = np.stack([self.wavelet_generator()]
                                    * self.src_pos_all.shape[1], 1)
        self.src = self.src_all[:, srcels]
        self.rec_pos = self.rec_pos_all[:, recels]

        # Remove receivers not located between maximum and minimum offset
        if self.filter_offset:
            validrec = []
            for ii in range(0, self.rec_pos.shape[1]):
                srcid = np.where(self.src_pos[3, :] == self.rec_pos[3, ii])
                offset = np.sqrt(
                    (self.rec_pos[0, ii]-self.src_pos[0, srcid])**2
                    + (self.rec_pos[1, ii]-self.src_pos[1, srcid])**2
                    + (self.rec_pos[2, ii]-self.src_pos[2, srcid])**2
                )
                if self.offmax >= offset >= self.offmin:
                    validrec.append(ii)
            self.rec_pos = self.rec_pos[:, validrec]
            recels = [recels[el] for el in validrec]

        self.rec_pos[4, :] = [x+1 for x in recels]

        # check that receivers and sources are within model and outside ABCs
        for dim in range(3):

            if dim ==1 and self.N.shape[0] == 2:
                continue
            if self.freesurf == 1 and dim == 0:
                nmin = 0
            elif self.freesurf == 2 and dim == 0:
                # the vacuum band is fdoh deep by convention (the caller
                # supplies it; the engine does not create it) -- nab does
                # not apply to this edge once a free surface is active.
                nmin = self.FDORDER // 2
            else:
                nmin = self.nab

            if dim == 2 and self.N.shape[0] == 2:
                nmax = self.N[1] - self.nab
            else:
                nmax = self.N[dim] - self.nab

            smin = self.src_pos[2-dim, :].min() / self.dh
            smax = self.src_pos[2-dim, :].max() / self.dh
            rmin = self.rec_pos[2-dim, :].min() / self.dh
            rmax = self.rec_pos[2-dim, :].max() / self.dh

            if np.any(smin < nmin) or np.any(smax > nmax):
                raise SeisCLError('Sources are out of model or in ABC\n')
            if np.any(rmin < nmin) or np.any(rmax > nmax):
                raise SeisCLError('Receivers are out of model or in ABC\n')

    def ricker_wavelet(self, f0=None, NT=None, dt=None, tmin=None):
        """
        Compute a ricker wavelet

        :param f0: Peak frequency of the wavelet
        :param NT: Number of time steps
        :param dt: Sampling time
        :param tmin: Time delay before time 0 relative to the center of the
                     wavelet
        :return: ricker: An array containing the wavelet
        """
        if NT is None:
            NT = self.NT
        if f0 is None:
            f0 = self.f0
        if dt is None:
            dt = self.dt
        if tmin is None:
            tmin = -1.5 / f0
        t = np.linspace(tmin, (NT-1) * dt + tmin, num=int(NT))

        ricker = ((1.0 - 2.0 * (np.pi ** 2) * (f0 ** 2) * (t ** 2))
                  * np.exp(-(np.pi ** 2) * (f0 ** 2) * (t ** 2)))

        return ricker

    def save_segy(self, data, name):
        """
        Saves the data in a SEGY file. The
        only header that is set is the time interval.

        :param data: The array of dimension nt X nb traces containing the data
        :param name: Name of the SEGY file to write
        """
        #TODO write receivers and sources position and test

        out = Stream(Trace(data[:, ii], header=dict(delta=self.dt))
                     for ii in range(data.shape[1]))
        out.write(name, format='SEGY', data_encoding=5)

    def read_segy(self, name):
        """
        Read a SEGY file and places returns the data in an array of dimension
        nt X nb traces

        :param name: Name of the segyfile

        :return: A numpy array containing the data
        """
        segy = _read_segy(name)
        return np.transpose(np.array([trace.data for trace in segy.traces]))

    def surface_acquisition_2d(self, dg=2, ds=5, dsx=2, dsz=2, dgsz=0,
                               src_type=100):
        """
        Fills the sources and receivers position (src_pos_all and rec_pos_all)
        for a regular surface acquisition.

        :param dg: Spacing between receivers (in grid points)
        :param ds: Spacing between sources (in grid points)
        :param dsx: X distance from the absorbing boundary of the first source
        :param dsz: Depth of the sources relative to the free surface or of the
                    absorbing boundary
        :param dgsz: Depth of the receivers relative to the depth of the sources
        :param src_type: The type of sources
        """

        self.src_pos_all = np.empty((5, 0))
        self.rec_pos_all = np.empty((8, 0))
        self.src_all = None

        nx = self.N[1]
        dlx = self.nab + dsx
        if self.freesurf == 0:
            dlz = self.nab + dsz
        else:
            dlz = dsz
        gx = np.arange(dlx + dsx, nx - dlx, dg) * self.dh
        gz = gx * 0 + (dlz + dgsz) * self.dh

        for ii in range(dlx, nx - dlx, ds):
            idsrc = self.src_pos_all.shape[1]
            toappend = np.zeros((5, 1))
            toappend[0, :] = (ii) * self.dh
            toappend[1, :] = 0
            toappend[2, :] = dlz * self.dh
            toappend[3, :] = idsrc
            toappend[4, :] = src_type
            self.src_pos_all = np.append(self.src_pos_all, toappend, axis=1)

            gid = np.arange(0, len(gx)) + self.rec_pos_all.shape[1] + 1
            toappend = np.stack([gx,
                                 gz * 0,
                                 gz,
                                 gz * 0 + idsrc,
                                 gid,
                                 gx * 0,
                                 gx * 0,
                                 gx * 0], 0)
            self.rec_pos_all = np.append(self.rec_pos_all, toappend, axis=1)

    def crosshole_acquisition_2d(self, dg=2, ds=5, dsx=2, dsz=2):
        """
        Fills the sources and receivers position (src_pos_all and rec_pos_all)
        for 2D multi-offset crosshole acquisition.

        :param dg: Spacing of the receivers (in grid points)
        :param ds: Spacing of the source (in grid points)
        :param dsx: X distance from the absorbing boundary of the sources (left)
                    and receivers (right)
        :param dsz: Z distance from the absorbing boundary or the free surface
                    for both sources and receivers
        """

        nz, nx = self.N
        dlx = self.nab + dsx
        if self.freesurf == 0:
            dlz = self.nab + dsz
        else:
            dlz = dsz
        gz = np.arange(dlz, nz - dlz, dg) * self.dh
        gx = gz * 0 + (nx - dlx) * self.dh

        for ii in range(dlz, nz - dlz, ds):
            idsrc = self.src_pos_all.shape[1]
            toappend = np.zeros((5, 1))
            toappend[0, :] = dlx * self.dh
            toappend[1, :] = 0
            toappend[2, :] = (ii) * self.dh
            toappend[3, :] = idsrc
            toappend[4, :] = 100
            self.src_pos_all = np.append(self.src_pos_all, toappend, axis=1)

            gid = np.arange(0, len(gx)) + self.rec_pos_all.shape[1] + 1
            toappend = np.stack([gx,
                                 gx * 0,
                                 gz,
                                 gz * 0 + idsrc,
                                 gid,
                                 gx * 0 + 2,
                                 gx * 0,
                                 gx * 0], 0)
            self.rec_pos_all = np.append(self.rec_pos_all, toappend, axis=1)

    def DrawDomain2D(self, model, ax=None, showabs=False, showsrcrec=False):
        """
        Draws the 2D model with absorbing boundary position or receivers and
        sources positions

        :param model: The 2D array of the model to draw
        :param ax: The axis on which to plot
        :param showabs: If True, draws the absorbing boundary
        :param showsrcrec: If True, draws the sources and receivers positions

        """

        nz, nx = self.N
        dh = self.dh

        if not ax:
            _, ax = plt.subplots(1, 1)

        im = ax.imshow(model, extent=[0, nx*dh, nz*dh, 0])
        ax.set_xlabel('Distance (m)')
        ax.set_ylabel('Depth (m)')

        cbar = plt.colorbar(im)
        cbar.set_label('Velocity (m/s)')

        if showsrcrec:
            self.DrawSrcRec(ax)

        if showabs:
            self.DrawLayers(ax)

        plt.show()

    def DrawSrcRec(self, ax):
        """
        Draws the sources and receivers position

        :param ax: Axis on which to draw the positions
        """
        sx = self.src_pos_all[0]
        sy = self.src_pos_all[2]

        gx = self.rec_pos_all[0, :]
        gy = self.rec_pos_all[2, :]

        ax.plot(sx, sy, marker='.', linestyle='none', markersize=15,
                color='k', label='source')

        ax.plot(gx, gy, marker='v', linestyle='none', markersize=8,
                markerfacecolor="None", markeredgecolor='k',
                markeredgewidth=1, label='receiver')

        plt.legend(loc=4)

    def DrawLayers(self, ax):

        nab = self.nab
        nz, nx = self.N
        dh = self.dh

        AbsRect = {'East': Rectangle((0, 0), nab*dh, nz*dh, linewidth=2,
                                     edgecolor='k', facecolor='none', hatch='/'),
                   'West': Rectangle(((nx-nab)*dh, 0), nab*dh, nz*dh, linewidth=2,
                                     edgecolor='k', facecolor='none', hatch='/'),
                   'South': Rectangle((nab*dh, (nz-nab)*dh), (nx-2*nab)*dh, nab*dh,
                                      linewidth=2, edgecolor='k',
                                      facecolor='none', hatch='/')
                   }

        if not self.freesurf:
            AbsRect['North'] = Rectangle((nab*dh, 0), (nx-2*nab)*dh, nab*dh,
                                         linewidth=2, edgecolor='k',
                                         facecolor='none', hatch='/')
        else:
            ax.spines['top'].set_linewidth(6)
            # Not the best way to do it
            ax.set_title('free surface', fontsize=12)

        if self.abs_type == 1:
            TextLayers = 'PML'
        else:
            TextLayers = 'Cerjan'

        for r in AbsRect:
            ax.add_artist(AbsRect[r])
            rx, ry = AbsRect[r].get_xy()
            cx = rx + AbsRect[r].get_width()/2.0
            cy = ry + AbsRect[r].get_height()/2.0

            if r == 'North' or r == 'South':
                ax.annotate(TextLayers, (cx, cy), color='k', weight='bold',
                            fontsize=12, ha='center', va='center',
                            path_effects=[withStroke(linewidth=3,
                                                     foreground="w")])
            elif r == 'East' or r == 'West':
                ax.annotate(TextLayers, (cx, cy), color='k', weight='bold',
                            fontsize=12, ha='center', va='center', rotation=90,
                            path_effects=[withStroke(linewidth=3,
                                                     foreground="w")])


if __name__ == "__main__":

    tmax = 0.25
    seis = SeisCL()
    seis.dh = 2.5
    seis.dt = 2e-4
    seis.NT = tmax // seis.dt
    seis.f0 = 40
    seis.freesurf = 0
    seis.FDORDER = 4
    seis.abs_type = 1
    seis.seisout = 2
    
    vp = np.zeros([200, 200]) + 3500
    vs = vp * 0 + 2000
    rho = vp * 0 + 2000

    seis.N = np.array(vp.shape)
    seis.surface_acquisition_2d()

    seis.set_forward(seis.src_pos_all[3, :],
                     {"vp": vp, "rho": rho, "vs": vs},
                     withgrad=False)
    seis.execute()
    sdata = seis.read_data()[0]

    clip = 0.01
    vmin = np.min(sdata) * clip
    vmax = -vmin
    plt.imshow(sdata, aspect='auto', vmin=vmin, vmax=vmax)
    plt.show()
