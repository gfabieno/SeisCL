import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from SeisCL.SeisCL import SeisCL, SeisCLError
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "SeisCL", "tests"))
from test_consistency import define_rec_src

seis = SeisCL(workdir="./seiscl-vy-check")
seis.progname = os.path.abspath("../build-ocl/SeisCL_MPI")
seis.dh = 10
seis.dt = 0.0008
seis.NT = 200
seis.FDORDER = 8
seis.abs_type = 2
seis.N = np.array([64, 64, 64])
seis.L = 0
seis.ND = 3
seis.freesurf = 0
seis.back_prop_type = 2
seis.gradfreqs = np.arange(1, 5) * 2.0
seis.dftout = 1

seis = define_rec_src(seis)
pars = {}
pars['vp'] = np.zeros(seis.N) + 3500
pars['vs'] = pars['vp'] * 0 + 2000
pars['rho'] = pars['vp'] * 0 + 2000
slices = [slice(d // 2 - 5, d // 2 + 5) for d in seis.N]

seis.FP16 = 0
seis.nmax_dev = 1
seis.NP = 1
seis.file_din = os.path.abspath(os.path.join(seis.workdir, 'SeisCL_din.mat'))

pars['vp'][tuple(slices)] = 4000
seis.set_forward(seis.src_pos_all[3, :], pars, withgrad=False)
seis.execute()
data = seis.read_data()
seis.write_data({"p": data[0]}, filename="SeisCL_din.mat")
pars['vp'] = np.zeros(seis.N) + 3500

seis.set_forward(seis.src_pos_all[3, :], pars, withgrad=True)
out = seis.execute()
dft = seis.read_dft()
for k in ['f_vx', 'f_vy', 'f_vz', 'a_vx', 'a_vy', 'a_vz', 'f_sxx', 'f_syy']:
    if k in dft:
        v = dft[k]
        print(k, v.shape, 'max abs', np.abs(v).max(), 'nonzero frac', np.mean(v != 0))
    else:
        print(k, 'MISSING')
