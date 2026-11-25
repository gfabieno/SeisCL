# Capability matrix, cgm-geo1 (Quadro P6000)

From `results/cgm-geo1/capabilities-20261125-1650.jsonl` (`capability_matrix.py`). Small cases (2-D 128² × 400 steps, 3-D 64³ × 300 steps); "ok" means it ran and the output is finite, not that it is right (verification: step 2). SeisCL viscoelastic gradients use back_prop_type 2 (type 1 is refused with L > 0); the others type 1.

| physics | dim | task | option | SeisCL-FP16_0 | SeisCL-FP16_1 | SeisCL-FP16_2 | deepwave |
|---|---|---|---|---|---|---|---|
| acoustic | 2-D | forward | FP16 | FAIL (known fault): SeisCL 2-D acoustic (ND = 22) forward faults on CUDA (update_v out of bounds, a6e8e94) | no: Only FP16=0 is supported for ND=22 | no: Only FP16=0 is supported for ND=22 | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'acoustic' propagator's compiled forwar |
| acoustic | 2-D | gradient | FP16 | no: gradient computation is not implemented for ND=22 (acoustic): no adjoint or savebnd kernel | no: Only FP16=0 is supported for ND=22 | no: Only FP16=0 is supported for ND=22 | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'acoustic' propagator's compiled forwar |
| acoustic | 3-D | forward | FP16 | no: SeisCL acoustic modelling is 2-D only (ND = 22) | no: SeisCL acoustic modelling is 2-D only (ND = 22) | no: SeisCL acoustic modelling is 2-D only (ND = 22) | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'acoustic' propagator's compiled forwar |
| acoustic | 3-D | gradient | FP16 | no: SeisCL acoustic modelling is 2-D only (ND = 22) | no: SeisCL acoustic modelling is 2-D only (ND = 22) | no: SeisCL acoustic modelling is 2-D only (ND = 22) | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'acoustic' propagator's compiled forwar |
| elastic | 2-D | forward | FP16 | ok | ok | ok | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 2-D | forward | Cerjan layers | ok |  |  | no: deepwave has PML boundaries only |
| elastic | 2-D | forward | free surface image | ok |  |  | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 2-D | forward | free surface vacuum | ok |  |  | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 2-D | gradient | FP16 | ok | ok | ok | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 2-D | gradient | Cerjan layers | ok |  |  | no: deepwave has PML boundaries only |
| elastic | 2-D | gradient | free surface image | ok |  |  | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 2-D | gradient | free surface vacuum | ok |  |  | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 3-D | forward | FP16 | ok | ok | ok | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 3-D | forward | Cerjan layers | ok |  |  | no: deepwave has PML boundaries only |
| elastic | 3-D | forward | free surface image | ok |  |  | no: 3-D image (pm) free surface: deepwave's compiled CUDA backend has it in 2-D only (eager Py |
| elastic | 3-D | forward | free surface vacuum | ok |  |  | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 3-D | gradient | FP16 | ok | ok | ok | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| elastic | 3-D | gradient | Cerjan layers | ok |  |  | no: deepwave has PML boundaries only |
| elastic | 3-D | gradient | free surface image | ok |  |  | no: 3-D image (pm) free surface: deepwave's compiled CUDA backend has it in 2-D only (eager Py |
| elastic | 3-D | gradient | free surface vacuum | ok |  |  | FAIL (error): DeepwaveRuntimeError: Compiled backend failed: the 'elastic' propagator's compiled forward |
| viscoelastic | 2-D | forward | FP16 | ok | ok | ok | no: deepwave has no viscoelastic propagator (viscoacoustic only) |
| viscoelastic | 2-D | gradient | FP16 | ok | ok | ok | no: deepwave has no viscoelastic propagator (viscoacoustic only) |
| viscoelastic | 3-D | forward | FP16 | ok | ok | ok | no: deepwave has no viscoelastic propagator (viscoacoustic only) |
| viscoelastic | 3-D | gradient | FP16 | ok | ok | ok | no: deepwave has no viscoelastic propagator (viscoacoustic only) |

72 cases: 36 ok, 21 not available, 15 FAIL.
