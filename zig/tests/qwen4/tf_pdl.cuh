// Programmatic dependent launch (sm_90+): a kernel launched with programmatic stream serialization waits here for
// the previous kernel's grid to finish and flush, then lets the next kernel's blocks become resident early.
// Without that launch attribute both instructions do nothing. Modules marked tf_pdl_all have this first in every kernel.
#pragma once
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TF_PDL_TOP() do { asm volatile("griddepcontrol.wait;" ::: "memory"); asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); } while (0)
#else
#define TF_PDL_TOP() do { } while (0)
#endif
