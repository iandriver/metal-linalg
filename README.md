# metal-linalg

**GPU linear-algebra factorizations on Apple Silicon — the `torch.linalg` ops the MPS backend doesn't have.**

PyTorch's MPS backend runs most ops on the Apple GPU, but the matrix **factorizations**
are missing or broken: `torch.linalg.eigh` raises `NotImplementedError`, `qr` *hangs*,
`svd` silently falls back to the CPU. `metal-linalg` fills that gap with custom **Metal
compute kernels** (compiled at runtime via `torch.mps.compile_shader` — no Xcode, no build
step), and installs as a transparent drop-in: stock `torch.linalg` calls on MPS tensors
just work, GPU-accelerated where it pays off.

It targets the regime the GPU actually wins: **batched many-small** matrices (per-cell /
per-cluster / per-window decompositions), one threadgroup per matrix, resident in
threadgroup memory.

![Op speedups on the Apple GPU](assets/speedups.png)

## Install

```bash
pip install -e .          # pure Python; the Metal shader compiles at runtime
```
Requires Apple Silicon + macOS and PyTorch ≥ 2.10 (for `torch.mps.compile_shader`).

## Use

```python
import torch, metal_linalg

# Explicit API (auto-routes batched-small -> GPU kernels, else CPU):
w, V    = metal_linalg.eigh(A)              # A: (B, n, n), n <= 64
U, S, Vh = metal_linalg.svd(A)              # A: (B, m, n)

# Or a transparent drop-in for stock torch.linalg on MPS tensors:
metal_linalg.install()
w, V   = torch.linalg.eigh(A_on_mps)        # was NotImplementedError -> now GPU
Q, R   = torch.linalg.qr(M_on_mps)          # natively hangs on MPS  -> now GPU
x      = torch.linalg.lstsq(A_on_mps, b).solution
metal_linalg.uninstall()                    # (or: `with metal_linalg.patched(): ...`)
```

The patch only intercepts **MPS** tensors; CPU tensors pass straight through to the
original LAPACK path, unchanged.

## What's accelerated

| ops | on MPS |
|---|---|
| `eigh`, `eigvalsh`, `svd`, `svdvals`, `pinv`, `matrix_rank`, `qr`, `lstsq` | **GPU-accelerated** for batched-small via the Metal kernels; CPU round-trip otherwise |
| `eig`, `eigvals`, `slogdet`, `cond`, `matrix_power` | transparent **CPU round-trip** (no GPU kernel — just makes the call succeed and stay on-device) |

CPU round-trip moves inputs to CPU, runs LAPACK, and moves the result **back to the input
device/dtype**, preserving the `torch.return_types` structseq (so `.eigenvalues`,
unpacking, etc. keep working).

## Benchmarks (Apple M5 Pro, batch 16,384, vs CPU/Accelerate)

| op | size | speedup |
|---|---|--:|
| `eigh` | 16×16 | **7.5×** |
| `svd` | 48×16 | **6.4×** |
| `pinv` | 40×20 | **6.2×** |
| `lstsq` | 64×32 | **6.0×** (fused QR-solve) |
| `qr` | 64×32 | **3.3×** (Householder) |
| `matrix_rank` | 24×16 | **1.7×** |

All match LAPACK to ~1e-6 (fp32). Speedups are steady-state throughput once the batch
saturates the GPU; timings are data-resident-on-GPU. See [`metal_linalg/DEVELOPMENT.md`](metal_linalg/DEVELOPMENT.md)
for full size-vs-speedup tables, the per-op tests, and the negative results.

## How it works

Four custom Metal kernels, each one threadgroup per matrix with the matrix in threadgroup
memory:

- **`eigh`** — two-sided cyclic Jacobi (values + vectors).
- **`svd`** — one-sided (Hestenes) Jacobi; accurate for small singular values; tall direct, wide via transpose.
- **`qr`** — Householder, single direct pass (no convergence iteration).
- **`lstsq`** — fused Householder QR-solve: factorize, apply `Qᵀ` to the RHS, and back-substitute `R x = Qᵀb`, all in-kernel.

`pinv`/`matrix_rank` are built from the GPU SVD. The kernels are dispatched zero-copy on
MPS tensors via `torch.mps.compile_shader`.

**The empirical rule this project found:** a GPU op beats CPU only when it runs through a
*custom* Metal kernel — leaning on torch's *native* batched MPS `cholesky`/`solve_triangular`
over many tiny matrices is slow and loses. (CholeskyQR and an unfused QR-solve `lstsq` were
both measured ~0.1–0.7× and rejected; see DEVELOPMENT.md.)

## Scope & limitations

- **Batched-small is the sweet spot.** GPU wins peak around n≈16 and fade past n≈64; a
  single large matrix is faster on the CPU (Apple's AMX + unified memory), so those route
  to CPU. There is no blocked/multi-threadgroup large-matrix path.
- **fp32** (Apple GPUs have no fp64; fp16 was tested and is not faster on M-series).
- **Sizes:** batched `eigh` n ≤ 64; `svd`/`qr`/`lstsq` max dim ≤ 64, min dim ≤ 32; `lstsq` ≤ 8 RHS columns.
- `eigh` is symmetric/Hermitian; general non-symmetric `eig` is CPU round-trip.

## References

This work builds on, and was informed by:

- **`tashiscool/fp8-mps-metal`** — the `torch.mps.compile_shader` runtime-kernel pattern
  used to dispatch custom Metal kernels on MPS tensors, and a clear catalog of the MPS
  linalg gaps (eigh/qr/svd/cholesky). <https://github.com/tashiscool/fp8-mps-metal>
- **Alomairy, R., et al. (2025).** *Performant Unified GPU Kernels for Portable Singular
  Value Computation Across Hardware and Precision* (NextLA.jl). arXiv:2508.06339.
  <https://arxiv.org/abs/2508.06339> — confirmed that no SVD/eigh exists on Apple Metal and
  informed the algorithm choice (Jacobi, which yields vectors and handles rectangular
  matrices, over the bidiagonalization + divide-and-conquer pipeline).

See [`CITATION.cff`](CITATION.cff) to cite this package.

## License

MIT — see [LICENSE](LICENSE).
