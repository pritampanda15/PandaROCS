# PandaROCS Architecture & Mathematical Reference

## 1. Analytical Gaussian Molecular Volume Overlap

Following Grant, Gallardo & Pickup (*J. Comput. Chem.* 1996, 17, 1653–1666), each heavy atom $i$ at $\mathbf{x}_i \in \mathbb{R}^3$ with van der Waals radius $r_i$ is modeled as an isotropic spherical Gaussian:

$$g_i(\mathbf{r}) = p \exp\!\left(-\alpha_i \|\mathbf{r} - \mathbf{x}_i\|^2\right), \qquad \alpha_i = \frac{\kappa}{r_i^2}, \qquad \kappa = \pi \left(\frac{3p}{4\pi}\right)^{2/3}$$

With the ROCS standard amplitude $p = 2.7$, each single-atom Gaussian integrates exactly to the hard-sphere volume $\frac{4}{3}\pi r_i^3$.

The exact analytical pairwise overlap integral between reference atom $i$ and rigidly transformed fit atom $\mathbf{b}_j(\mathbf{q}, \mathbf{t}) = R(\hat{\mathbf{q}})\mathbf{b}_j^0 + \mathbf{t}$ is:

$$V_{ij} = p_i p_j \left(\frac{\pi}{\alpha_i + \alpha_j}\right)^{3/2} \exp\!\left(-\Delta_{ij}\|\mathbf{b}_j - \mathbf{a}_i\|^2\right), \qquad \Delta_{ij} = \frac{\alpha_i \alpha_j}{\alpha_i + \alpha_j}$$

with analytical coordinate gradient:

$$\frac{\partial V_{ij}}{\partial \mathbf{b}_j} = -2 \Delta_{ij} V_{ij} (\mathbf{b}_j - \mathbf{a}_i)$$

## 2. Pharmacophore ("Color") Force Field

PandaROCS perceives six ROCS Implicit Mills-Dean pharmacophore feature types directly from the covalent graph (no RDKit runtime dependency):

| Type | Perception Rule Summary | Default Radius | Default Weight |
| :--- | :--- | :---: | :---: |
| `Donor` | N–H, O–H (non-carboxylate), S–H | 1.0 Å | 1.00 |
| `Acceptor` | Lone-pair O and non-amide/non-pyrrole N | 1.0 Å | 1.00 |
| `Cation` | Formal `+` (non-nitro), guanidinium/amidine, aliphatic amines | 1.0 Å | 1.20 |
| `Anion` | Carboxylate midpoint, sulfonate/phosphate, tetrazole, formal `-` | 1.0 Å | 1.20 |
| `Hydrophobe` | Spatially clustered non-polar C, Cl/Br/I, organic F, thioether S | 1.0 Å | 0.75 |
| `Ring` | Aromatic 5- and 6-membered ring centroids (explicit & Kekulé Hückel) | 1.2 Å | 1.00 |

Color features overlap via the smooth Gaussian kernel $\exp(-\|\mathbf{u}_k - \mathbf{v}_l\|^2 / (r_k^2 + r_l^2))$ weighted by the customizable $6\times 6$ interaction matrix, yielding exact gradients for **joint Shape + Color (`Combo`) BFGS optimization**.

## 3. Analytical 7D Quaternion BFGS Optimization

During `.prodb` indexing, each conformer is canonicalized into its volume-weighted principal-axis frame via a right-handed $3\times 3$ symmetric Jacobi eigensolver (`det(R) = +1`). Screening therefore launches directly from the four canonical Klein four-group orientations:

$$\mathbf{q}_0 = (1,0,0,0),\quad \mathbf{q}_1 = (0,1,0,0),\quad \mathbf{q}_2 = (0,0,1,0),\quad \mathbf{q}_3 = (0,0,0,1), \quad \mathbf{t}_0 = \mathbf{0}$$

In each BFGS step, the SIMD kernel fuses overlap, net force $\mathbf{F} = \sum_j \nabla_{\mathbf{b}_j} f$, and force-position outer product $G = \sum_j (\nabla_{\mathbf{b}_j} f)(\mathbf{b}_j^0)^T$. The exact quaternion gradient is recovered in $O(1)$ via:

$$\frac{\partial f}{\partial \hat{q}_k} = \mathrm{tr}\!\left(G^T \frac{\partial R}{\partial \hat{q}_k}\right), \qquad \nabla_{\mathbf{q}} f = \frac{1}{\|\mathbf{q}\|}\left(I - \hat{\mathbf{q}}\hat{\mathbf{q}}^T\right)\nabla_{\hat{\mathbf{q}}} f$$

The $7\times 7$ dense inverse Hessian fits in 392 bytes (L1 cache), converging in ~10–35 iterations with Armijo backtracking and zero heap allocations in the screening inner loop.

## 4. SIMD Kernel Design

- **ARM64 NEON (`aarch64`)**: 4-wide `float32x4_t` FMA inner loop with a degree-5 minimax polynomial `exp(x)` on $[-20, 0]$ using IEEE-754 exponent bit scaling (`< 2e-5` relative error vs `f64`).
- **x86_64 AVX2 + FMA**: 8-wide `__m256` runtime-dispatched kernel with `_mm256_fmadd_ps` and identical polynomial `exp`.
- **SoA 8-lane padding**: Reference and fit heavy-atom arrays are padded to multiples of 8 with `amplitude = 0.0`, eliminating all tail-loop branches.

## 5. Exact Cauchy-Schwarz Zero-False-Negative Prefilter

Because Gaussian overlap is an $L^2(\mathbb{R}^3)$ inner product $O_{AB} = \langle G_A, G_B \rangle$, Cauchy-Schwarz strictly guarantees $O_{AB} \le \sqrt{O_{AA} O_{BB}}$, hence:

$$T(A, B) \le \frac{\sqrt{O_{AA} O_{BB}}}{O_{AA} + O_{BB} - \sqrt{O_{AA} O_{BB}}}$$

Evaluated in $O(1)$ directly from `.prodb` header records, any conformer whose exact upper bound falls below `--min-score` is skipped in nanoseconds with **zero false negatives**.

## 6. `.prodb` Binary File Layout

All multi-byte sections are 32-byte aligned for direct zero-copy `mmap` slicing via `bytemuck`:

```
[ 128-byte ProdbHeader ("PRODB001", version, counts, offsets, gaussian_p) ]
[ 32-byte aligned ConformerRecord[num_conformers] (112 bytes each)        ]
[ 32-byte aligned Atom SoA Pool: x[], y[], z[], alpha[], amp[] (f32)      ]
[ 32-byte aligned Color SoA Pool: x[], y[], z[], alpha[], weight[] (f32)  ]
[ 32-byte aligned Color Type Pool: type[] (u8)                            ]
[ 32-byte aligned UTF-8 String Table (conformer & molecule names)         ]
```
