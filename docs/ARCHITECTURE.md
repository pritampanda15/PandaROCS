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

## 6. `.prodb` v2 Streaming Binary File Layout

All multi-byte sections are 32-byte aligned for direct zero-copy `mmap` slicing via `bytemuck`, indexed in constant RAM via disk-backed streaming (`ProdbStreamBuilder`):

```
[ 128-byte ProdbHeader ("PRODB001", version=2, counts, offsets, gaussian_p) ]
[ 32-byte aligned ConformerRecord[num_conformers] (112 bytes each)          ]
[ 32-byte aligned Atom SoA Pool: x[], y[], z[], alpha[], amp[] (f32)        ]
[ 32-byte aligned Color SoA Pool: x[], y[], z[], alpha[], weight[] (f32)    ]
[ 32-byte aligned Color Type Pool: type[] (u8)                              ]
[ 32-byte aligned Heavy-Atom Element Pool: elem[] (u8) — v2 3D recovery     ]
[ 32-byte aligned UTF-8 String Table (conformer & molecule names)           ]
```

Storing heavy-atom atomic numbers in v2 allows aligned 3D poses and covalent bonds (inferred via Bondi covalent radii) to be reconstructed directly out of `.prodb` without keeping original SDF/MOL2 files on disk.

## 7. Receptor Pocket Exclusion Volumes (PDB & mmCIF)

When a receptor binding pocket (`.pdb` or `.cif`/`.mmcif`) is supplied, heavy protein atoms within `pocket_cutoff` (default `6.0 Å`) of the query ligand (excluding waters) are transformed into the query's canonical frame and folded directly into the 7D quaternion BFGS objective:

$$E_{\text{total}}(\mathbf{q}, \mathbf{t}) = V_{AB}(\mathbf{q}, \mathbf{t}) + \lambda_c C_{AB}(\mathbf{q}, \mathbf{t}) - \lambda_{\text{clash}} \sum_{j, e} w_e \exp\!\left(-\Delta_{je} \|\mathbf{b}_j - \mathbf{r}_e\|^2\right)$$

with exact analytical steric clash forces and torques. In PandaROCS Studio, pocket residues are grouped by `(chain_id, res_seq, res_name)` for 3D side-chain stick rendering, floating residue labels, and H-bond / steric clash contact mapping.

## 8. 3D-ROCS Gaussian Process Potency Predictor (`qsar.rs`)

Given $N \ge 4$ labeled 3D training ligands carrying experimental `pIC50`, `pKi`, `pEC50`, `IC50_nM`, or `IC50_uM` values, PandaROCS computes the pairwise 3D alignment matrix and embeds each molecule into an empirical similarity feature vector:

$$\boldsymbol{\phi}(x) = \left[T_{\text{shape}}(x, t_1), \dots, T_{\text{shape}}(x, t_N),\; 1.25\, T_{\text{color}}(x, t_1), \dots, 1.25\, T_{\text{color}}(x, t_N)\right] \in \mathbb{R}^{2N}$$

A guaranteed positive-definite RBF Gaussian Process $K_{ij} = \sigma_f^2 \exp(-\|\boldsymbol{\phi}_i - \boldsymbol{\phi}_j\|^2 / 2\ell^2) + \sigma_n^2 \delta_{ij}$ is solved via Cholesky decomposition ($K = L L^T$), and $(\ell, \sigma_n^2)$ are selected automatically by exact analytical Leave-One-Out Cross-Validation (Rasmussen & Williams Eq. 5.12):

$$\hat{y}_{-i} = y_i - \frac{[K^{-1}(\mathbf{y} - \bar{y})]_i}{[K^{-1}]_{ii}}, \qquad \sigma_{-i}^2 = \frac{1}{[K^{-1}]_{ii}}$$

Predictions report `pIC50 ± σ`, `IC50`, estimated binding free energy $\Delta G \approx -1.364 \cdot \mathrm{pIC}_{50}\text{ kcal/mol}$ (298 K), optional receptor pocket steric clash penalties, and a 3-tier Applicability Domain (`High` $\ge 1.30$, `Moderate` $0.95\text{–}1.30$, `Low` $< 0.95$ nearest-neighbor `TanimotoCombo`).

## 9. Cross-Platform GPU Compute Engine (`gpu.rs` / `rocs_gpu.wgsl`)

Compiled via `wgpu` to native **Apple Metal**, **Vulkan**, and **DirectX 12**, each GPU workgroup (`@workgroup_size(64)`) assigns one conformer per thread across 65,536-conformer streaming chunks:

1. Evaluates exact Grant & Pickup Shape + Mills-Dean Color overlaps over all 4 canonical inertial starts.
2. Refines top start(s) in GPU registers using analytical SO(3) Lie-algebra torque ascent ($\boldsymbol{\tau} = \sum_j (R(\mathbf{q})\mathbf{b}_j^0) \times \mathbf{f}_j$, $\mathbf{q}_{k+1} = \mathrm{normalize}(\delta\mathbf{q}(\epsilon\boldsymbol{\tau}) \cdot \mathbf{q}_k)$) with backtracking line search.
3. Supports exact Cauchy-Schwarz prefiltering and original-frame rigid transform composition for both `pandarocs screen --gpu` and `pandarocs bench --gpu`.
