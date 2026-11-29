# PandaROCS (Python Bindings)

**High-Performance 3D Gaussian Shape, Pharmacophore ("Color") & Potency (`IC50` / `pIC50`) Virtual Screener in Rust**

> **Strictly for Academic & Non-Commercial Research Only.**  
> Commercial use is strictly prohibited without a separate commercial license agreement. See `LICENSE`.

Full documentation, benchmarks, and the Apple HIG / Liquid Glass Studio UI are available at:  
https://github.com/pritampanda15/PandaROCS

## Quick Example

```python
import pandarocs

query = pandarocs.Molecule.from_file("examples/data/ibuprofen_query.sdf")[0]
pandarocs.Database.build(["examples/data/nsaid_panel.sdf"], "panel.prodb")
db = pandarocs.Database.open("panel.prodb")

# Releases the Python GIL for full multi-core Rust SIMD (NEON / AVX2) screening
hits = db.screen(query, top_k=50, metric="tanimoto_combo", opt_mode="combo")
for h in hits[:5]:
    print(h)

# 3D-ROCS Gaussian Process Potency Prediction (pIC50 / IC50 / ΔG + LOO-CV)
train = pandarocs.Molecule.from_file("examples/data/cox2_sar_train.sdf")
qsar = pandarocs.QsarModel.fit(train)
print(f"LOO Q2={qsar.loo_q2:.3f}, RMSE={qsar.loo_rmse:.3f}, Spearman={qsar.spearman_rho:.3f}")
for pred in qsar.predict(pandarocs.Molecule.from_file("examples/data/nsaid_panel.sdf")):
    print(pred)
```
