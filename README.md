# Umbilic Torus Highlights

A curated subset of my differential geometry and topology exploration on developable bands over torus knots.

This repository focuses on the strongest artifacts:
- a mathematical writeup,
- reproducible Python geometry code,
- sample outputs for visualization and fabrication,
- a Blender import helper.

## Repository Layout

- `docs/`
  - `The_Math.tex`: main writeup.
  - `The_Math.pdf`: compiled version.
- `assets/`
  - Key images referenced by the writeup (`Torus_Knot_Final.png`, `A_Test_Better.png`).
- `figures/`
  - Additional publication-quality figures and SVGs.
- `code/`
  - `planar_net.py`: main net-generation and export workflow.
  - `torus_tools.py`: centerline and intersection utilities.
- `blender/`
  - `blender_mesh_import.py`: import manifold CSV into Blender.
- `data/`
  - `manifold_data.csv`: example exported manifold and stitch-point data.

## Quick Start

1. Create and activate a Python environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the main script:

```bash
python code/planar_net.py
```

This produces plots and export artifacts such as SVG and CSV.

## Blender Import

In Blender's scripting workspace:

1. Open `blender/blender_mesh_import.py`.
2. Run it.

By default it loads `data/manifold_data.csv` from this repository. You can override the path by setting the `UMBILIC_MANIFOLD_CSV` environment variable.

## Notes

- The scripts are research-oriented and include direct plotting/export calls in module scope.
- Parameters (`R`, `r`, `p`, `q`) can be adjusted near the bottom of `code/planar_net.py`.
- This is a curated highlights repo, not the full working archive.
