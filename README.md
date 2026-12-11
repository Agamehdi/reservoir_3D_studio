# Reservoir 3D Studio (educational MVP)

## Install and run

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Workflow
1. **Reservoir Builder:** set grid, porosity, permeability and fluid viscosities, then click Apply.
2. **Well Designer:** select cells on the 2D map or enter cell indices; add/edit producers and injectors.
3. **Run Simulation:** use roughly balanced reservoir-volume injection and production rates, choose duration and click Run.
4. **3D Results:** move the time slider and switch pressure, saturation and permeability.
5. **Forecast & Wells:** inspect rates, cumulative volumes and well performance.
6. **Scenario Comparison:** run scenarios with different names, then compare curves.
7. **PVT / Compositional Lab:** educational Wilson K-value flash calculation only.
8. **Import / Export:** save or load model JSON; export production CSV.

## Scope and limitations
This is an **educational** finite-volume 3D oil-water IMPES prototype, **not** a commercial black-oil or compositional simulator. It assumes incompressible oil/water, Cartesian grid, Corey relperm, no-flow boundaries, and rate-controlled single-cell wells. Pressure uses a small constant compressible storage term; saturation uses explicit upwind transport. It omits free gas, dissolved gas, pressure-dependent PVT, BHP controls, well indices, faults, aquifers, gravity, capillary pressure, EOS-based compositional flow, horizontal well trajectories, history matching, and automatic well optimization. The Wilson flash lab is not EOS-based. No field validation has been performed. Rate units are **reservoir m³/day**, and cumulative oil is reservoir m³, not stock-tank barrels. The app is intended for teaching, exploration and software prototyping, not field decisions.

The current 3D display uses cell-center markers for performance, not true volumetric voxel surfaces. Grid size is limited to 25,000 cells.
