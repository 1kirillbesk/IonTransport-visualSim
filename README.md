# IonTransport-visualSim

# Ion Transport Visualization

An interactive 2D visualization tool illustrating how salt concentration
gradients form inside an electrolyte cell under polarization. Built as a
teaching and intuition-building aid for understanding ion transport in
polymer electrolytes (e.g. PEO/LiTFSI).

## What it shows

When a voltage is applied across a symmetric cell, cations and anions drift
in opposite directions. Because the electrodes block the anion, a salt
concentration gradient develops across the cell. This tool animates that
process with individual particles, overlaying the live cation and anion
concentration profiles so the gradient build-up is visible in real time.

- Red = cations, blue = anions
- Toggle the electric field on/off to watch gradients form and relax
- Adjustable parameters: Brownian motion, drift strength, diffusion,
  particle count, and wall interactions

## Important note

This is a **qualitative visualization, not a quantitative transport
simulation.** The dynamics are a 2D mean-field cartoon designed to build
physical intuition for gradient formation. The diffusion and drift sliders
are illustrative controls and do not correspond to real, calibrated
transport coefficients. No quantitative transport conclusions should be
drawn from it.

## Running

Requires Python with numpy, matplotlib, and numba.

```bash
pip install numpy matplotlib numba
python ionSimulation_Basic.py
```

A standalone Windows executable is also available under Releases — no Python
installation required.

## Background

Developed alongside a master's thesis on the preparation and electrochemical
characterization of PEO/LiTFSI electrolytes for symmetric lithium cells.
