# FSIAtlas — 5-City Indian Building Stock, Occupancy & Real FSI

Interactive geospatial ML and urban-regulation atlas covering **5 major Indian metros** (`Mumbai`, `Pune`, `Bengaluru`, `Hyderabad`, `Chennai`) — modeling **1.89M conflated buildings** and **20.36B sq ft** against statutory FSI caps (`DCPR 2034`, `UDCPR`, `RMP`, `GO 168`, `TNCDBR`).

- **Live interactive atlas:** https://sanh2o.github.io/fsi-atlas/
- **Visuals included:** 3D Blender Cycles maquettes, 24-frame `360°` turntables, and orthographic SVG blueprints in `web/renders/`.
- **Validation:** 5-fold Spatial Block CV scores and GHSL E2025 ward-level population checks in `web/figures/`.

## Caveats & Limits

- Building heights and occupancy mixes are modeled estimates grounded in open footprints (including Microsoft 2026-11-12 coverage audits with 0% height tags in all 5 metros) and GHSL E2025 rather than individual municipal property rolls.
- Large raw rasters (`~792 MB`) and local Blender build scripts are excluded from this public repository.

## Run Tests Locally

```bash
PYTHONPATH=src pytest -q tests/
```

## License

MIT License — see [`LICENSE`](LICENSE).
