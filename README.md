# BWA-Ω — Bagalwad Weather Autonomous Intelligence

Automated 24/7 hyperlocal meteorological forecasting, verification, and agricultural alert engine for **Bagalwad, Sirwar Taluk, Raichur District, Karnataka, India** (`16.05382° N, 76.88767° E`, `408.0 m`).

## Architecture (₹0/month Autonomous Stack)
- **5 Global NWP Agencies:** ECMWF IFS, NOAA GFS, DWD ICON, UK Met Office, Météo-France
- **82-Member Probabilistic Ensembles:** ECMWF ENS (51) + NOAA GEFS (31)
- **Live Local Ground Truth:** KSNDMC Raichur District (189 Gram Panchayat rain gauges including `BAGALAWAD / 4702` + 34 Telemetric Weather Stations)
- **Continuous Verification:** Automatically scores all 5 agencies daily against KSNDMC sensors and activates inverse-MAE performance weighting after 7 verified days.
- **24/7 Automation:** GitHub Actions executes `src/bwa_engine.py` every 6 hours (`06:15, 12:15, 18:15, 00:15 IST`) and publishes `dashboard/index.html` + `dashboard/health.json` to GitHub Pages.
