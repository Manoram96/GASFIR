# SALMON TDDFT input data

One folder per material, copied unchanged from the SALMON_data repository by
`tools/import_salmon.py` (source: SALMON_data `0981430`, 2026-10-16):

| file | content |
|---|---|
| `<sys>_xc_<xc>.csv` | one row per single-pulse run: wavelength, field, `n_e_final`, pulse settings, `status`, run `path`. Its `#` header explains every column and how to read the files below. |
| `<sys>_xc_<xc>_nex.csv.gz` | `n_e`, `n_h` vs time per run (join on `path`) |
| `<sys>_xc_<xc>_rt.csv.gz` | current, vector potential and field vs time per run |
| `<material>.yaml` | the SALMON config the runs were generated from (cell, k-grid, xc, pulses) |

`n_e` is **per simulation cell**: 8 atoms for Si and diamond (cubic, 10.26 and
6.72 bohr), 18 for SiO2 (orthorhombic, 9.285 x 16.082 x 10.214 bohr).

The fitter reads the flat tables in `Data/Unprocessed/` instead, which the same
script writes from these files. There `Y` is **per atom** -- `n_e_final / natom`,
with `natom` from the `.yaml` -- because GASFIR's `a0` is per atom; `n_e_final`
is kept as SALMON reports it, per cell, beside an `n_atoms` column. To refresh both after a new SALMON export:

```bash
python tools/import_salmon.py /path/to/SALMON_data
```
