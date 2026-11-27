# Public data sources and provenance

This release contains the Danish and UCI public source files. Austrian and NOAA source data are linked rather than mirrored. Cite each original record and associated publication.

| Dataset | Source and citation | License / reuse terms | Manuscript use |
|---|---|---|---|
| Austrian occupancy and indoor-environment sensor data | Siegl et al., *Data and Sourcecode from: Neural Network-based Occupancy Detection on the Edge*, Zenodo v2, DOI [10.5281/zenodo.11573783](https://doi.org/10.5281/zenodo.11573783); record: https://zenodo.org/records/11573783 | Zenodo record lists GNU Affero General Public License v3.0 or later. This release does not redistribute its archive or derived raw records. | Room A training/development and Room B shift slices in G3; Room A future slice in G5. |
| Danish residential indoor-environment and occupancy data | Andersen et al., *Dataset of room-level indoor environmental quality measurements and occupancy ground truth for five residential apartments in Denmark*, Zenodo, DOI [10.5281/zenodo.10761326](https://doi.org/10.5281/zenodo.10761326); record: https://zenodo.org/records/10761326 | Creative Commons Attribution 4.0 International (CC BY 4.0). The copy is provided with attribution; the original record remains authoritative. | Full five-apartment source record; Apartments 1–3 for G3 development and Apartments 4–5 for G5. |
| UCI Occupancy Detection | Candanedo, *Occupancy Detection*, UCI Machine Learning Repository, DOI [10.24432/C5X01N](https://doi.org/10.24432/C5X01N); official record: https://archive.ics.uci.edu/dataset/357/occupancy-detection | Creative Commons Attribution 4.0 International (CC BY 4.0). The archive is provided with attribution; the original record remains authoritative. | G3 uses datatraining.txt rows through 6000; G5 uses later rows and datatest2.txt. |
| NOAA ERSSTv5 sea-surface temperature | Huang et al. (2017), *Extended Reconstructed Sea Surface Temperature, Version 5 (ERSSTv5): Upgrades, Validations, and Intercomparisons*, *Journal of Climate*, 30(20), 8179–8205; NOAA/NCEI ERSSTv5, DOI [10.7289/V5T72FNM](https://doi.org/10.7289/V5T72FNM); source: https://www.ncei.noaa.gov/products/extended-reconstructed-sst | NOAA ERDDAP metadata states no constraints on data access or use and allows free redistribution, with an accuracy disclaimer. The source is linked rather than mirrored in this release. | G3 used Tier B years 1950–1990. Later years are not included here. |

## Data handling

- The Danish and UCI files are unmodified source records.
- Cite each original dataset and its associated publication.
- Preserve original units and timestamps and apply the manuscript preprocessing and contiguous-series boundaries.
- Do not treat overlapping windows, rooms in the same building, or multiple apartments from one record as independent buildings.
- The original repositories remain the source of record for raw data and current license terms.
