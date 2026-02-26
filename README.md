# pr-ngVLA
## **IMPORTANT TASK**
YOU MUST UNIFY THE OUTPUT DIRECTORIES OF THE CODES. THE FOLLOWING DIRECTORIES FOR OUTPUTS:
outputs/maps, outputs/tables, results, figures
FOR CLARITY REASONS WE MUST SIMPLIFY THE OUTPUT DIRECTORY STRUCTURE.

This repository contains the project **Characterization of the Weather Conditions for the ngVLA in Puerto Rico**.

It includes Python code for performing GIS and spatial analysis to identify optimal sites in Puerto Rico for the ngVLA infrastructure.

## Project Description

This project applies Python-based GIS and spatial analysis techniques to characterize the weather conditions across Puerto Rico.
By integrating meteorological station data with geospatial tools,
the analysis aims to identify regions with the most favorable conditions for installing components of the ngVLA infrastructure.

## Data Acquisition

- Run the following script to download the list of weather stations in Puerto Rico:

```bash
./scripts/get_stations_pr.sh
```

- Fetch daily temps TMAX/TMIN for those stations using get_temp_pr_cdo.sh

```
bash
./scripts/get_temp_pr_cdo.sh
:
