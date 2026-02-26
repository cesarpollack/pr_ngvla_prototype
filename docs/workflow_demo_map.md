## Reproducing the Thursday demo map (Temperature 2020)

1. Activate the environment: `conda activate meteo_research_ngVLA`
2. Confirm the processed file exists:  
   `data/processed/daily_temps_pr.csv`
3. If not, rebuild it using the CLI:  
   ```bash
   python pr_ngvla_cli.py \
       --stations data/raw/noaa_cdo/stations_PR.csv \
       --temps    data/raw/noaa_cdo/temps_GHCND_2020_2020_tall.csv \
       --out-daily data/processed/daily_temps_pr.csv
4. Run the Python script below to create the scatter map.
5. Output file: outputs/maps/temp_scatter_2020.png
6. The map shows Puerto Rico stations colored by mean temperature (°C).
7. CRS: WGS84 (EPSG:4326); color scale: continuous “coolwarm”.
8. Uses only GeoPandas, Matplotlib, and Pandas.
9. Expected runtime: < 10 seconds.
10. Purpose: quick visual demo for Thursday meeting.