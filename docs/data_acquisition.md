# Data Acquisition

- IMPORTANT: Call the scripts get_stations_pr.sh and get_temp_pr_cdo.sh from the project root because they create another directories with the outputs.

- Run the following script to download the list of weather stations in Puerto Rico:

```bash
./scripts/get_stations_pr.sh
```

Expected outputs:

  - stations_GHCND_BBOX_..._2020-01-01_2020-12-31.json

  - stations_GHCND_BBOX_..._2020-01-01_2020-12-31.csv

The outputs are store in a path defined in script: data/raw/noaa/stations/

This CSV has a good header already:

```
bash
id,name,latitude,longitude,elevation,mindate,maxdate
```

If that works, move on.

- Fetch daily temps TMAX/TMIN for those stations using get_temp_pr_cdo.sh 

```
bash
./scripts/get_temp_pr_cdo.sh 
``` 

Expected output:
✓ Done. Wrote:
  data/raw/noaa/temps/temps_GHCND_2020_2020_tall.csv
Tip: values for GHCND TMAX/TMIN are in *tenths of °C*; divide by 10 later to get °C.

