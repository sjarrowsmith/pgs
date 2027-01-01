# pgs
Probabilistic Global Search for Seismic or Acoustic Location

Locates an event from P and S arrival times and backazimuths, in any combination. Every point of a latitude, longitude and
depth grid is scored, so the result is a map of every location that fits, with no starting guess and no assumption that the
uncertainty is an ellipse. The method is described in Arrowsmith et al. (2021), *Event location with sparse data: When
probabilistic global search is important*, Seismological Research Letters, 92 (2A), 976-985,
https://doi.org/10.1785/0220200292

## Installing dependencies with conda
```
conda env create -f environment.yml
conda activate pgs
```

## Getting started
Describe the stations, the grid to search and the measurements in a TOML file, `event.toml`:
```toml
model_file = "event.model"      # predicted travel times are kept here, and made when needed
earth_model = "ak135"           # a model that comes with ObsPy, or a .tvel file

[grid]
bounds = [-97.78, -97.57, 36.57, 36.66, 0.0, 10.0]    # lon, lat, depth (km)
N_lon = 40
N_lat = 40
N_d = 20                        # 1 to fix the depth

[stations]
stnm = ["STN1", "STN2", "STN3"]
stla = [36.6153, 36.617, 36.581]
stlo = [-97.733, -97.601, -97.662]

[data]                          # one value for each station, "" where there is none
t_p = ["2016-01-01T12:00:00.589", "2016-01-01T12:00:01.807", "2016-01-01T12:00:01.354"]
t_s = ["2016-01-01T12:00:00.988", "", "2016-01-01T12:00:02.270"]
b = ["37.7", "281.3", ""]
```
Then:
```python
import pgs

event = pgs.locate('event.toml', t_std=0.2, b_std=5)    # uncertainties in s and degrees
print(event)
event.plot()
```
`t_std` and `b_std` can also be lists, with one value for each station. `tutorial.ipynb` has a complete example.

## Changes in January 2027
- **Travel times.** Fixed an error in the interpolation of travel times between distances. Its size depends on `del_dist`:
  with 0.1 km, as in the tutorial, it is at most 0.03 s and makes little difference to locations. If you used a much larger
  spacing, such as the old default of 5 km, it is worth running the location again. Backazimuths were not affected, and model
  files from older versions are replaced automatically.
- `pgs.locate` is new. It needs no origin time grid.
- `do_location` and the plotting functions work as before, except that the likelihood is scaled to a largest value of 1.
- A backazimuth of exactly 0 is no longer ignored, and `N_lon` and `N_lat` can differ when plotting.

## Tests
`python tests/test_pgs.py`, or `pytest`
