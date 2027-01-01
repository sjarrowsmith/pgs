# pgs

**Probabilistic Global Search for seismic or acoustic location**

`pgs` locates an event from any combination of

- P and S arrival times,
- infrasound arrival times,
- backazimuths.

It scores every point of a grid, so the answer is a map of every location that fits the data, not a single point with an ellipse
around it. It needs no starting guess. This matters most when there are only a few stations.

![Location of the Antares explosion](docs/antares.png)

*The 2014 Antares rocket explosion, located from three infrasound arrival times and one backazimuth. The black line encloses 90% of
the probability, the dashed lines cross at the launch pad, and the curve is the probability of the origin time.*

## Installation

```bash
git clone https://github.com/sjarrowsmith/pgs.git
cd pgs
conda env create -f environment.yml
conda activate pgs
pip install --no-deps -e .
```

The last line lets you `import pgs` from any folder.

## Quick start

From the `pgs` folder:

```python
import pgs

event = pgs.locate('examples/antares.toml')
print(event)
event.plot()
```

```
Most probable source, and the range that holds 90% of the probability:
  latitude     37.8000   (37.2196 to 38.3067)
  longitude    -75.5500   (-76.4072 to -74.8265)
  depth        0.0 km (fixed)
  origin time  2014-10-28 22:22:36   (-253 to +205 s)
  90% region   22,000 km2
```

## Examples

Each example is a short text file that describes one event. Copy the one closest to your data and change the numbers.

| File | Measurements | What it shows |
|---|---|---|
| [`antares.toml`](examples/antares.toml) | Infrasound times at three stations, one backazimuth | A real explosion, 430 to 1150 km away. Times and direction locate it together, but not separately |
| [`seismic.toml`](examples/seismic.toml) | P and S times at three stations | A small earthquake, with its depth (synthetic) |
| [`seismoacoustic.toml`](examples/seismoacoustic.toml) | P times at four stations, backazimuths at two | An explosion at the surface, from seismic and infrasound data together (synthetic) |

Try leaving measurements out, or trusting them less:

```python
pgs.locate('examples/antares.toml', use_b=False).plot()         # times only: a long region along the coast
pgs.locate('examples/antares.toml', b_std=5).plot()             # a less certain direction
pgs.locate('examples/seismic.toml', use_s=False).plot()         # without S, the depth is poorly known
```

[`tutorial.ipynb`](tutorial.ipynb) goes through these at more length, and shows how to make synthetic events to plan a network.

## Your own event

```toml
[grid]
bounds = [-89.0, -61.0, 29.5, 47.0, 0.0, 0.0]    # min and max longitude, latitude and depth (km)
N_lon = 561                                      # number of points
N_lat = 351
N_d = 1                                          # 1 for a fixed depth

[stations]
stnm = ["N63A", "M65A", "I63A", "I51GB"]
stla = [40.9878, 41.5620, 44.0505, 32.3615]
stlo = [-72.5206, -70.6466, -70.5809, -64.6987]

[data]                                           # one value for each station, "" where there is none
t_i = ["2014-10-28T22:47:05", "2014-10-28T22:56:01", "2014-10-28T23:09:07", ""]
celerity = [0.2991, 0.2955, 0.2909, ""]
b = ["", "", "", "304.5"]

[uncertainty]                                    # one value, or one for each station
i_std = [14, 20, 28, ""]
b_std = 2
```

| Section | Name | Meaning |
|---|---|---|
| `[data]` | `t_p`, `t_s` | P and S arrival times (UTC) |
| | `t_i` | Infrasound arrival times (UTC) |
| | `celerity` | Distance divided by travel time for each infrasound arrival (km/s); 0.3 if not given |
| | `b` | Backazimuths, clockwise from north (degrees) |
| `[uncertainty]` | `t_std` | Standard deviation of P and S times (s); 0.2 if not given |
| | `i_std` | Standard deviation of infrasound times (s). They are only used if this is given |
| | `b_std` | Standard deviation of backazimuths (degrees); 5 if not given |

P and S times also need these two lines at the top of the file:

```toml
earth_model = "ak135"           # a model that comes with ObsPy, or the path of a .tvel file
model_file = "event.model"      # predicted travel times are kept here, and made when needed
```

**Choosing the uncertainties.** They should include the error of the prediction, not only of the measurement. For infrasound the
prediction is usually the larger: a celerity known to 3% gives 60 s in a travel time of 2000 s. Winds turn backazimuths by several
degrees, so use about 5 degrees if you have not corrected them, and less if you have.

**Choosing the grid.** Start with a wide, coarse grid, then make it smaller and finer around the result. `pgs` warns you if the best
location is on the edge.

## Using the result

```python
event.latitude, event.longitude, event.depth, event.origin_time     # the most probable source
event.area(0.9)                                                     # area of the 90% region (km2)
event.interval('depth', 0.9)                                        # 90% interval of 'lat', 'lon' or 'depth'
event.marginal('lat', 'lon')                                        # probability density, as an array
event.plot(cred=0.95, true=(37.83, -75.49))                         # 95% region, with a known source marked
event.plot(show=False).savefig('event.png')
```

`help(pgs.locate)` lists every option. `pgs.do_location` returns the likelihood at every origin time as well, for the plotting
functions of earlier versions.

## How it works

For a trial source, each measurement is compared with its prediction. With Gaussian errors, the probability of the source is
proportional to the product of a term exp(-(residual / uncertainty)^2 / 2) for each measurement. `pgs` computes this at every point of
the grid, with every source in the grid equally likely beforehand, and integrates over the origin time exactly. P and S times are
predicted with TauP, infrasound times from the distance and the celerity, and backazimuths from the great circle.

Errors are taken to be independent. If all of the predictions are wrong in the same way, as when the atmosphere is faster than
expected, the true uncertainty is larger than the one shown.

## Citing

Arrowsmith, S., J. Park, I.-Y. Che, B. Stump, and G. Averbuch (2021). Event location with sparse data: When probabilistic global
search is important, *Seismological Research Letters*, 92 (2A), 976-985, https://doi.org/10.1785/0220200292

The Antares arrival times are from Vergoz et al. (2018), in *Infrasound Monitoring for Atmospheric Studies*, Springer.

## Tests

`python tests/test_pgs.py` (or `pytest`) runs the tests in less than a minute. Changes between versions are listed in [`CHANGELOG.md`](CHANGELOG.md).

## License

[MIT](LICENSE)
