# Changes

## 2.0.0 (January 2027)
- `pgs.locate` is new. It returns a result that can be printed and plotted, and needs no grid of origin times.
- Infrasound arrival times can be used in the location, each with its own celerity.
- Uncertainties can be different for each station, and can be kept in the configuration file.
- Much faster, and dask is no longer needed.
- Mistakes in the configuration are explained.
- `do_location` and the plotting functions work as before, except that the likelihood is scaled to a largest value of 1.
- Fixed an error in the interpolation of travel times between distances. Its size depends on `del_dist`: with 0.1 km, as in the
  tutorial, it is at most 0.03 s and makes little difference to locations. If you used a much larger spacing, such as the old
  default of 5 km, it is worth running the location again. Backazimuths were not affected, and model files from older versions
  are replaced automatically.
- Fixed: a backazimuth of exactly 0 was ignored, and depth sections needed `N_lon` and `N_lat` to be equal.

## 1.0 (2020)
- First version, used by Arrowsmith et al. (2021).
