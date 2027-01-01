'''
PGS: Probabilistic Global Search for seismic and acoustic event location

Quick start (see README.md and tutorial.ipynb):

    import pgs
    event = pgs.locate('examples/antares.toml')
    print(event)
    event.plot()

Method: every point of a latitude, longitude and depth grid is scored with the product of a Gaussian for each P and S
arrival time, infrasound arrival time and backazimuth (Arrowsmith et al., 2021, doi 10.1785/0220200292).
'''
import concurrent.futures
import contextlib
import hashlib
import json
import os
import sys
import tomllib
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import toml
from cartopy.io import shapereader
from matplotlib.dates import date2num, num2date
from matplotlib.ticker import MaxNLocator
from obspy import UTCDateTime
from obspy.taup import TauPyModel
from obspy.taup.taup_create import build_taup_model
from pyproj import Geod
from scipy.ndimage import gaussian_filter

__version__ = '2.0.0'

GEOD = Geod(ellps='sphere')
KM_PER_DEG = 111.1
MODEL_VERSION = 2                       # of the travel-time file; version 1 was a pickle


# ---------------------------------------------------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------------------------------------------------

def load_config(config):
    '''
    Returns the configuration as a dictionary, given a dictionary or the name of a TOML file, after checking it.
    Raises a ValueError that lists everything that is wrong.
    '''
    if not isinstance(config, dict):
        if not Path(config).exists():
            raise FileNotFoundError(f'No configuration file called {config}')
        with open(config, 'rb') as f:
            try:
                config = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise ValueError(f'{config} is not a valid TOML file: {e}') from None

    problems = []
    for name in ('grid', 'stations'):
        if name not in config:
            problems.append(f'"{name}" is missing')
    grid, stations = config.get('grid', {}), config.get('stations', {})
    for name in ('bounds', 'N_lon', 'N_lat', 'N_d'):
        if 'grid' in config and name not in grid:
            problems.append(f'"{name}" is missing from [grid]')
    bounds = grid.get('bounds')
    if bounds is not None:
        if len(bounds) != 6:
            problems.append('"bounds" needs six numbers: min_lon, max_lon, min_lat, max_lat, min_depth, max_depth')
        elif bounds[0] >= bounds[1] or bounds[2] >= bounds[3] or bounds[4] > bounds[5]:
            problems.append('"bounds" has a minimum larger than its maximum (order: lon, lat, depth)')
        elif max(abs(bounds[2]), abs(bounds[3])) > 90:
            problems.append('"bounds" has a latitude beyond 90 degrees (order: lon, lat, depth)')
    for name in ('N_lon', 'N_lat'):
        if grid.get(name, 2) < 2:
            problems.append(f'"{name}" must be at least 2')
    if grid.get('N_d', 1) < 1:
        problems.append('"N_d" must be at least 1')
    for name in ('stla', 'stlo'):
        if 'stations' in config and name not in stations:
            problems.append(f'"{name}" is missing from [stations]')
    n = len(stations.get('stla', []))
    if len(stations.get('stlo', [])) != n:
        problems.append('"stla" and "stlo" have different lengths')
    for section, names in (('data', ('t_p', 't_s', 'b', 't_i', 'celerity')), ('uncertainty', ('t_std', 'b_std', 'i_std'))):
        for name in names:
            values = config.get(section, {}).get(name)
            if values is not None and not isinstance(values, (int, float)) and len(values) != n:
                problems.append(f'"{name}" in [{section}] has {len(values)} values for {n} stations (use "" where there is none)')
    if problems:
        raise ValueError('Problems in the configuration:\n  - ' + '\n  - '.join(problems))
    return config


def _axes(config):
    '''Longitudes, latitudes and depths of the source grid'''
    g = config['grid']
    b = g['bounds']
    return np.linspace(b[0], b[1], g['N_lon']), np.linspace(b[2], b[3], g['N_lat']), np.linspace(b[4], b[5], g['N_d'])


def _origin_times(config):
    '''Trial origin times (matplotlib date numbers)'''
    if 'time-grid' not in config:
        raise ValueError('The configuration has no [time-grid], which do_location needs. pgs.locate does not need one.')
    t = config['time-grid']
    return np.linspace(date2num(UTCDateTime(t['t_start']).datetime), date2num(UTCDateTime(t['t_end']).datetime), t['N_t'])


def _measured(config, name):
    '''Measurements called name (t_p, t_s, t_i as UTCDateTime, b as degrees), one per station, None where there is none'''
    values = config.get('data', {}).get(name)
    if values is None:
        return [None] * len(config['stations']['stla'])
    return [None if v is None or v == '' else float(v) if name == 'b' else UTCDateTime(v) for v in values]


# ---------------------------------------------------------------------------------------------------------------------
# Predicted travel times and backazimuths
# ---------------------------------------------------------------------------------------------------------------------

def make_source_grid(bounds, N_lon, N_lat, N_d):
    '''
    Generates a source grid

    Inputs:
    bounds is a list with: [min_lon, max_lon, min_lat, max_lat, min_dep, max_dep]
    N_lon, N_lat, and N_d are the number of discrete points in lon, lat and depth

    Outputs:
    x, y are matrices containing horizontal nodes, with dimension [N_lat, N_lon]
    z is a vector of vertical nodes, with dimension [N_d]
    '''
    x, y = np.meshgrid(np.linspace(bounds[0], bounds[1], N_lon), np.linspace(bounds[2], bounds[3], N_lat))
    return x, y, np.linspace(bounds[4], bounds[5], N_d)


def _distances_backazimuths(x, y, stlo, stla):
    '''Distance (km) and backazimuth (degrees) from every station to every grid node, each [N_s, N_lat, N_lon]'''
    dist, baz = np.zeros((2, len(stla)) + x.shape)
    for i, (lo, la) in enumerate(zip(stlo, stla)):
        _, b, d = GEOD.inv(x, y, np.full(x.shape, lo), np.full(x.shape, la))
        dist[i], baz[i] = d / 1000, b % 360
    return dist, baz


def _earth_model_name(earth_model):
    '''
    Name or file to give to TauPyModel. A .tvel or .nd file is converted first, if that has not been done since it
    last changed.
    '''
    path = Path(earth_model)
    if path.suffix in ('.tvel', '.nd') and path.exists():
        built = path.with_suffix('.npz')
        if not built.exists() or built.stat().st_mtime < path.stat().st_mtime:
            build_taup_model(str(path), output_folder=str(path.resolve().parent), verbose=False)
        return str(built.resolve())
    return earth_model if path.suffix == '.npz' else str(earth_model).split('.')[0]


def _load_earth_model(earth_model):
    try:
        return TauPyModel(model=_earth_model_name(earth_model))
    except FileNotFoundError:
        raise ValueError(f'Earth model "{earth_model}" not found. Give the name of one that comes with ObsPy, such as "ak135" or '
                         '"iasp91", or the path of a .tvel file') from None


@contextlib.contextmanager
def _main_hidden():
    '''
    While this is active, new processes do not import the script that the user is running. Otherwise each of them would run
    it from the start, unless its code was under if __name__ == "__main__":
    '''
    main = sys.modules['__main__']
    saved = {name: main.__dict__.pop(name) for name in ('__file__', '__spec__') if name in main.__dict__}
    main.__spec__ = None
    try:
        yield
    finally:
        main.__dict__.update(saved)


_worker_model = None


def _start_worker(earth_model):
    global _worker_model
    _worker_model = _load_earth_model(earth_model)


def _first_arrivals(args, model=None):
    '''First arrival time for one depth and phase list at each distance (nan where there is none)'''
    depth, phases, dists = args
    times = np.full(len(dists), np.nan)
    for i, d in enumerate(dists):
        arrivals = (model or _worker_model).get_travel_times(source_depth_in_km=depth, distance_in_degree=d / KM_PER_DEG, phase_list=phases)
        if len(arrivals):
            times[i] = arrivals[0].time
    return times


def make_ttcurves(earth_model, grid_dists, z, p_phases=('P', 'p'), s_phases=('S', 's'), n_workers=None):
    '''
    Computes first-arrival travel time curves for a range of distances and depths

    Inputs:
    earth_model is the name of an Earth model
    grid_dists is a vector of distances (km)
    z is a vector of depths (km)
    n_workers is the number of processes (by default, half of the processors and at most 8; only one for short jobs)

    Outputs
    p-wave travel times for each distance and depth [N_distances, N_depths]
    s-wave travel times for each distance and depth [N_distances, N_depths]
    '''
    jobs = [(float(depth), list(phases), grid_dists) for phases in (p_phases, s_phases) for depth in z]
    if n_workers is None:
        n_workers = min(8, max(1, (os.cpu_count() or 2) // 2)) if len(jobs) * len(grid_dists) > 1000 else 1
    _earth_model_name(earth_model)                                  # converts a .tvel file once, before the workers start
    res = None
    if n_workers > 1:
        try:
            with _main_hidden(), concurrent.futures.ProcessPoolExecutor(n_workers, initializer=_start_worker, initargs=(earth_model,)) as pool:
                res = list(pool.map(_first_arrivals, jobs))
        except concurrent.futures.process.BrokenProcessPool:
            warnings.warn('Could not use several processes, so using one')
    if res is None:
        model = _load_earth_model(earth_model)
        res = [_first_arrivals(job, model) for job in jobs]
    res = np.array(res)
    return res[:len(z)].T, res[len(z):].T


def interpolate_times(dist, grid_dists, grid_times):
    '''
    Travel times at distances dist (any shape) from curves [N_distances, N_depths]. Returns dist.shape + [N_depths].

    Interpolates the square of the time against the square of the distance, which is exact for a straight ray from a
    buried source, where the curve itself bends sharply near the epicentre.
    '''
    dist, u = np.asarray(dist), np.asarray(grid_dists) ** 2
    out = np.empty(dist.shape + (grid_times.shape[1],))
    for k in range(grid_times.shape[1]):
        out[..., k] = np.sqrt(np.interp(dist ** 2, u, grid_times[:, k] ** 2, left=np.nan, right=np.nan))
    return out


def _per_station(config, section, name, value, default):
    '''
    One number for each station, from value if given, or else from the configuration, or else default. nan where it is "".
    '''
    value = config.get(section, {}).get(name, default) if value is None else value
    if not np.ndim(value):
        value = [value]
    n = len(config['stations']['stla'])
    if len(value) not in (1, n):
        raise ValueError(f'{name} has {len(value)} values for {n} stations')
    value = np.array([np.nan if v is None or v == '' else float(v) for v in value])
    if (value <= 0).any():
        raise ValueError(f'{name} must be larger than zero')
    return np.broadcast_to(value, n)


def _need_earth_model(config):
    missing = [k for k in ('model_file', 'earth_model') if k not in config]
    if missing:
        raise ValueError(f'P and S times need "{missing[0]}" in the configuration')


def _model_key(config):
    '''Identifies what the predictions depend on, so that a file made for another grid is not used by mistake'''
    source = config['earth_model']
    if Path(source).suffix in ('.tvel', '.nd') and Path(source).exists():
        source = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    parts = [MODEL_VERSION, source] + [config['grid'][k] for k in ('bounds', 'N_lon', 'N_lat', 'N_d')] + [config['stations'][k] for k in ('stlo', 'stla')]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def make_model_file(config, del_dist=1, p_phase=('P', 'p'), s_phase=('S', 's'), threads_per_worker=None, n_workers=None):
    '''
    Makes a model file for a given configuration, containing predicted travel times and backazimuths for each grid point.
    locate and do_location do this themselves when it is needed.

    del_dist defines the spacing in kilometers between each point on the travel time curve
    n_workers is the number of processes, chosen automatically by default (threads_per_worker is no longer used)
    '''
    config = load_config(config)
    _need_earth_model(config)
    if del_dist <= 0:
        raise ValueError('del_dist must be larger than zero')
    lons, lats, z = _axes(config)
    x, y = np.meshgrid(lons, lats)
    dist, b = _distances_backazimuths(x, y, config['stations']['stlo'], config['stations']['stla'])

    # Travel time curves, only at the distances found between the stations and the grid:
    nodes = [np.arange(np.floor(d.min() / del_dist), np.ceil(d.max() / del_dist) + 1) for d in dist]
    grid_dists = np.unique(np.concatenate(nodes)) * del_dist
    grid_times_p, grid_times_s = make_ttcurves(config['earth_model'], grid_dists, z, p_phase, s_phase, n_workers)

    with open(config['model_file'], 'wb') as f:
        np.savez(f, key=_model_key(config), t_p=interpolate_times(dist, grid_dists, grid_times_p),
                 t_s=interpolate_times(dist, grid_dists, grid_times_s), b=b)


def load_model_file(config):
    '''
    Returns predicted P times, S times [N_s, N_lat, N_lon, N_d] and backazimuths [N_s, N_lat, N_lon]. The file is made
    first if it does not exist, was made for other stations or another grid, or comes from an older version of pgs.
    '''
    config = load_config(config)
    _need_earth_model(config)
    path, reason = Path(config['model_file']), None
    if not path.exists():
        reason = 'does not exist yet'
    else:
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data['key']) == _model_key(config):
                    return data['t_p'], data['t_s'], data['b']
            reason = 'was made for another grid, set of stations or Earth model'
        except (ValueError, KeyError, OSError, EOFError):
            reason = 'is from an older version of pgs'
    print(f'{path} {reason}: computing travel times...')
    make_model_file(config)
    with np.load(path, allow_pickle=False) as data:
        return data['t_p'], data['t_s'], data['b']


def compute_predictions(config, evla, evlo, evdp, evt0, std_p=0, std_s=0, std_b=0, seed=None):
    '''
    Computes synthetic arrival times and backazimuths for an event, writes them to a TOML file named after the model file,
    and returns the new configuration

    - evt0 is the origin time (anything UTCDateTime accepts, or a matplotlib date number)
    - std_p, std_s and std_b are the standard deviations of Gaussian errors to add to P times, S times and backazimuths
    - seed makes the errors repeatable
    '''
    config = load_config({k: v for k, v in config.items() if k != 'data'} if isinstance(config, dict) else config)
    _need_earth_model(config)
    model, rng = _load_earth_model(config['earth_model']), np.random.default_rng(seed)
    t0 = UTCDateTime(num2date(evt0)) if isinstance(evt0, (int, float, np.number)) else UTCDateTime(evt0)
    dist, baz = _distances_backazimuths(np.array([[evlo]], float), np.array([[evla]], float), config['stations']['stlo'], config['stations']['stla'])
    data = dict(t_p=[], t_s=[], b=[])
    for d, b in zip(dist.ravel(), baz.ravel()):
        for name, phases, std in (('t_p', ['P', 'p'], std_p), ('t_s', ['S', 's'], std_s)):
            t = _first_arrivals((evdp, phases, [d]), model)[0]
            data[name].append('' if np.isnan(t) else str(t0 + t + rng.normal(0, std)))
        data['b'].append(str((b + rng.normal(0, std_b)) % 360))
    config = {**config, 'data': data}
    path = Path(config['model_file'])
    path = path.with_suffix('.toml') if path.suffix == '.model' else Path(f'{path}.toml')
    with open(path, 'w') as f:
        toml.dump(config, f)
    return config


# ---------------------------------------------------------------------------------------------------------------------
# Location
# ---------------------------------------------------------------------------------------------------------------------

def _misfit(config, t_std, b_std, use_p, use_s, use_b, i_std=None, celerity=None):
    '''
    Everything needed to score the grid. With Gaussian errors, the misfit at origin time t0 is
        misfit + weight * (t0 - best_t0)**2
    so the origin time never has to be searched.

    Returns misfit and best_t0 (s after t_ref), each [N_lat, N_lon, N_d], weight (1/s^2, zero if no times are used), t_ref
    '''
    lons, lats, z = _axes(config)
    n = len(config['stations']['stla'])
    dist, baz = _distances_backazimuths(*np.meshgrid(lons, lats), config['stations']['stlo'], config['stations']['stla'])
    t_std, b_std = _per_station(config, 'uncertainty', 't_std', t_std, 0.2), _per_station(config, 'uncertainty', 'b_std', b_std, 5)
    i_std, celerity = _per_station(config, 'uncertainty', 'i_std', i_std, None), _per_station(config, 'data', 'celerity', celerity, 0.3)

    used = [(name, _measured(config, name)) for name, use in (('t_p', use_p), ('t_s', use_s)) if use]
    used = [(name, values) for name, values in used if any(v is not None for v in values)]
    pred = dict(zip(('t_p', 't_s'), load_model_file(config))) if used else {}
    times = [(t, pred[name][i], t_std[i], f'{name} at station {i + 1}') for name, values in used for i, t in enumerate(values) if t is not None]
    if np.isfinite(i_std).any():
        times += [(t, np.repeat((dist[i] / celerity[i])[:, :, None], len(z), axis=2), i_std[i], f't_i at station {i + 1}')
                  for i, t in enumerate(_measured(config, 't_i')) if t is not None]
    bazs = [(b, baz[i], b_std[i], f'b at station {i + 1}') for i, b in enumerate(_measured(config, 'b')) if use_b and b is not None]
    if not times and not bazs:
        raise ValueError('No measurements to use: check [data] in the configuration, and use_p, use_s and use_b '
                         '(infrasound times also need i_std)')

    for _, pred_i, std, name in times + bazs:
        if np.isnan(std):
            raise ValueError(f'No uncertainty is given for {name}')
        if name.startswith('t_i') and np.isnan(pred_i).all():
            raise ValueError(f'No celerity is given for {name}')
    shape = (len(lats), len(lons), len(z))
    misfit, best_t0, weight, t_ref = np.zeros(shape), np.zeros(shape), 0.0, None
    if times:
        t_ref = times[0][0]
        for t, pred, std, name in times:
            if np.isnan(pred).any():
                raise ValueError(f'No arrival is predicted for {name} from part of the grid. Remove the measurement, or change the phases '
                                 'in make_model_file')
            best_t0 += (t - t_ref - pred) / std ** 2                # the origin time that each arrival asks for
            weight += 1 / std ** 2
        best_t0 /= weight
        for t, pred, std, _ in times:
            misfit += ((t - t_ref - pred - best_t0) / std) ** 2
    for b, pred, std, _ in bazs:
        misfit += (((b - pred + 180) % 360 - 180)[:, :, None] / std) ** 2
    return misfit, best_t0, weight, t_ref


def _weights(x):
    '''Integration weights (trapezoidal rule); 1 for a single value'''
    return np.ones(1) if len(x) == 1 else np.gradient(x) * np.r_[0.5, np.ones(len(x) - 2), 0.5]


def _credibility(density, weight):
    '''For each cell, the probability contained in all cells that are at least as probable'''
    order = np.argsort(density, axis=None)[::-1]
    mass = (density * weight).ravel()[order]
    out = np.empty(density.size)
    out[order] = np.cumsum(mass) / mass.sum()
    return out.reshape(density.shape)


def _time_text(t, places):
    t = UTCDateTime(round(t.timestamp, places))
    return t.strftime('%Y-%m-%d %H:%M:%S') + (f'.{t.microsecond:06d}'[:places + 1] if places else '')


class Location:
    '''
    The result of pgs.locate

    lats, lons, depths: the grid
    pdf: probability density [N_lat, N_lon, N_d], integrated over origin time
    latitude, longitude, depth, origin_time: the most probable source (depth and origin_time are None if not resolved)
    '''

    def __init__(self, config, misfit, best_t0, weight, t_ref):
        self.config, self._t0, self._weight, self._t_ref = config, best_t0, weight, t_ref
        self.lons, self.lats, self.depths = _axes(config)
        self._w = _weights(self.lats)[:, None, None] * np.cos(np.radians(self.lats))[:, None, None] * _weights(self.lons)[None, :, None] * _weights(self.depths)
        pdf = np.exp(-0.5 * (misfit - misfit.min()))
        self.pdf = pdf / (pdf * self._w).sum()
        i, j, k = np.unravel_index(misfit.argmin(), misfit.shape)
        self.latitude, self.longitude, self.best_misfit = float(self.lats[i]), float(self.lons[j]), float(misfit.min())
        self.depth = float(self.depths[k]) if len(self.depths) == 1 or np.ptp(misfit[i, j]) > 1e-6 else None
        self.origin_time = t_ref + float(best_t0[i, j, k]) if weight else None
        edges = [name for name, a, axis in (('latitude', i, self.lats), ('longitude', j, self.lons)) if a in (0, len(axis) - 1)]
        if edges:
            warnings.warn(f'The most probable source is on the edge of the grid in {" and ".join(edges)}: consider larger bounds')

    def marginal(self, *axes):
        '''Probability density of one or two of 'lat', 'lon' and 'depth', integrated over the rest, e.g. marginal('lat', 'lon')'''
        names = ['lat', 'lon', 'depth']
        drop = tuple(i for i, n in enumerate(names) if n not in axes)
        keep = [_weights(a) * (np.cos(np.radians(a)) if n == 'lat' else 1) for n, a in zip(names, (self.lats, self.lons, self.depths)) if n in axes]
        out = (self.pdf * self._w).sum(axis=drop)
        out = out / (keep[0] if len(keep) == 1 else keep[0][:, None] * keep[1])
        order = [n for n in names if n in axes]
        return out.T if list(axes) != order else out

    def interval(self, axis, cred=0.9):
        '''Interval of 'lat', 'lon' or 'depth' that leaves out equal probability on each side'''
        values = dict(lat=self.lats, lon=self.lons, depth=self.depths)[axis]
        return _interval(values, self.marginal(axis), cred)

    def area(self, cred=0.9):
        '''Area (km2) of the region that holds the probability cred'''
        p = self.marginal('lat', 'lon')
        w = (_weights(self.lats) * np.cos(np.radians(self.lats)))[:, None] * _weights(self.lons)
        return float(w[_credibility(p, w) <= cred].sum() * (np.pi * GEOD.a / 180000) ** 2)

    def origin_time_pdf(self, n=401):
        '''Times (s after origin_time) and the probability density of the origin time, integrated over location'''
        if not self._weight:
            raise ValueError('The origin time is not resolved without arrival times')
        mass, t0 = (self.pdf * self._w).ravel(), self._t0.ravel() - (self.origin_time - self._t_ref)
        std = self._weight ** -0.5                                  # at any one location
        keep = mass > mass.max() * 1e-8
        t = np.linspace(t0[keep].min() - 4 * std, t0[keep].max() + 4 * std, n)
        fine = np.linspace(t[0], t[-1], max(n, int(10 * (t[-1] - t[0]) / std)))
        hist = np.histogram(t0, bins=np.r_[fine, 2 * fine[-1] - fine[-2]] - (fine[1] - fine[0]) / 2, weights=mass)[0]
        pdf = np.interp(t, fine, gaussian_filter(hist, std / (fine[1] - fine[0]), mode='constant'))
        mean, sd = (mass * t0).sum(), np.sqrt((mass * (t0 - (mass * t0).sum()) ** 2).sum() + std ** 2)
        show = np.abs(t - mean) <= 5 * sd
        return t[show], pdf[show] / (pdf * _weights(t)).sum()

    def summary(self, cred=0.9):
        '''Text describing the location and its uncertainty'''
        pc, lines = f'{100 * cred:g}%', ['Most probable source, and the range that holds ' + f'{100 * cred:g}% of the probability:']
        lines.append('  latitude     %.4f   (%.4f to %.4f)' % (self.latitude, *self.interval('lat', cred)))
        lines.append('  longitude    %.4f   (%.4f to %.4f)' % (self.longitude, *self.interval('lon', cred)))
        if len(self.depths) == 1:
            lines.append(f'  depth        {self.depth:.1f} km (fixed)')
        elif self.depth is None:
            lines.append('  depth        not resolved')
        else:
            lines.append('  depth        %.1f km   (%.1f to %.1f)' % (self.depth, *self.interval('depth', cred)))
        if self.origin_time is None:
            lines.append('  origin time  not resolved (no arrival times used)')
        else:
            t, p = self.origin_time_pdf()
            a, b = _interval(t, p, cred)
            places = max(0, min(3, int(np.ceil(1 - np.log10(b - a)))))
            lines.append(f'  origin time  {_time_text(self.origin_time, places)}   ({a:+.{places}f} to {b:+.{places}f} s)')
        area = self.area(cred)
        area = round(area, 2 - int(np.floor(np.log10(area))))       # three figures
        return '\n'.join(lines + [f'  {pc} region   {area:,.{0 if area >= 100 else 1 if area >= 10 else 2}f} km2'])

    __str__ = __repr__ = summary

    def plot(self, cred=0.9, true=None, show=True, **options):
        '''
        Draws the epicentre, depth sections if there is more than one depth, and the origin time. true is an optional
        (latitude, longitude, depth) to mark. Other options are those of plot_marginal_distributions.
        With show=False, returns the figure instead of showing it, for example to save it.
        '''
        if true is not None:
            options.update(plot_true=True, evla=true[0], evlo=true[1], evdp=true[2] if len(true) > 2 else None)
        sections = None if len(self.depths) == 1 else (self.marginal('depth', 'lon'), self.marginal('lat', 'depth'))
        time = self.origin_time_pdf() if self._weight else None
        label = f'origin time (s after {_time_text(self.origin_time, 2)})' if self._weight else ''
        fig = _plot_marginals(self.config, self.marginal('lat', 'lon'), sections, time, label, cred=cred, **options)
        if not show:
            return fig
        plt.show()


def _interval(x, pdf, cred):
    if len(x) == 1:
        return float(x[0]), float(x[0])
    c = np.r_[0, np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(x))]
    return tuple(float(v) for v in np.interp([0.5 - cred / 2, 0.5 + cred / 2], c / c[-1], x))


def locate(config, t_std=None, b_std=None, use_p=True, use_s=True, use_b=True, i_std=None, celerity=None):
    '''
    Locates an event and returns a Location, which can be printed and plotted

    config is a TOML file name or a dictionary. A [time-grid] is not needed and is ignored: the origin time is
    integrated exactly, with no limits on it.
    t_std, b_std and i_std are the standard deviations of P and S times (s), backazimuths (degrees) and infrasound times (s): one
    number, or a list with one for each station. If not given here, they are read from [uncertainty] in the configuration, and
    otherwise t_std is 0.2 and b_std is 5. Infrasound times (t_i) are only used if i_std is given in one place or the other.
    celerity is the infrasound celerity (km/s), one number or a list. If not given here, it is read from [data], and otherwise is 0.3
    use_p, use_s and use_b say which measurements to use, where there are any
    '''
    config = load_config(config)
    return Location(config, *_misfit(config, t_std, b_std, use_p, use_s, use_b, i_std, celerity))


def do_location(config, t_std=None, b_std=None, use_p=True, use_s=True, use_b=False, threads_per_worker=None, n_workers=None,
                i_std=None, celerity=None):
    '''
    Computes the likelihood at every origin time of the [time-grid] and every grid node. locate is faster and simpler
    unless this array is needed. The parameters are those of locate.

    Output:
    likl is a 4D matrix with dimensions [N_origin times, N_lat, N_lon, N_d], scaled so that its largest value is 1

    (threads_per_worker and n_workers are no longer used)
    '''
    config = load_config(config)
    misfit, best_t0, weight, t_ref = _misfit(config, t_std, b_std, use_p, use_s, use_b, i_std, celerity)
    t0s = _origin_times(config)
    t0 = np.zeros(len(t0s)) if t_ref is None else (t0s - date2num(t_ref.datetime)) * 86400
    likl = misfit + weight * (t0[:, None, None, None] - best_t0) ** 2
    likl -= likl.min()
    likl *= -0.5
    return np.exp(likl, out=likl)


def fix_event_to_gridnode(evla, evlo, evdp, evt0, t0s, config):
    '''
    Returns the nearest grid node solution for a synthetic event

    (Useful for testing synthetic simulations)
    '''
    lons, lats, z = _axes(load_config(config))
    return tuple(a[np.argmin(np.abs(a - v))] for a, v in ((lats, evla), (lons, evlo), (z, evdp), (np.asarray(t0s), evt0)))


def print_maximum_likelihood_solution(config, likl, is_celerity=0.3):
    '''
    Prints the maximum likelihood solution

    If only infrasound backazimuths are used, but infrasound arrival times (t_i) are provided in config then the origin time is
    estimated using the maximum likelihood location, infrasound arrival times, and a fixed infrasound celerity of is_celerity.
    '''
    config = load_config(config)
    lons, lats, z = _axes(config)
    k_, i_, j_, l_ = np.unravel_index(likl.argmax(), likl.shape)
    print('Optimal event hypothesis:')
    print('latitude =', lats[i_])
    print('longitude =', lons[j_])
    if len(z) > 1 and np.ptp(likl[k_, i_, j_, :]) < 1e-9 * likl.max():
        print('Depth not resolved')
    else:
        print('Depth =', z[l_])
    if likl.shape[0] == 1 or np.ptp(likl[:, i_, j_, l_]) >= 1e-9 * likl.max():
        print('Time =', num2date(_origin_times(config)[k_]))
        return
    dist, _ = _distances_backazimuths(np.array([[lons[j_]]]), np.array([[lats[i_]]]), config['stations']['stlo'], config['stations']['stla'])
    otimes = [(t - d / is_celerity).timestamp for t, d in zip(_measured(config, 't_i'), dist.ravel()) if t is not None]
    print(f'Time (est. from infrasound) = {UTCDateTime(np.mean(otimes))}' if otimes else 'Time not resolved')


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------

def _marginalize(config, likl):
    '''Probability densities [lat, lon], [depth, lon] and [lat, depth] from a 4D likelihood'''
    lons, lats, z = _axes(config)
    w_lon, w_lat, w_z = _weights(lons), _weights(lats), _weights(z)
    p = np.tensordot(_weights(_origin_times(config)), likl, axes=1)
    p = p / np.einsum('ijk,i,j,k', p, w_lat, w_lon, w_z)
    return p @ w_z, np.einsum('ijk,i->kj', p, w_lat), np.einsum('ijk,j->ik', p, w_lon)


def contour_threshold(marg_p, lons, lats, cred=0.95, n_trials=None):
    '''
    Computes the value of the marginal distribution marg_p [N_lats, N_lons] on the edge of the region that holds the
    probability cred (n_trials is no longer used)
    '''
    c = _credibility(marg_p, _weights(np.asarray(lats))[:, None] * _weights(np.asarray(lons)))
    return marg_p[c <= cred].min() if (c <= cred).any() else 0.999 * marg_p.max()


def _shade(ax, x, y, p, cmap, cred, plot_credibility=True, smoothing=None, **kw):
    if smoothing:
        p = gaussian_filter(p, smoothing)
    ax.pcolormesh(x, y, p, cmap=plt.get_cmap(cmap), shading='nearest', **kw)
    if plot_credibility and np.ptp(p) > 0:
        ax.contour(x, y, p, [contour_threshold(p, x, y, cred=cred)], colors=['k'], **kw)
    return p


def _cross(ax, x, y, style):
    for v, line in ((x, ax.axvline), (y, ax.axhline)):
        if v is not None:
            line(v, color=style[0], ls='--', lw=1)


def _map(ax, config, p, cmap='hot_r', scale_bar_length=5, scale_bar_position=(0.85, 0.05), override_extent=None, plot_maxlikl=False,
         plot_baz=True, plot_true=False, evla=None, evlo=None, plot_credibility=True, cred=0.95, smoothing=None,
         plot_is_stations=True, plot_s_stations=True, shp_file=None, baz=None):
    '''Draws the distribution p [lat, lon] with stations, coast, borders and scale. Returns p as drawn (smoothed).'''
    pc = ccrs.PlateCarree()
    lons, lats, _ = _axes(config)
    ax.set_extent(override_extent or config['grid']['bounds'][:4], crs=pc)
    if shp_file is not None:
        ax.add_geometries(shapereader.Reader(shp_file).geometries(), pc, facecolor='lightgray', alpha=0.3, edgecolor='black')
    else:
        wide = np.ptp((override_extent or config['grid']['bounds'])[:2]) > 5
        ax.coastlines(resolution='50m' if wide else '10m', linewidth=0.7 if wide else 1)
    ax.add_feature(cfeature.NaturalEarthFeature(category='cultural', name='admin_0_boundary_lines_land', scale='10m',
                                                facecolor='none', edgecolor='grey', linewidth=1))
    p = _shade(ax, lons, lats, p, cmap, cred, plot_credibility, smoothing, transform=pc)
    for lo, la, b in zip(config['stations']['stlo'], config['stations']['stla'], _measured(config, 'b') if baz is None else baz):
        if plot_is_stations if b is not None else plot_s_stations:
            ax.plot(lo, la, marker='^', color='k' if b is None else 'w', mec='k', mew=1, transform=pc, zorder=5)
        if plot_baz and b is not None:
            far = _distances_backazimuths(*np.meshgrid(lons[[0, -1]], lats[[0, -1]]), [lo], [la])[0].max()       # to cross the grid
            n = 500
            x, y, _ = GEOD.fwd(np.full(n, lo), np.full(n, la), np.full(n, b), np.linspace(0, far * 1000, n))
            ax.plot(x, y, linewidth=0.4, color='r', transform=pc)
    if plot_true:
        _cross(ax, evlo, evla, 'b')
    if plot_maxlikl:
        i, j = np.unravel_index(p.argmax(), p.shape)
        _cross(ax, lons[j], lats[i], 'r')
    ax.set_extent(override_extent or config['grid']['bounds'][:4], crs=pc)
    scale_bar(ax, scale_bar_length, location=scale_bar_position)
    gl = ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)
    gl.right_labels = gl.bottom_labels = False
    gl.xlocator = MaxNLocator(5, steps=[1, 2, 5, 10])
    return p


def _plot_marginals(config, epicentre, sections=None, time=None, time_label='', cred=0.95, do_smoothing=False, smoothing_width=1,
                    evdp=None, cmap='hot_r', **options):
    '''Map, with depth sections [depth, lon] and [lat, depth] lined up with it if given, and the origin time if given'''
    smoothing = smoothing_width if do_smoothing else None
    lons, lats, z = _axes(config)
    fig = plt.figure(figsize=(8, 8 if sections else 7))
    ax = fig.add_axes([0.1, 0.38 if sections else 0.25, 0.62 if sections else 0.82, 0.54 if sections else 0.68], projection=ccrs.PlateCarree())
    options.setdefault('scale_bar_length', None)
    _map(ax, config, epicentre, cmap=cmap, cred=cred, smoothing=smoothing, **options)
    fig.canvas.draw()                                               # the map takes its final shape here
    box, extent = ax.get_position(), options.get('override_extent') or config['grid']['bounds'][:4]
    low = box.y0
    if sections:
        below, right = fig.add_axes([box.x0, box.y0 - 0.17, box.width, 0.15]), fig.add_axes([box.x1 + 0.02, box.y0, 0.2, box.height])
        low = box.y0 - 0.17
        shade = dict(cmap=cmap, cred=cred, smoothing=smoothing, plot_credibility=options.get('plot_credibility', True))
        _shade(below, lons, z, sections[0], **shade)
        _shade(right, z, lats, sections[1], **shade)
        below.set(xlim=extent[:2], ylim=(z[-1], z[0]), ylabel='depth (km)', xticklabels=[])
        right.set(ylim=extent[2:], xlim=(z[0], z[-1]), xlabel='depth (km)', yticklabels=[])
        if options.get('plot_true'):
            _cross(below, options.get('evlo'), evdp, 'b')
            _cross(right, evdp, options.get('evla'), 'b')
    if time is not None:
        ax_t = fig.add_axes([box.x0, low - 0.14, box.width, 0.09])
        ax_t.fill_between(*time, color='0.85')
        ax_t.plot(*time, 'k', lw=1)
        ax_t.set(yticks=[], ylim=(0, None), xlim=(time[0][0], time[0][-1]), xlabel=time_label)
        ax_t.spines[['top', 'left', 'right']].set_visible(False)
    return fig


def plot_marginal_distributions(config, likl, aspect1=None, aspect2=None, **options):
    '''
    Plots the marginal distributions over epicentre and depth, given the output of do_location

    Options: cmap, scale_bar_length (km), scale_bar_position, override_extent [lon0, lon1, lat0, lat1], plot_maxlikl, plot_baz,
    plot_true with evla, evlo and evdp, plot_credibility, cred, do_smoothing, smoothing_width, shp_file, plot_is_stations,
    plot_s_stations

    The panels line up by themselves: aspect1 and aspect2 are no longer used.
    '''
    config = load_config(config)
    epicentre, depth_lon, lat_depth = _marginalize(config, likl)
    _plot_marginals(config, epicentre, (depth_lon, lat_depth) if config['grid']['N_d'] > 1 else None, **options)


def plot_marginal_distribution2D_Depth(config, likl, cmap='hot_r', cred=0.95, do_smoothing=False, smoothing_width=1, plot_credibility=True,
                                       plot_true=False, evlo=None, evdp=None, **unused):
    '''
    Plots the marginal distribution over longitude and depth, integrating over origin time and latitude. Returns it as
    [N_lon, N_d].
    '''
    config = load_config(config)
    lons, _, z = _axes(config)
    if len(z) == 1:
        raise ValueError('The grid has a single depth')
    fig, ax = plt.subplots()
    p = _shade(ax, lons, z, _marginalize(config, likl)[1], cmap, cred, plot_credibility, smoothing_width if do_smoothing else None)
    if plot_true:
        _cross(ax, evlo, evdp, 'b')
    ax.set(xlabel='longitude', ylabel='depth (km)', ylim=(z[-1], z[0]))
    return p.T


def plot_marginal_distribution2D(config, likl, aspect1=None, aspect2=None, evdp=None, do_smoothing=False, smoothing_width=1, **options):
    '''
    Plots the 2D marginal posterior distribution over location by integrating over origin time and depth, and returns it as
    [N_lat, N_lon]. Options are those of plot_marginal_distributions.
    '''
    config = load_config(config)
    plt.figure(figsize=(8, 6))
    return _map(plt.axes(projection=ccrs.PlateCarree()), config, _marginalize(config, likl)[0],
                smoothing=smoothing_width if do_smoothing else None, **options)


def plot_likelihood_function(config, likl, plot_true=False, plot_maxlikl=True, evla=None, evlo=None, evdp=None, evt0=None,
                             aspect0=None, aspect1=None, aspect2=None, cmap='bone_r', scale_bar_length=5, scale_bar_position=(0.85, 0.05),
                             override_extent=None, baz=None, plot_times=False, plot_depth_slices=False):
    '''
    Plots slices of the 4D likelihood function through its maximum, and optionally (if plot_true=True) the true or known location

    Use override_extent to define a custom lat/lon boundary: override_extent = [lon0,lon1,lat0,lat1]

    The panels line up by themselves: aspect0, aspect1 and aspect2 are no longer used.
    '''
    config = load_config(config)
    lons, lats, z = _axes(config)
    t0s = _origin_times(config)
    k, i, j, m = np.unravel_index(likl.argmax(), likl.shape)
    best = UTCDateTime(num2date(t0s[k]))
    sections = (likl[k, i, :, :].T, likl[k, :, j, :]) if plot_depth_slices and len(z) > 1 else None
    time = ((t0s - t0s[k]) * 86400, likl[:, i, j, m]) if plot_times and len(t0s) > 1 else None
    fig = _plot_marginals(config, likl[k, :, :, m], sections, time, f'origin time (s after {best})', plot_credibility=False, cmap=cmap,
                          scale_bar_length=scale_bar_length, scale_bar_position=scale_bar_position, override_extent=override_extent,
                          plot_baz=baz is not None, baz=baz, plot_true=plot_true, evla=evla, evlo=evlo, evdp=evdp, plot_maxlikl=plot_maxlikl)
    if time is not None and plot_true and evt0 is not None:
        fig.axes[-1].axvline((evt0 - t0s[k]) * 86400, color='b', ls='--')


def scale_bar(ax, length=None, location=(0.5, 0.05), linewidth=3):
    """
    ax is the axes to draw the scalebar on.
    length is the length of the scalebar in km.
    location is center of the scalebar in axis coordinates.
    (ie. 0.5 is the middle of the plot)
    linewidth is the thickness of the scalebar.
    """
    #Get the limits of the axis in lat long
    llx0, llx1, lly0, lly1 = ax.get_extent(ccrs.PlateCarree())
    #Make tmc centred on the scale bar, so that the bar is level
    sbllx = llx0 + (llx1 - llx0) * location[0]
    sblly = lly0 + (lly1 - lly0) * location[1]
    tmc = ccrs.TransverseMercator(sbllx, sblly)
    #Get the extent of the plotted area in coordinates in metres
    x0, x1, y0, y1 = ax.get_extent(tmc)
    #Turn the specified scalebar location into coordinates in metres
    sbx, sby = 0, 0

    #Calculate a scale bar length if none has been given
    #(Theres probably a more pythonic way of rounding the number but this works)
    if not length:
        length = (x1 - x0) / 5000 #in km
        ndim = int(np.floor(np.log10(length))) #number of digits in number
        length = round(length, -ndim) #round to 1sf
        #Returns numbers starting with the list
        def scale_number(x):
            if str(x)[0] in ['1', '2', '5']: return int(x)
            else: return scale_number(x - 10 ** ndim)
        length = scale_number(length)

    #Generate the x coordinate for the ends of the scalebar
    bar_xs = [sbx - length * 500, sbx + length * 500]
    #Plot the scalebar
    ax.plot(bar_xs, [sby, sby], transform=tmc, color='k', linewidth=linewidth)
    #Plot the scalebar label
    ax.text(sbx, sby, str(length) + ' km', transform=tmc,
            horizontalalignment='center', verticalalignment='bottom')
