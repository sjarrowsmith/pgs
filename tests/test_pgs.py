'''Tests of pgs. Run with "pytest", or with "python tests/test_pgs.py" from the main folder (about 30 s).'''
import copy
import pickle
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime
from obspy.taup import TauPyModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pgs

FOLDER = Path(tempfile.mkdtemp())
T0 = UTCDateTime('2016-01-01T12:00:00')
TRUE = dict(evla=36.635, evlo=-97.71, evdp=2.)                      # on a grid node
CONFIG = dict(model_file=str(FOLDER / 'synth.model'), earth_model='ak135',
              grid=dict(bounds=[-97.78, -97.57, 36.57, 36.66, 0., 10.], N_lon=22, N_lat=19, N_d=11),
              stations=dict(stnm=['STN1', 'STN2', 'STN3'], stla=[36.6153, 36.617, 36.581], stlo=[-97.733, -97.601, -97.662]))
CONFIG['time-grid'] = dict(t_start='2016/01/01 11:59:58.5', t_end='2016/01/01 12:00:01.5', N_t=121)
EVENT = pgs.compute_predictions(CONFIG, evt0=T0, **TRUE)


def raises(error, text, f, *args, **kw):
    try:
        f(*args, **kw)
    except error as e:
        assert text in str(e), e
    else:
        raise AssertionError(f'{error.__name__} expected')


def test_interpolation_is_exact_for_straight_rays():
    '''The original code was wrong by up to del_dist / velocity wherever the nearest node lay beyond the distance'''
    nodes, d = np.arange(0, 101, 5.), np.linspace(0, 100, 997)
    for depth in (0, 2, 10):
        t = np.sqrt(nodes ** 2 + depth ** 2)[:, None] / 6
        assert np.abs(pgs.interpolate_times(d, nodes, t)[:, 0] - np.sqrt(d ** 2 + depth ** 2) / 6).max() < 1e-9


def test_travel_times_match_taup():
    config = copy.deepcopy(CONFIG)
    config['model_file'] = str(FOLDER / 'far.model')
    config['grid'].update(N_lon=6, N_lat=5, N_d=3)
    config['stations'] = dict(stla=[36.6153, 35.2, 38.9], stlo=[-97.733, -97.0, -97.5])           # within, 160 and 250 km away
    t_p, t_s, b = pgs.load_model_file(config)
    lons, lats, z = pgs._axes(config)
    model = TauPyModel('ak135')
    for s, i, j, k in np.ndindex(3, 5, 6, 3):
        _, back, d = pgs.GEOD.inv(lons[j], lats[i], config['stations']['stlo'][s], config['stations']['stla'][s])
        for pred, phases in ((t_p, ['P', 'p']), (t_s, ['S', 's'])):
            assert abs(pred[s, i, j, k] - model.get_travel_times(z[k], d / 1000 / pgs.KM_PER_DEG, phases)[0].time) < 0.01
        assert abs(b[s, i, j] - back % 360) < 1e-9


def test_finds_the_source():
    event = pgs.locate(EVENT, t_std=0.1, b_std=5)
    assert abs(event.latitude - TRUE['evla']) < 0.005 and abs(event.longitude - TRUE['evlo']) < 0.01 and abs(event.depth - 2) < 1.01
    assert abs(event.origin_time - T0) < 0.1
    for axis, v in (('lat', TRUE['evla']), ('lon', TRUE['evlo']), ('depth', 2.)):
        a, b = event.interval(axis)
        assert a < v < b
    assert 'origin time' in str(event)


def test_locate_agrees_with_origin_time_search():
    event = pgs.locate(EVENT, t_std=0.2, b_std=13)
    likl = pgs.do_location(EVENT, t_std=0.2, b_std=13, use_b=True)
    a, b = event.marginal('lat', 'lon'), pgs._marginalize(EVENT, likl)[0]
    assert np.abs(a / a.max() - b / b.max()).max() < 1e-3
    t, p = event.origin_time_pdf()
    t0s = (pgs._origin_times(EVENT) - pgs.date2num(event.origin_time.datetime)) * 86400
    w = np.einsum('tijk,i,j,k->t', likl, *(pgs._weights(x) for x in (event.lats, event.lons, event.depths)))
    assert np.abs(np.interp(t0s, t, p, left=0, right=0) / p.max() - w / w.max()).max() < 0.02


def test_matches_direct_evaluation():
    likl = pgs.do_location(EVENT, t_std=0.2, b_std=5, use_b=True)
    t_p, t_s, b = pgs.load_model_file(EVENT)
    t0s = pgs._origin_times(EVENT)

    def log_likelihood(t, i, j, k):
        out = 0
        for s in range(3):
            for name, pred in (('t_p', t_p), ('t_s', t_s)):
                out -= 0.5 * (((pgs.date2num(UTCDateTime(EVENT['data'][name][s]).datetime) - t0s[t]) * 86400 - pred[s, i, j, k]) / 0.2) ** 2
            out -= 0.5 * (((float(EVENT['data']['b'][s]) - b[s, i, j] + 180) % 360 - 180) / 5) ** 2
        return out
    best = np.unravel_index(likl.argmax(), likl.shape)
    for node in ((60, 9, 11, 3), (50, 14, 8, 1), (62, 12, 5, 6)):
        assert abs(np.log(likl[node]) - (log_likelihood(*node) - log_likelihood(*best))) < 1e-3


def test_backazimuth_only():
    event = pgs.locate(EVENT, use_p=False, use_s=False)
    assert event.origin_time is None and event.depth is None and 'not resolved' in str(event)


def test_backazimuth_of_zero_is_a_measurement():
    event = copy.deepcopy(EVENT)
    event['data'] = dict(b=['0', '', ''])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')                             # one direction: the best point may be on the edge
        found = pgs.locate(event, b_std=2)
    assert abs(found.longitude + 97.733) < 0.01


def test_uncertainty_for_each_station():
    same = pgs.locate(EVENT, t_std=[0.2] * 3, b_std=[5] * 3)
    assert np.allclose(same.pdf, pgs.locate(EVENT, t_std=0.2, b_std=5).pdf)
    assert pgs.locate(EVENT, t_std=[0.2, 0.2, 5], use_b=False).area() > 1.5 * pgs.locate(EVENT, use_b=False).area()


def test_large_misfits_do_not_underflow():
    event = copy.deepcopy(EVENT)
    event['data']['t_p'] = [str(UTCDateTime(t) + 5 * (i % 2)) for i, t in enumerate(event['data']['t_p'])]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        found = pgs.locate(event, t_std=0.02)                       # here the product of the Gaussians is 0 everywhere
    assert np.isfinite(found.pdf).all() and found.best_misfit > 2000


def test_old_model_file_is_replaced():
    config = copy.deepcopy(EVENT)
    config['model_file'] = str(FOLDER / 'old.model')
    with open(config['model_file'], 'wb') as f:
        pickle.dump([np.zeros(3)] * 3, f)
    config['grid'].update(N_lon=5, N_lat=4, N_d=2)
    assert pgs.load_model_file(config)[0].shape == (3, 4, 5, 2)
    config['grid']['N_lon'] = 6                                     # and so is one for another grid
    assert pgs.load_model_file(config)[0].shape == (3, 4, 6, 2)


def test_configuration_errors_are_explained():
    for change, text in ((lambda c: c.pop('grid'), '"grid" is missing'), (lambda c: c['stations']['stla'].pop(), 'different lengths'),
                         (lambda c: c['grid'].update(bounds=[36., 37., -98., -97., 0., 1.]), 'beyond 90'), (lambda c: c['data']['b'].pop(), '2 values for 3')):
        config = copy.deepcopy(EVENT)
        change(config)
        raises(ValueError, text, pgs.locate, config)
    raises(ValueError, 'not found', pgs.load_model_file, {**EVENT, 'earth_model': 'nonsense', 'model_file': str(FOLDER / 'x.model')})
    raises(ValueError, 'No measurements', pgs.locate, {**EVENT, 'data': {}})
    raises(FileNotFoundError, 'nothing.toml', pgs.locate, 'nothing.toml')


def test_infrasound_times():
    config = copy.deepcopy(CONFIG)
    del config['earth_model'], config['model_file']                 # not needed
    config['grid'].update(bounds=[-99., -96., 35., 38., 0., 0.], N_lon=61, N_lat=61, N_d=1)
    config['stations'] = dict(stla=[39., 35.5, 33.], stlo=[-96., -92., -99.])
    celerity = [0.30, 0.28, 0.31]
    d = pgs.GEOD.inv([-97.5] * 3, [36.5] * 3, config['stations']['stlo'], config['stations']['stla'])[2]
    config['data'] = dict(t_i=[str(T0 + x / 1000 / c) for x, c in zip(d, celerity)], celerity=celerity)
    event = pgs.locate(config, i_std=10)
    assert abs(event.latitude - 36.5) < 1e-6 and abs(event.longitude + 97.5) < 1e-6 and abs(event.origin_time - T0) < 0.01
    assert pgs.locate(config, i_std=20).area() > 2 * event.area()
    raises(ValueError, 'i_std', pgs.locate, config)


def test_examples():
    for name, true, moves in (('antares', (37.83, -75.49, 0), 10), ('seismic', (36.635, -97.714, 4.), 2), ('seismoacoustic', (40., -110., 0.), 10)):
        config = pgs.load_config(Path(__file__).resolve().parent.parent / 'examples' / f'{name}.toml')
        if 'model_file' in config:
            config['model_file'] = str(FOLDER / config['model_file'])
        event = pgs.locate(config)
        assert pgs.GEOD.inv(event.longitude, event.latitude, true[1], true[0])[2] / 1000 < moves
        for axis, v in zip(('lat', 'lon', 'depth'), true):
            a, b = event.interval(axis, 0.99)
            assert a <= v <= b, (name, axis, a, v, b)


def test_uncertainty_in_the_configuration():
    event = {**EVENT, 'uncertainty': dict(t_std=0.1, b_std=[3, 3, 3])}
    assert np.allclose(pgs.locate(event).pdf, pgs.locate(EVENT, t_std=0.1, b_std=3).pdf)
    assert np.allclose(pgs.locate(event, t_std=0.3).pdf, pgs.locate(EVENT, t_std=0.3, b_std=3).pdf)
    raises(ValueError, 'No uncertainty is given for b at station 2', pgs.locate, EVENT, b_std=[5, '', 5])
    raises(ValueError, 'larger than zero', pgs.locate, EVENT, t_std=0)
    raises(ValueError, '2 values for 3', pgs.locate, EVENT, t_std=[1, 1])


def test_figures():
    event = pgs.locate(EVENT, b_std=13)
    event.plot(true=(TRUE['evla'], TRUE['evlo'], 2.), show=False).savefig(FOLDER / 'locate.png')
    likl = pgs.do_location(EVENT, b_std=13, use_b=True)
    pgs.plot_marginal_distributions(EVENT, likl, aspect1=105, aspect2=0.005, plot_maxlikl=True, scale_bar_length=1, cred=0.9,
                                    do_smoothing=True, smoothing_width=0.5)
    plt.savefig(FOLDER / 'marginals.png')
    assert pgs.plot_marginal_distribution2D(EVENT, likl, scale_bar_length=1).shape == (19, 22)
    assert pgs.plot_marginal_distribution2D_Depth(EVENT, likl).shape == (22, 11)
    pgs.plot_likelihood_function(EVENT, likl, plot_times=True, plot_depth_slices=True, scale_bar_length=1)
    plt.savefig(FOLDER / 'likelihood.png')
    pgs.print_maximum_likelihood_solution(EVENT, likl)
    surface = copy.deepcopy(EVENT)
    surface['model_file'] = str(FOLDER / 'surface.model')
    surface['grid'].update(bounds=[-97.78, -97.57, 36.57, 36.66, 0., 0.], N_d=1)
    pgs.locate(surface).plot(show=False).savefig(FOLDER / 'surface.png')
    plt.close('all')


if __name__ == '__main__':
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            try:
                test()
                print('passed', name)
            except Exception:
                failed += 1
                print('FAILED', name)
                traceback.print_exc()
    print('figures in', FOLDER)
    sys.exit(failed > 0)
