import typing as t

import numpy
import pytest
from numpy.testing import assert_array_equal

from phaser.execute import execute_engine, initialize_reconstruction
from phaser.hooks import RawData
from phaser.plan import ReconsPlan
from phaser.state import ScanState
from phaser.utils.num import Sampling, get_backend_module

from .utils import make_recons_state, with_backends

SCAN_SHAPE = (8, 8)
DET_SHAPE = (32, 32)


def load_random(args, props) -> RawData:
    rng = numpy.random.default_rng(0x9E3D)

    return {
        'patterns': rng.random((*SCAN_SHAPE, *DET_SHAPE), dtype=numpy.float32) + 1e-3,
        'mask': numpy.ones(DET_SHAPE, dtype=numpy.float32),
        'sampling': Sampling(DET_SHAPE, sampling=(1.0, 1.0)),
        'wavelength': 0.0251,
        'scan_hook': {'type': 'raster', 'shape': SCAN_SHAPE, 'step_size': (0.6, 0.6)},
        'probe_hook': {'type': 'focused', 'conv_angle': 25.0, 'defocus': 0.0},
        'seed': None,
    }


def test_position_update_preserves_initial():
    plan = ReconsPlan.from_data({
        'name': 'test',
        'backend': 'numpy',
        'raw_data': 'tests.test_engines:load_random',
        'engines': [{
            'type': 'conventional',
            'probe_modes': 1,
            'niter': 2,
            'grouping': 16,
            'noise_model': {'type': 'amplitude'},
            'solver': {'type': 'lsqml'},
            'position_solver': {'type': 'momentum', 'step_size': 1e-2},
            'update_positions': True,
            'iter_constraints': [],
            'group_constraints': [],
        }],
    })

    recons = initialize_reconstruction(plan)
    initial = recons.state.scan.initial.copy()

    for engine in plan.engines:
        recons = execute_engine(recons, engine)

    scan = recons.state.scan
    assert not numpy.allclose(scan.data, initial)
    assert_array_equal(scan.initial, initial)


@pytest.mark.parametrize('solver', ['lsqml', 'epie'])
def test_conventional_mtf(solver: str):
    def make_plan(mtf) -> ReconsPlan:
        return ReconsPlan.from_data({
            'name': 'test',
            'backend': 'numpy',
            'raw_data': 'tests.test_engines:load_random',
            'engines': [{
                'type': 'conventional',
                'probe_modes': 1,
                'niter': 2,
                'grouping': 16,
                'noise_model': {'type': 'amplitude'},
                'solver': {'type': solver},
                'iter_constraints': [],
                'group_constraints': [],
                'mtf': mtf,
            }],
        })

    def run(mtf):
        plan = make_plan(mtf)
        recons = initialize_reconstruction(plan)
        for engine in plan.engines:
            recons = execute_engine(recons, engine)
        return recons.state

    state_no_mtf = run(None)
    assert numpy.all(numpy.isfinite(numpy.asarray(state_no_mtf.progress['detector_loss'].values)))

    state_mtf = run({'filter': {'type': 'gaussian', 'sigma': 1.0}, 'domain': 'recip'})
    assert numpy.all(numpy.isfinite(numpy.asarray(state_mtf.progress['detector_loss'].values)))

    assert not numpy.allclose(state_no_mtf.object.data, state_mtf.object.data)


@pytest.mark.jax
def test_gradient_mtf():
    try:
        get_backend_module('jax')
    except ValueError as e:
        pytest.skip(str(e))

    def make_plan(mtf) -> ReconsPlan:
        return ReconsPlan.from_data({
            'name': 'test',
            'backend': 'jax',
            'raw_data': 'tests.test_engines:load_random',
            'engines': [{
                'type': 'gradient',
                'probe_modes': 1,
                'niter': 2,
                'grouping': 16,
                'noise_model': {'type': 'amplitude'},
                'solvers': {('object', 'probe'): {'type': 'sgd', 'learning_rate': 1e-2}},
                'regularizers': [],
                'iter_constraints': [],
                'group_constraints': [],
                'mtf': mtf,
            }],
        })

    def run(mtf):
        plan = make_plan(mtf)
        recons = initialize_reconstruction(plan)
        for engine in plan.engines:
            recons = execute_engine(recons, engine)
        return recons.state

    state_no_mtf = run(None)
    assert numpy.all(numpy.isfinite(numpy.asarray(state_no_mtf.progress['detector_loss'].values)))

    state_mtf = run({'filter': {'type': 'gaussian', 'sigma': 1.0}, 'domain': 'recip'})
    assert numpy.all(numpy.isfinite(numpy.asarray(state_mtf.progress['detector_loss'].values)))

    assert not numpy.allclose(state_no_mtf.object.data, state_mtf.object.data)

    # bare FilterHook shorthand (no `domain` override) should also work
    state_mtf_bare = run({'type': 'gaussian', 'sigma': 1.0})
    assert numpy.all(numpy.isfinite(numpy.asarray(state_mtf_bare.progress['detector_loss'].values)))


def test_gradient_extract_insert_vars():
    from phaser.engines.gradient.run import extract_vars, insert_vars

    flat = numpy.arange(32.).reshape(16, 2)
    scan = ScanState(flat, flat + 100., flat * 0.01)

    (vars, stripped) = extract_vars(make_recons_state(scan), {'positions'})
    assert_array_equal(vars['positions'], flat)
    assert stripped.scan.data is None

    restored = insert_vars(vars, stripped)

    # variables are extracted whole, and other per-position fields are untouched
    assert_array_equal(restored.scan.data, flat)
    assert_array_equal(restored.scan.initial, flat + 100.)
    assert_array_equal(restored.scan.tilt, flat * 0.01)


@with_backends('jax', 'torch')
def test_gradient_grouping_invariance(backend: str):
    # at a fixed state, losses and gradients summed over groups shouldn't depend on the grouping
    from phaser.engines.common.noise_models import PoissonNoiseModel
    from phaser.engines.common.regularizers import LayersTikhonov, ObjL2, ObjTikhonov, ProbePhaseTikhonov
    from phaser.engines.common.simulation import make_propagators
    from phaser.engines.gradient.run import SolverStates, extract_vars, run_model
    from phaser.hooks.regularization import CostRegularizerProps
    from phaser.plan import PoissonNoisePlan
    from phaser.state import IterState, ObjectState, ProbeState, ReconsState
    from phaser.utils import tree
    from phaser.utils.num import cast_array_module, to_numpy
    from phaser.utils.object import ObjectSampling

    try:
        xp = cast_array_module(get_backend_module(backend))
    except ValueError as e:
        pytest.skip(str(e))

    rng = numpy.random.default_rng(728)
    scan_shape = (15, 18)
    n_pos = scan_shape[0] * scan_shape[1]

    def cnoise(*shape: int) -> numpy.ndarray:
        return (rng.normal(size=shape) + 1.j * rng.normal(size=shape)).astype(numpy.complex64)

    positions = rng.uniform(-0.38, 0.38, (*scan_shape, 2)).astype(numpy.float32)
    state = ReconsState(
        iter=IterState.empty(), wavelength=0.0197,
        probe=ProbeState(Sampling((8, 8), sampling=(0.25, 0.25)), cnoise(2, 8, 8)),
        object=ObjectState(
            ObjectSampling((16, 16), (0.25, 0.25)), 1.0 + 0.08 * cnoise(3, 16, 16),
            numpy.full((3,), 10.0, dtype=numpy.float32),
        ),
        scan=ScanState(positions, positions.copy(), rng.uniform(-1.0, 1.0, (*scan_shape, 2)).astype(numpy.float32)),
    ).to_xp(xp)
    patterns = rng.uniform(0.0, 10.0, (*scan_shape, 8, 8)).astype(numpy.float32)
    mask = xp.asarray(rng.uniform(0.0, 1.0, (8, 8)).astype(numpy.float32))

    props = make_propagators(state, 0.8)
    noise_model = PoissonNoiseModel(None, PoissonNoisePlan(eps=0.1))
    regularizers = (
        ObjL2(None, CostRegularizerProps(cost=0.2)),
        ObjTikhonov(None, CostRegularizerProps(cost=0.3)),
        LayersTikhonov(None, CostRegularizerProps(cost=5.0)),
        ProbePhaseTikhonov(None, CostRegularizerProps(cost=0.01)),
    )
    keys = ('detector_loss', *(reg.name() for reg in regularizers))
    (vars, rest) = extract_vars(state, {'object', 'probe', 'positions', 'tilt'})

    def summed(group_size: int) -> t.Tuple[numpy.ndarray, t.Dict[str, numpy.ndarray]]:
        losses = numpy.zeros(len(keys))
        grads: t.Dict[str, numpy.ndarray] = {k: numpy.zeros_like(to_numpy(v)) for (k, v) in vars.items()}

        for start in range(0, n_pos, group_size):
            idx = numpy.unravel_index(numpy.arange(start, min(start + group_size, n_pos)), scan_shape)
            (grad, (_, group_losses)) = tree.grad(run_model, has_aux=True, xp=xp)(
                vars, rest, xp.asarray(numpy.stack(idx)), props, None, xp.asarray(patterns[idx]), mask,
                noise_model, regularizers, SolverStates(None, [], [None] * len(regularizers), []),
                xp, numpy.float32, 1,
            )
            losses += [float(group_losses[k]) for k in keys]
            for (k, v) in grad.items():
                grads[k] += to_numpy(v)

        return (losses, grads)

    (ref_losses, ref_grads) = summed(n_pos)
    # uneven final group
    (losses, grads) = summed(64)

    numpy.testing.assert_allclose(losses, ref_losses, rtol=1e-5)
    for k in ref_grads:
        assert numpy.linalg.norm(grads[k] - ref_grads[k]) <= 1e-4 * numpy.linalg.norm(ref_grads[k]), k


_ENGINE_CONFIGS: t.Dict[str, t.Dict[str, t.Any]] = {
    'lsqml': {'type': 'conventional', 'solver': {'type': 'lsqml'}},
    'epie': {'type': 'conventional', 'solver': {'type': 'epie'}},
    'gradient': {
        'type': 'gradient', 'regularizers': [],
        'solvers': {('object', 'probe'): {'type': 'sgd', 'learning_rate': 1e-2}},
    },
}


@with_backends('numpy', 'jax', 'torch')
@pytest.mark.parametrize('engine', _ENGINE_CONFIGS.keys())
@pytest.mark.parametrize('buffer_n_groups', (None, 0, 2))
def test_pattern_buffering(backend: str, engine: str, buffer_n_groups: t.Optional[int]):
    # resident (`None`) and streamed patterns
    if engine == 'gradient' and backend == 'numpy':
        pytest.skip("gradient engine requires an autodiff backend")

    plan = ReconsPlan.from_data({
        'name': 'test',
        'backend': backend,
        'raw_data': 'tests.test_engines:load_random',
        'engines': [{
            **_ENGINE_CONFIGS[engine],
            'probe_modes': 1,
            'niter': 2,
            'grouping': 16,
            'buffer_n_groups': buffer_n_groups,
            'noise_model': {'type': 'amplitude'},
            'iter_constraints': [],
            'group_constraints': [],
        }],
    })
    recons = initialize_reconstruction(plan)
    for engine_hook in plan.engines:
        recons = execute_engine(recons, engine_hook)

    assert numpy.all(numpy.isfinite(numpy.asarray(recons.state.progress['detector_loss'].values)))
