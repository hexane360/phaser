"""Regularizers for reconstructions."""

from functools import partial
import logging
from math import prod
import typing as t
import numpy
from numpy.typing import NDArray

from phaser.utils.num import (
    get_array_module, get_scipy_module, Float, unstack,
    jit, fft2, ifft2, abs2, xp_is_jax, to_real_dtype, to_numpy
)
from phaser.utils.image import convolve1d
from phaser.state import ReconsState
from phaser.hooks.regularization import (
    ClampObjectAmplitudeProps, LimitProbeSupportProps, NonNegObjectPhaseProps,
    RegularizeLayersProps, ObjLowPassProps, GaussianProps,
    CostRegularizerProps, TVRegularizerProps, UnstructuredGaussianProps
)


class ClampObjectAmplitude:
    """Clamp object amplitude to `[min, max]`, preserving phase.

    `props.amplitude` is `[min, max]`, or a single value taken as `max`.
    """

    def __init__(self, args: None, props: ClampObjectAmplitudeProps):
        self.min: t.Optional[float]
        self.max: t.Optional[float]

        if isinstance(props.amplitude, list):
            self.min, self.max = props.amplitude
        else:
            self.min = None
            self.max = props.amplitude

    def init_state(self, sim: ReconsState) -> None:
        return None

    def apply_group(self, group: NDArray[numpy.integer], sim: ReconsState, state: None) -> t.Tuple[ReconsState, None]:
        return self.apply_iter(sim, state)

    def apply_iter(self, sim: ReconsState, state: None) -> t.Tuple[ReconsState, None]:
        cast = to_real_dtype(sim.object.data.dtype)
        sim.object.data = clamp_amplitude(sim.object.data, None if self.min is None else cast(self.min), None if self.max is None else cast(self.max))
        return (sim, None)


@partial(jit, donate_argnames=('obj',), cupy_fuse=False)
def clamp_amplitude(
    obj: NDArray[numpy.complexfloating],
    min: t.Union[float, numpy.floating, None],
    max: t.Union[float, numpy.floating, None]
) -> NDArray[numpy.complexfloating]:
    """Clamp the amplitude of `obj` to `[min, max]`, preserving phase. `None` leaves that bound open."""
    xp = get_array_module(obj)

    obj_amp = xp.abs(obj)
    new_amp = obj_amp

    if min is not None and max is not None:
        new_amp = xp.clip(new_amp, min, max)
    elif min is not None:
        new_amp = xp.maximum(new_amp, min)
    elif max is not None:
        new_amp = xp.minimum(new_amp, max)
    else:
        return obj

    scale = xp.where(obj_amp > 0, new_amp / obj_amp, 0.0) #no divide by 0
    return obj * scale

class LimitProbeSupport:
    """Limit the reciprocal-space support of the probe to within `max_angle` [mrad] of the optic axis."""

    def __init__(self, args: None, props: LimitProbeSupportProps):
        self.max_angle = props.max_angle

    def init_state(self, sim: ReconsState) -> NDArray[numpy.bool_]:
        xp = get_array_module(sim.probe.data)
        (ky, kx) = sim.probe.sampling.recip_grid(xp=xp)
        mask = kx**2 + ky**2 <= (self.max_angle*1e-3 / sim.wavelength)**2
        return mask

    def apply_group(self, group: NDArray[numpy.integer], sim: ReconsState, state: NDArray[numpy.bool_]) -> t.Tuple[ReconsState, NDArray[numpy.bool_]]:
        return self.apply_iter(sim, state)

    def apply_iter(self, sim: ReconsState, state: NDArray[numpy.bool_]) -> t.Tuple[ReconsState, NDArray[numpy.bool_]]:
        mask = state
        #xp = get_array_module(sim.state.probe.data)
        #print(f"intensity before: {xp.sum(abs2(sim.state.probe.data))}")
        sim.probe.data = ifft2(fft2(sim.probe.data) * mask)
        #print(f"intensity after: {xp.sum(abs2(sim.state.probe.data))}")
        return (sim, mask)


class RemovePhaseRamp:
    """Remove the linear ramp from the object phase, fit within the object region of interest."""

    def __init__(self, args: None, props: t.Any):
        ...

    def init_state(self, sim: ReconsState) -> NDArray[numpy.bool_]:
        xp = get_array_module(sim.object.data)
        return sim.object.sampling.get_region_mask(xp=xp)

    def apply_group(self, group: NDArray[numpy.integer], sim: ReconsState, state: NDArray[numpy.bool_]) -> t.Tuple[ReconsState, NDArray[numpy.bool_]]:
        return self.apply_iter(sim, state)

    def apply_iter(self, sim: ReconsState, state: NDArray[numpy.bool_]) -> t.Tuple[ReconsState, NDArray[numpy.bool_]]:
        from phaser.utils.image import remove_linear_ramp
        xp = get_array_module(sim.object.data)
        phase = remove_linear_ramp(xp.angle(sim.object.data), state)
        sim.object.data = t.cast(NDArray[numpy.complexfloating], xp.abs(sim.object.data) * xp.exp(1.j * phase))
        return (sim, state)



@partial(jit, donate_argnames=('obj',), cupy_fuse=True)
def non_neg_phase(obj: NDArray[numpy.complexfloating], weight: t.Union[float, numpy.floating]) -> NDArray[numpy.complexfloating]:
    r"""Return `obj` with phase $\phi \to w \max(\phi, 0) + (1 - w) \phi$, where `weight` $w$ is in `[0, 1]`."""
    xp = get_array_module(obj)
    obj_phase = xp.angle(obj)
    obj_phase = weight * xp.maximum(obj_phase, 0) + (1-weight) * obj_phase

    return xp.abs(obj) * xp.exp(1j * obj_phase)


class NonNegObjectPhase:
    r"""Push object phase towards non-negativity.

    Sends $\phi \to w \max(\phi, 0) + (1 - w) \phi$, with weight $w$.
    """

    def __init__(self, args: None, props: NonNegObjectPhaseProps):
        self.weight: float = props.weight

    def init_state(self, sim: ReconsState) -> None:
        return None

    def apply_group(self, group: NDArray[numpy.integer], sim: ReconsState, state: None) -> t.Tuple[ReconsState, None]:
        return self.apply_iter(sim, state)

    def apply_iter(self, sim: ReconsState, state: None) -> t.Tuple[ReconsState, None]:
        sim.object.data = non_neg_phase(sim.object.data, self.weight)
        return (sim, None)


class RegularizeLayers:
    """Apply a Gaussian blur to the object along the slice axis.

    Uses a real-space kernel of standard deviation `sigma` [angstrom]. The blur is applied
    to the log of the object (i.e. the object potential rather than the transmission
    function). No-op for fewer than two slices.
    """

    def __init__(self, args: None, props: RegularizeLayersProps):
        self.weight = props.weight
        self.sigma = props.sigma

    def init_state(self, sim: ReconsState) -> None:
        return None

    def apply_iter(self, sim: ReconsState, state: None) -> t.Tuple[ReconsState, None]:
        xp = get_array_module(sim.object.data)
        dtype = to_real_dtype(sim.object.data.dtype)

        if len(sim.object.thicknesses) < 2:
            return (sim, None)

        # approximate layers as equally spaced
        layer_spacing = numpy.mean(sim.object.thicknesses)
        # calculate size of filter (go to ~sigma in each direction)
        r = int(numpy.ceil(2. * self.sigma / layer_spacing))
        n = 2*r + 1

        # make Gaussian filter
        zs = ((xp.arange(0, n) - (n-1)//2) * layer_spacing).astype(dtype)
        kernel = xp.exp(-(zs / self.sigma)**2 / 2.)
        kernel /= xp.sum(kernel)

        # we convolve the log of object, because the transmission
        # function is multiplicative, not additive
        new_obj = xp.exp(convolve1d(xp.log(
            sim.object.data
        ), kernel, axis=0, mode='nearest'))

        assert new_obj.shape == sim.object.data.shape
        assert new_obj.dtype == sim.object.data.dtype
        sim.object.data = (
            self.weight * new_obj + (1 - self.weight) * sim.object.data
        )
        return (sim, None)


class ObjLowPass:
    """Low-pass filter the object, keeping spatial frequencies up to `max_freq` [1/pixel]."""

    def __init__(self, args: None, props: ObjLowPassProps):
        self.logger = logging.getLogger(__name__)
        self.max_freq = props.max_freq

    def init_state(self, sim: ReconsState) -> NDArray[numpy.bool_]:
        samp = sim.object.sampling
        xp = get_array_module(sim.object.data)

        ky = xp.fft.fftfreq(samp.shape[0], 1.0)
        kx = xp.fft.fftfreq(samp.shape[1], 1.0)
        (ky, kx) = xp.meshgrid(ky, kx, indexing='ij')
        k2 = ky**2 + kx**2

        return k2 <= self.max_freq**2

    def apply_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: NDArray[numpy.bool_]
    ) -> t.Tuple[ReconsState, NDArray[numpy.bool_]]:
        return self.apply_iter(sim, state)

    def apply_iter(
        self, sim: ReconsState, state: NDArray[numpy.bool_]
    ) -> t.Tuple[ReconsState, NDArray[numpy.bool_]]:
        # TODO: should this be done in-place?
        sim.object.data = ifft2(state * fft2(sim.object.data))
        return (sim, state)


class ObjGaussian:
    r"""Apply a Gaussian blur in the plane of the object.

    Uses a Fourier filter of standard deviation `sigma` [angstrom] with weight $w$.

    Fourier filter is $1 - w (1 - e^{-2 \pi^2 \sigma^2 k^2})$.
    """

    def __init__(self, args: None, props: GaussianProps):
        self.sigma = props.sigma
        self.weight = props.weight

    def init_state(self, sim: ReconsState) -> NDArray[numpy.floating]:
        samp = sim.object.sampling
        xp = get_array_module(sim.object.data)
        dtype = to_real_dtype(sim.object.data.dtype)

        ky = xp.fft.fftfreq(samp.shape[0], samp.sampling[0]).astype(dtype)
        kx = xp.fft.fftfreq(samp.shape[1], samp.sampling[1]).astype(dtype)
        (ky, kx) = xp.meshgrid(ky, kx, indexing='ij')
        k2 = ky**2 + kx**2

        filt = xp.exp(-(2 * numpy.pi**2 * self.sigma**2) * k2).astype(dtype)
        return (1. - self.weight * (1. - filt)).astype(dtype)

    def apply_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: NDArray[numpy.floating]
    ) -> t.Tuple[ReconsState, NDArray[numpy.floating]]:
        return self.apply_iter(sim, state)

    def apply_iter(
        self, sim: ReconsState, state: NDArray[numpy.floating]
    ) -> t.Tuple[ReconsState, NDArray[numpy.floating]]:
        # TODO: should this be done in-place?
        sim.object.data = ifft2(state * fft2(sim.object.data))
        return (sim, state)


class ObjL1:
    r"""Object L1 cost, $\lambda \sum |O - 1|$."""

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'obj_l1'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        cost = xp.sum(xp.abs(sim.object.data - 1.0))
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)
        return (cost * cost_scale * self.cost, state)


class ObjL2:
    r"""Object L2 cost, $\lambda \sum |O - 1|^2$."""

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: Float = props.cost

    @staticmethod
    def name() -> str:
        return 'obj_l2'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        cost = xp.sum(abs2(sim.object.data - 1.0))

        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)
        return (cost * cost_scale * self.cost, state)  # type: ignore


class ObjPhaseL1:
    r"""Object phase L1 cost, $\lambda \sum |\arg O|$."""

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'obj_phase_l1'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        cost = xp.sum(xp.abs(xp.angle(sim.object.data)))
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)
        return (cost * cost_scale * self.cost, state)


class ObjRecipL1:
    r"""Cost on the Fourier-space amplitude of the slice-product object, $\lambda \sum |\mathcal{F}[\prod_z O_z]|$."""

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'obj_recip_l1'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        # l1 norm of diff. pattern amplitude
        # TODO log object before this?
        cost = xp.sum(
            xp.abs(fft2(xp.prod(sim.object.data, axis=0)))
        )
        # scale cost by fraction of the total reconstruction in the group
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)

        return (cost * cost_scale * self.cost, state)


class ObjTotalVariation:
    r"""Isotropic total-variation cost on the object.

    Calculated as $\lambda \sum \sqrt{|\partial_y O|^2 + |\partial_x O|^2 + \epsilon}$ using finite differences.
    """

    def __init__(self, args: None, props: TVRegularizerProps):
        self.cost: float = props.cost
        self.eps: float = props.eps

    @staticmethod
    def name() -> str:
        return 'obj_tv'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        # isotropic total variation
        g_y, g_x = img_grad(sim.object.data)
        cost = xp.sum(xp.sqrt(abs2(g_y) + abs2(g_x) + self.eps))
        # anisotropic total variation
        #cost = (
        #    xp.sum(xp.abs(xp.diff(sim.object.data, axis=-1))) +
        #    xp.sum(xp.abs(xp.diff(sim.object.data, axis=-2)))
        #)
        # scale cost by fraction of the total reconstruction in the group
        # TODO also scale by # of pixels or similar?
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)

        return (cost * cost_scale * self.cost, state)


class ObjTikhonov:
    r"""Tikhonov (squared-gradient) cost on the object.

    Calculated as $\lambda \sum (|\partial_y O|^2 + |\partial_x O|^2)$ using finite differences.
    """

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'obj_tikh'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        cost = (
            xp.sum(abs2(xp.diff(sim.object.data, axis=-1))) +
            xp.sum(abs2(xp.diff(sim.object.data, axis=-2)))
        )
        # scale cost by fraction of the total reconstruction in the group
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)

        return (cost * cost_scale * self.cost, state)  # type: ignore


class LayersTotalVariation:
    r"""Total-variation cost between adjacent object slices, $\lambda \sum |\partial_z O|$."""

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'layers_tv'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        if sim.object.data.shape[0] < 2:
            return (0.0, state)

        cost = xp.sum(xp.abs(xp.diff(sim.object.data, axis=0)))
        # scale cost by fraction of the total reconstruction in the group
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)

        return (cost * cost_scale * self.cost, state)


class LayersTikhonov:
    r"""Tikhonov cost between adjacent object slices, $\lambda \sum |\partial_z O|^2$."""

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'layers_tikh'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.object.data)

        if sim.object.data.shape[0] < 2:
            return (0.0, state)

        cost = xp.sum(abs2(xp.diff(sim.object.data, axis=0)))
        # scale cost by fraction of the total reconstruction in the group
        cost_scale = xp.array(group.shape[-1] / prod(sim.scan.data.shape[:-1]), dtype=cost.dtype)

        return (cost * cost_scale * self.cost, state)  # type: ignore


class ProbePhaseTikhonov:
    r"""Tikhonov cost on the phase of the probe's Fourier transform, $\lambda \sum (|\partial_y \phi|^2 + |\partial_x \phi|^2)$.

    Scaled by group size.
    """

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'probe_phase_tikh'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.probe.data)

        phase = xp.angle(fft2(sim.probe.data))

        cost = (
            xp.sum(abs2(xp.diff(phase, axis=-1))) +
            xp.sum(abs2(xp.diff(phase, axis=-2)))
        )
        # scale cost by number of positions in the group
        cost_scale = group.shape[-1]

        return (cost * cost_scale * self.cost, state)


class ProbeRecipTikhonov:
    r"""Tikhonov cost on the probe's Fourier transform, $\lambda \sum (|\partial_y \tilde{P}|^2 + |\partial_x \tilde{P}|^2)$, with $\tilde{P} = \mathcal{F}[P]$.

    Scaled by group size.
    """

    def __init__(self, args: None, props: CostRegularizerProps):
        self.cost: float = props.cost

    @staticmethod
    def name() -> str:
        return 'probe_recip_tikh'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.probe.data)
        probe_recip = xp.fft.fftshift(fft2(sim.probe.data), axes=(-1, -2))

        cost = (
            xp.sum(abs2(xp.diff(probe_recip, axis=-1))) +
            xp.sum(abs2(xp.diff(probe_recip, axis=-2)))
        )
        # scale cost by number of positions in the group
        cost_scale = group.shape[-1]

        return (cost * cost_scale * self.cost, state)


class ProbeRecipTotalVariation:
    r"""Isotropic total-variation cost on the probe's Fourier transform.

    Scaled by group size.
    """

    def __init__(self, args: None, props: TVRegularizerProps):
        self.cost: float = props.cost
        self.eps: float = props.eps

    @staticmethod
    def name() -> str:
        return 'probe_recip_tv'

    def init_state(self, sim: ReconsState) -> None:
        return None

    def calc_loss_group(
        self, group: NDArray[numpy.integer], sim: ReconsState, state: None
    ) -> t.Tuple[Float, None]:
        xp = get_array_module(sim.probe.data)
        probe_recip = xp.fft.fftshift(fft2(sim.probe.data), axes=(-1, -2))

        g_y, g_x = img_grad(probe_recip)
        cost = xp.sum(xp.sqrt(abs2(g_y) + abs2(g_x) + self.eps))
        # scale cost by number of positions in the group
        cost_scale = group.shape[-1]

        return (cost * cost_scale * self.cost, state)


class UnstructuredGaussian:
    """Blend a per-scan-position quantity with a Gaussian blur of standard deviation `sigma` [angstrom], by `weight`.

    The quantity is the attribute of the state at dotted path `attr_path` (e.g. `scan.tilt`).
    It is resampled onto the object grid by nearest scan position, blurred, then sampled back.
    """

    def __init__(self, args: None, props: UnstructuredGaussianProps):
        self.weight = props.weight
        self.sigma = props.sigma
        self.attr_path = props.attr_path

    def init_state(self, sim: ReconsState) -> NDArray[numpy.floating]:
        xp = get_array_module(sim.scan.data)
        try:
            self.getattr_nested(sim, self.attr_path)
        except AttributeError as e:
            raise AttributeError(f"Can't get path '{self.attr_path}' in reconstruction state") from e

        # precompute Gaussian filter
        obj_samp = sim.object.sampling
        ky = xp.fft.fftfreq(obj_samp.shape[0], obj_samp.sampling[0])
        kx = xp.fft.fftfreq(obj_samp.shape[1], obj_samp.sampling[1])
        ky, kx = xp.meshgrid(ky, kx, indexing='ij')
        k2 = ky**2 + kx**2
        return xp.exp(- (2 * numpy.pi**2 * self.sigma**2) * k2)

    def getattr_nested(self, obj: t.Any, attr_path: str) -> t.Any:
        """Return the attribute of `obj` at dotted path `attr_path`."""
        for attr in attr_path.split('.'):
            obj = getattr(obj, attr)
        return obj

    def setattr_nested(self, obj: t.Any, attr_path: str, value: t.Any):
        """Set the attribute of `obj` at dotted path `attr_path`."""
        *parents, last = attr_path.split('.')
        for attr in parents:
            obj = getattr(obj, attr)
        setattr(obj, last, value)

    def apply_iter(self, sim: ReconsState, state: NDArray[numpy.floating]) -> t.Tuple[ReconsState, NDArray[numpy.floating]]:
        from scipy.spatial import KDTree
        obj_samp = sim.object.sampling
        scan_flat = sim.scan.data.reshape(-1, 2)
        scan_ndim = sim.scan.data.ndim - 1

        attr = self.getattr_nested(sim, self.attr_path)
        vals = t.cast(NDArray[numpy.inexact], getattr(attr, 'data', attr))  # Extract raw array
        xp = get_array_module(vals)

        is_complex = xp.iscomplexobj(vals)

        if is_complex:
            vals = xp.stack([vals.real, vals.imag], axis=-1)

        tree = KDTree(to_numpy(scan_flat))
        obj_pts = numpy.stack(obj_samp.grid(xp=numpy), axis=-1)
        # val_img should be on GPU
        val_img = vals.reshape((-1, *vals.shape[scan_ndim:]))[xp.array(tree.query(obj_pts)[1])]

        # blur in Fourier space
        # HACK: the transposes are so we FFT over the first two axes
        val_img_blur = ifft2(fft2(val_img.T) * state.T).real.T

        # then sample back to the scan positions
        idxs = xp.round((scan_flat - obj_samp.corner) / obj_samp.sampling).astype(numpy.int_)
        blur_vals = val_img_blur[unstack(idxs, axis=-1)].reshape(vals.shape)

        new_vals = self.weight * blur_vals + (1 - self.weight) * vals

        if is_complex:
            new_vals = new_vals[..., 0] + new_vals[..., 1] * 1.j

        # TODO: this should be expressed as immutable
        self.setattr_nested(sim, self.attr_path, new_vals)

        return (sim, state)


def img_grad(img: numpy.ndarray) -> t.Tuple[numpy.ndarray, numpy.ndarray]:
    """Return the forward-difference gradients `(g_y, g_x)` over the last two axes, with zero at the far edge."""
    xp = get_array_module(img)
    return (
        xp.diff(img, axis=-2, append=img[..., -1:, :]),
        xp.diff(img, axis=-1, append=img[..., :, -1:]),
    )
