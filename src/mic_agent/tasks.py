"""Episode objectives keep observable rewards separate from hidden validation."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import Callable
import numpy as np
from .twins.toy import ToyFocusInstrument
from .instrument import Instrument, Observation


def summary_metric(key: str, sign: float, obs: Observation) -> float:
    """Agent-visible objective: one number from the observation summary (higher is better)."""
    return sign * float(obs.summary[key])


@dataclass(frozen=True)
class PublicTask:
    """What a policy is told about a task: no instrument factory, no scorer, no back-reference to either."""
    name: str
    description: str
    max_steps: int
    metric: Callable[[Observation], float]


class Task(ABC):
    name: str
    description: str
    max_steps: int
    metric_key = 'sharpness'
    metric_sign = 1.0
    @abstractmethod
    def make_instrument(self, seed: int) -> Instrument: ...
    def metric(self, obs: Observation, instrument: Instrument | None = None) -> float:
        """Agent-visible metric. Depends on the observation only (``instrument`` is ignored, kept for callers)."""
        return summary_metric(self.metric_key, self.metric_sign, obs)
    def public(self) -> PublicTask:
        return PublicTask(self.name, self.description, self.max_steps,
                          partial(summary_metric, self.metric_key, self.metric_sign))
    def config(self) -> dict:
        """JSON-serialisable task configuration for logs and result files."""
        return {'max_steps': self.max_steps}
    def ground_truth_score(self, instrument: Instrument) -> dict:
        hidden = instrument.hidden_state(); effective = hidden['effective']
        result = {'abs_C10_nm':float(abs(effective['C10'])), 'abs_C12_nm':float(np.hypot(effective['C12a'],effective['C12b'])),
                  'C10_nm':float(effective['C10']), 'C12a_nm':float(effective['C12a']), 'C12b_nm':float(effective['C12b'])}
        if 'probe_rms_radius_nm' in hidden:
            result.update(probe_rms_radius_nm=hidden['probe_rms_radius_nm'], ideal_probe_rms_radius_nm=hidden['ideal_probe_rms_radius_nm'], radius_ratio=hidden['probe_rms_radius_nm']/hidden['ideal_probe_rms_radius_nm'])
        if 'probe_r50_nm' in hidden:
            result.update(probe_r50_nm=hidden['probe_r50_nm'], r50_ratio=hidden['probe_r50_nm']/hidden['ideal_probe_r50_nm'])
        # Success: residual aberrations small enough that the probe is within 30% of aberration-free.
        result['success'] = bool(result.get('radius_ratio', np.inf) <= 1.3) if 'radius_ratio' in result else bool(result['abs_C10_nm'] < 5 and result['abs_C12_nm'] < 5)
        return result


class STEMAutofocusTask(Task):
    name = 'stem_autofocus'
    description = (
        "You operate an aberration-corrected STEM (200 kV, 30 mrad convergence semi-angle) imaging a "
        "MoS2 monolayer in HAADF mode. The probe is mis-tuned by unknown residual defocus (C10) and "
        "two-fold astigmatism (C12a, C12b); your corrector settings add to these residuals. Goal: make "
        "the probe as small as possible (maximise atomic-resolution transfer) using as few exposures "
        "as possible.\n"
        "Observation fields: sharpness = log10 of dose-normalised image power at 0.1-0.5 Nyquist "
        "(lattice frequencies) in the WORST-transferred direction (2 x smallest eigenvalue of the power "
        "spectrum's orientation tensor), after subtracting the shot-noise floor. It peaks only when the "
        "probe is focused, round and resolves the lattice in every direction; astigmatic line foci "
        "(stripes) score low. It fluctuates by ~0.02-0.1 from Poisson noise, so repeat an exposure before "
        "trusting small changes. hf_power = the same power summed over all directions (fooled by stripes). "
        "hf_fraction = share of power at "
        "high vs all frequencies (saturates near focus). fft_anisotropy = directional imbalance of "
        "high-frequency power: two-fold astigmatism stretches the probe and raises it, but the "
        "hexagonal lattice also contributes a baseline. contrast = std/mean. mean_counts ~ electrons "
        "per pixel. Every image costs step_dose; total_dose is the cumulative beam damage budget.\n"
        "Physics hints: defocus broadens the probe isotropically (sharpness falls on both sides of "
        "focus); astigmatism broadens it along one axis, and with astigmatism present the best "
        "defocus is the circle of least confusion. Typical capture range: |C10| < 40 nm, |C12| < 15 nm."
    )
    def __init__(self, tune_coma: bool = False, max_steps: int = 150, dose: float = 200., read_noise: float = 1.,
                 drift_c10_nm_per_acq: float = 0., specimen: str = 'MoS2') -> None:
        """Robustness knobs (all physical): ``dose`` = mean electrons per pixel per image; ``read_noise`` = std of
        additive Gaussian detector noise in electron-count units; ``drift_c10_nm_per_acq`` = defocus drift added
        to the hidden residual before every acquisition (specimen height / objective-lens drift);
        ``specimen`` in MoS2, graphene, rect (rectangular lattice), stripes (single periodicity)."""
        self.tune_coma, self.max_steps = tune_coma, max_steps
        self.dose, self.read_noise, self.drift, self.specimen = dose, read_noise, drift_c10_nm_per_acq, specimen
    def config(self) -> dict:
        return dict(max_steps=self.max_steps, tune_coma=self.tune_coma, dose_e_per_px=self.dose,
                    read_noise_e=self.read_noise, drift_c10_nm_per_acq=self.drift, specimen=self.specimen)
    def make_instrument(self, seed: int) -> Instrument:
        raise ImportError('this repository does not include the twin adapter(s): dtm_stem')


class ToyAutofocusTask(STEMAutofocusTask):
    name = 'toy_autofocus'
    def make_instrument(self, seed: int) -> Instrument:
        return ToyFocusInstrument()


# Three 64 x 64 crops (1.25 um, native 19.5 nm pixels) of DTMicroscope's dset_spm1 height map, chosen for
# different topography: tall = one ~90 nm feature, rough = many ~50 nm steps, flat = ~15 nm relief.
# Held-out crops (changed sample, never used while designing policies): ridge, mixed.
AFM_CROPS = {'rough': (0, 0, 64), 'tall': (192, 192, 64), 'flat': (0, 128, 64),
             'ridge': (64, 192, 64), 'mixed': (128, 0, 64),
             # Fresh held-out crops for scorer v2 (amendment 1), never viewed before the v2 run.
             'fresh_a': (128, 96, 64), 'fresh_b': (192, 32, 64),
             # 2026-12-12 (amendment 2): four more development crops for the loop-identification tuner and three
             # fresh crops for its single judged run. None overlaps any earlier crop.
             'dev_a': (0, 64, 64), 'dev_b': (64, 0, 64), 'dev_c': (64, 64, 64), 'dev_d': (64, 128, 64),
             'fresh_c': (0, 192, 64), 'fresh_d': (128, 192, 64), 'fresh_e': (192, 128, 64)}
AFM_DEV_CROPS, AFM_HELDOUT_CROPS, AFM_FRESH_CROPS = ('rough', 'tall', 'flat'), ('ridge', 'mixed'), ('fresh_a', 'fresh_b')
AFM_DEV2_CROPS, AFM_FRESH2_CROPS = ('dev_a', 'dev_b', 'dev_c', 'dev_d'), ('fresh_c', 'fresh_d', 'fresh_e')


class AFMFeedbackTask(Task):
    """B2: tune the z-feedback PI gains at a fixed fast line rate, judged against the twin's true surface."""
    name = 'afm_feedback'
    metric_key = 'trace_retrace_rmse'
    metric_sign = -1.0  # less trace/retrace disagreement is better
    description = (
        "You operate a tapping-mode AFM imaging a 1.25 um x 1.25 um area at 64 x 64 pixels and a fixed line rate. "
        "The z feedback is a PI loop (P in [0, 10], I in [0.1, 100]); it starts at the factory default P=0, I=10. "
        "Goal: set the gains so the height image follows the true topography, without the loop ringing, using as "
        "few frames as possible. Every frame (trace + retrace) costs one acquisition.\n"
        "Observation fields: trace_retrace_rmse = RMS difference between trace and retrace height, divided by the "
        "measured height range (a lagging loop smears edges in opposite directions on trace and retrace, so they "
        "disagree; it is not proof of accuracy, two equally wrong scans can agree); fast_axis_ripple = RMS of the "
        "<= 5-pixel structure along the fast axis in (trace - retrace), same normalisation (feedback ringing and "
        "sensor noise; the surface itself cancels); height_range_m; P, I; line_rate_hz, controller_rate_hz, "
        "setpoint_offset_m, integral_window_samples = the instrument's scan and controller settings (the z-actuator "
        "sensitivity, i.e. the loop's plant gain, is not shown).\n"
        "Physics hints: too little gain lags behind steps (rounded, direction-dependent edges); too much gain makes "
        "the loop oscillate at the controller sample scale (fine stripes along the fast axis) - on a real instrument "
        "that also wears the tip. Faster scanning leaves fewer feedback samples per pixel.")

    def __init__(self, crop: str = 'rough', scan_rate: float = 40., height_noise_m: float = .2e-9,
                 max_steps: int = 40, scorer: str = 'v1', actuator_gain: float = 1.) -> None:
        if crop not in AFM_CROPS:
            raise ValueError(f'crop must be one of {list(AFM_CROPS)}')
        self.crop, self.scan_rate, self.height_noise, self.max_steps = crop, scan_rate, height_noise_m, max_steps
        self.scorer, self.actuator_gain = scorer, actuator_gain

    def config(self) -> dict:
        return dict(max_steps=self.max_steps, crop=self.crop, crop_px=list(AFM_CROPS[self.crop]),
                    scan_rate_lines_per_s=self.scan_rate, sample_rate_hz=2000., setpoint_offset_m=5e-9,
                    height_noise_m=self.height_noise, scorer=self.scorer)

    def make_instrument(self, seed: int) -> Instrument:
        raise ImportError('this repository does not include the twin adapter(s): dtm_afm')

    # actuator_gain is hidden: it is deliberately not in config(), which is written to the episode log header that
    # a policy could read from disk; the bench records it in the evaluator-side result row (task_kwargs).
    def ground_truth_score(self, instrument: Instrument) -> dict:
        raise ImportError('this repository does not include the twin adapter(s): dtm_afm')


# B3 maps: 64 x 64 crops of the dataset height map on a 32-pixel lattice. Development maps were used while
# designing the adaptive sampler; the ten held-out maps were not.
B3_MAPS = [(r, c) for r in range(0, 193, 32) for c in range(0, 193, 32)]  # 49 overlapping crops
B3_DEV_MAPS = B3_MAPS[0:49:8]          # 7 development maps
B3_HELDOUT_MAPS = [m for m in B3_MAPS if m not in B3_DEV_MAPS][1::4][:10]  # 10 held-out maps


class SparseScanTask(Task):
    """B3: choose where to measure a withheld AFM height map with a 20 % point budget."""
    name = 'sparse_scan'
    metric_key = 'sampled_points'
    description = ("Measure a 64 x 64 AFM height map point by point with a budget of 20 % of the pixels. The map is "
                   "reconstructed by linear interpolation of everything you measured; choose points that minimise "
                   "the reconstruction error (steps and edges need denser sampling than flat terraces).")

    def __init__(self, origin: tuple[int, int] = (0, 0), fraction: float = .2, max_steps: int = 50) -> None:
        self.origin, self.fraction, self.max_steps = tuple(origin), fraction, max_steps

    def config(self) -> dict:
        return dict(max_steps=self.max_steps, origin=list(self.origin), size=64, fraction=self.fraction)

    def make_instrument(self, seed: int) -> Instrument:
        raise ImportError('this repository does not include the twin adapter(s): dtm_afm, sparse')

    def ground_truth_score(self, instrument: Instrument) -> dict:
        return instrument.score()


TASKS = {'stem_autofocus':STEMAutofocusTask, 'toy_autofocus':ToyAutofocusTask, 'afm_feedback':AFMFeedbackTask, 'sparse_scan':SparseScanTask}
