"""Fast seeded point specimen with isotropic aberration-dependent blur."""
from typing import Any
import numpy as np
from jsonschema import validate, ValidationError
from ..instrument import Instrument, ActionSpec, ActionError, Observation
from ..metrics import hf_fraction, hf_power, sharpness


def number(lo: float, hi: float) -> dict:
    return {'type': 'number', 'minimum': lo, 'maximum': hi, 'description': f'nanometres, range [{lo}, {hi}]'}


def spec(name: str, props: dict, physics: str, mutates: bool = True) -> ActionSpec:
    return ActionSpec(name, name.replace('_',' '), {'type':'object','properties':props,'required':list(props),'additionalProperties':False}, physics, mutates)


class ToyFocusInstrument(Instrument):
    name = 'toy_focus'
    def __init__(self, n: int = 128, dose: float = 200, tune_coma: bool = False) -> None:
        self.n, self.dose, self.tune_coma = n, dose, tune_coma

    def list_actions(self) -> list[ActionSpec]:
        actions = [spec('acquire_image', {}, 'Measure lattice contrast; each exposure consumes dose.', False),
            spec('set_defocus', {'value_nm':number(-100,100)}, 'Change axial probe focus.'),
            spec('adjust_defocus', {'delta_nm':number(-50,50)}, 'Translate the focal plane relative to the specimen.'),
            spec('set_stigmator', {'c12a_nm':number(-50,50),'c12b_nm':number(-50,50)}, 'Correct two orthogonal components of two-fold astigmatism.'),
            spec('adjust_stigmator', {'delta_a_nm':number(-20,20),'delta_b_nm':number(-20,20)}, 'Reduce direction-dependent focal splitting.')]
        if self.tune_coma:
            actions.append(spec('adjust_coma', {'delta_a_nm':number(-500,500),'delta_b_nm':number(-500,500)}, 'Correct asymmetric coma tails.'))
        return actions

    def reset(self, seed: int | None = None) -> Observation:
        self.rng = np.random.default_rng(seed)
        self.residual = dict(zip(['C10','C12a','C12b'], self.rng.uniform([-50,-20,-20],[50,20,20])))
        if self.tune_coma:
            self.residual.update(zip(['C21a','C21b'], self.rng.uniform(-200,200,2)))
        self.settings = dict.fromkeys(self.residual, 0.)
        self.total_dose = 0.
        self.points = np.zeros((self.n,self.n))
        indices = self.rng.integers(0,self.n,(250,2))
        np.add.at(self.points, (indices[:,0],indices[:,1]), 1.)
        return self.observe()

    def effective(self) -> dict[str, float]:
        return {k:self.residual[k]+self.settings[k] for k in self.settings}

    def observe(self) -> Observation:
        # Fourier Gaussian filtering keeps this adapter pure NumPy.
        sigma = 1 + .002*sum(v*v for v in self.effective().values())
        f = np.fft.fftfreq(self.n)
        filt = np.exp(-2*np.pi**2*sigma**2*(f[:,None]**2+f[None,:]**2))
        image = np.maximum(np.fft.ifft2(np.fft.fft2(self.points)*filt).real, 0)
        image = self.rng.poisson(image/max(image.mean(),1e-15)*self.dose).astype(float)  # fixed beam current: blur lowers peaks
        return self.observation(image)

    def observation(self, image: np.ndarray) -> Observation:
        self.total_dose += self.dose
        p = np.abs(np.fft.fftshift(np.fft.fft2(image-image.mean())))**2
        y,x = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(self.n))*2, np.fft.fftshift(np.fft.fftfreq(self.n))*2,indexing='ij')
        mask = (np.hypot(x,y) >= .15)&(np.hypot(x,y)<=.35)
        moment = np.array([[(p*x*x)[mask].sum(),(p*x*y)[mask].sum()],[(p*x*y)[mask].sum(),(p*y*y)[mask].sum()]])
        ev = np.linalg.eigvalsh(moment)
        return Observation({'sharpness':sharpness(image), 'hf_power':hf_power(image), 'hf_fraction':hf_fraction(image), 'contrast':float(image.std()/max(image.mean(),1e-15)), 'fft_anisotropy':float((ev[-1]-ev[0])/max(ev.sum(),1e-15)), 'mean_counts':float(image.mean()), 'image_shape':list(image.shape),'step_dose':self.dose}, {'image':image}, 'image')

    def act(self, action: str, **params: Any) -> Observation:
        action_spec = self.action_spec(action)
        try:
            validate(params, action_spec.parameters)
        except ValidationError as exc:
            raise ActionError(str(exc)) from exc
        if action == 'set_defocus': self.settings['C10'] = params['value_nm']
        if action == 'adjust_defocus': self.settings['C10'] += params['delta_nm']
        if action == 'set_stigmator': self.settings.update(C12a=params['c12a_nm'], C12b=params['c12b_nm'])
        if action == 'adjust_stigmator':
            self.settings['C12a'] += params['delta_a_nm']; self.settings['C12b'] += params['delta_b_nm']
        if action == 'adjust_coma':
            self.settings['C21a'] += params['delta_a_nm']; self.settings['C21b'] += params['delta_b_nm']
        return self.observe()

    def state(self) -> dict[str, Any]:
        return {**self.settings, 'total_dose':self.total_dose}

    def hidden_state(self) -> dict[str, Any]:
        return {'residual':dict(self.residual), 'effective':self.effective()}
