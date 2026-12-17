import numpy as np
import pytest
from jsonschema import Draft202012Validator
from mic_agent.instrument import Instrument, ActionError
from mic_agent.twins.toy import ToyFocusInstrument


def test_toy_interface():
    twin = ToyFocusInstrument()
    assert isinstance(twin, Instrument)
    a = twin.reset(7)
    b = twin.reset(7)
    np.testing.assert_array_equal(a.arrays['image'],b.arrays['image'])
    assert a.image_key == 'image'
    for s in twin.list_actions(): Draft202012Validator.check_schema(s.parameters)
    assert twin.act('adjust_defocus',delta_nm=2).summary['step_dose'] == 200
    assert twin.state()['C10'] == 2
    with pytest.raises(ActionError): twin.act('unknown')
    with pytest.raises(ActionError): twin.act('set_defocus',value_nm=1000)
