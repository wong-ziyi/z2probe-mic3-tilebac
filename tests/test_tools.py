from jsonschema import Draft202012Validator
from mic_agent.twins.toy import ToyFocusInstrument
from mic_agent.tools import ToolRegistry


def test_tools():
    twin = ToyFocusInstrument(); twin.reset(1)
    tools = ToolRegistry(twin)
    anth, mcp = tools.anthropic_tools(),tools.mcp_tools()
    assert len(anth)==len(twin.list_actions())+1
    for a,m in zip(anth,mcp):
        assert set(a)=={'name','description','input_schema'}
        assert set(m)=={'name','description','inputSchema'}
        assert a['input_schema']==m['inputSchema']
        assert 'Physics:' in a['description']
        assert 'justification' in a['input_schema']['required']
        assert a['input_schema']['additionalProperties'] is False
        Draft202012Validator.check_schema(a['input_schema'])
    assert not tools.call('acquire_image',{}).ok
    assert not tools.call('nope',{'justification':'test'}).ok
    assert not tools.call('set_defocus',{'value_nm':101,'justification':'test'}).ok
    assert not tools.call('acquire_image',{'justification':'test','extra':1}).ok
    assert tools.call('acquire_image',{'justification':'Measure noise'}).ok
    assert tools.call('finish',{'summary':'Done','justification':'Converged'}).finished
    args = {'value_nm':1,'justification':'Change focal plane'}
    assert tools.call('set_defocus',args).ok and 'justification' in args
    assert 'total_dose' in tools.render_observation_text(twin.observe())


def test_nonfinite_input():
    twin = ToyFocusInstrument(); twin.reset(0)
    tools = ToolRegistry(twin)
    for value in (float('nan'),float('inf')):
        assert not tools.call('set_defocus',{'value_nm':value,'justification':'test'}).ok
