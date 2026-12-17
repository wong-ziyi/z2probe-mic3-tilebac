import json
import numpy as np
from mic_agent.log import ActionLogger, read_log


def test_roundtrip(tmp_path):
    path = tmp_path/'actions.jsonl'
    with ActionLogger(path) as log:
        log.log_header('task','instrument','policy',0,{'small':np.arange(2)})
        log.log_step(run_id='run',step=0,action='reset',params={},justification='Initial measurement',observation={'scalar':np.float32(2),'large':np.zeros((8,8))},metric=.2,state={},error=None,policy='test')
        # Read while the writer remains open: every completed record is flushed.
        assert len([json.loads(line) for line in path.read_text().splitlines()])==2
        log.log_footer(.2,{'score':np.int64(3)},0)
    rows = read_log(path)
    assert [r['kind'] for r in rows]==['header','step','footer']
    assert rows[1]['observation']['large']=={'shape':[8,8],'dtype':'float64'}
    with ActionLogger(path) as log: log.log_step(step=1)
    assert len(read_log(path))==4
