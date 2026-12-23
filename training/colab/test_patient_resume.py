"""Offline regression: long capacity waits and repeated upload failures are retried."""
import json
from pathlib import Path
import time
from unittest.mock import patch
import types

import batch


def main():
    fixture=Path('E:/cnntention-data/w30-group6/patient-selfcheck');fixture.mkdir(parents=True,exist_ok=True)
    (fixture/'colab-upload-parts.json').write_text(json.dumps([dict(name='fixture.zip',path='unused',md5='unused')]))
    name='w30-batch-patient-selfcheck';requests=allocations=stops=0;live=False;sleeps=[]
    def cli(*args,**kwargs):
        nonlocal requests,allocations,stops,live
        assert args[2]==name
        if args[0]=='status':
            if live:return 0,'IDLE'
            return (1,'Session not found') if allocations<3 or stops<allocations else (1,'permission denied')
        if args[0]=='new':
            requests+=1
            if requests<=4:return 1,'Allocation refused (precondition failed)'
            allocations+=1;live=True;return 0,'READY'
        if args[0]=='upload':return 1,'connection reset by peer'
        if args[0]=='stop':live=False;stops+=1;return 0,'Stopped'
        raise AssertionError(args)
    # Each allocation request advances simulated time by 7h: the old 6h cap fails.
    clock=types.SimpleNamespace(monotonic=lambda:100+requests*7*3600,time=time.time,sleep=sleeps.append)
    # A stopped session must still be confirmed absent, before rejecting a new status request.
    confirming=False
    original=cli
    def wrapped(*args,**kwargs):
        nonlocal confirming
        if args[0]=='stop':confirming=True;return original(*args,**kwargs)
        if args[0]=='status' and confirming:confirming=False;return 1,'Session not found'
        return original(*args,**kwargs)
    with patch.object(batch,'HANDOFF',fixture),patch.object(batch,'SEEDS',[42]),patch.object(batch,'JOBS',{
        name:dict(model='resnet50',wd=.1,hours=4,patient_infrastructure=True,upload_attempts=2,upload_workers=1,artifact_dir=str(fixture/'artifacts'))
    }),patch.object(batch,'cli',wrapped),patch.object(batch,'time',clock):batch.worker(name)
    state=json.loads((fixture/'colab-batch-patient-selfcheck.json').read_text())
    assert requests==7 and allocations==stops==3
    assert sleeps.count(180)==7 and not state['owned'] and state['stopped']
    assert len(state['errors'])==5 and state['status']=='failed'  # only the injected permanent permission error ends it
    print('PASS >6h capacity wait, >2 failed preparations, clean owned-only shutdown, permanent errors remain bounded; no Colab calls')


if __name__=='__main__':main()
