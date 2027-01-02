import math
import numpy as np
import pytest

from llm_backend.router_bandit import Context, LinUCB, utility


def context():
    return Context(False,2,2,1,True,3,35840,8)


def test_features_before_action():
    assert context().vector()==(0.,.5,1.,.25,1.,.075,.5,.0625)
    for i,bad in enumerate([1,0,3,5,1,41,-1,0]):
        args=[False,2,2,1,True,3,35840,8]
        args[i]=bad
        with pytest.raises(ValueError):
            Context(*args)


def test_update_only_chosen_and_exact_ridge():
    policy=LinUCB(.3)
    with pytest.raises(RuntimeError):
        policy.update(0,True,0.,20.)
    d=policy.choose(context(),(1,0))
    assert d.tier==0 and set(d.scores)=={0,1}
    with pytest.raises(RuntimeError):
        policy.choose(context(),(0,))
    with pytest.raises(ValueError):
        policy.update(1,False,0.,20.)
    reward=policy.update(0,True,0.,20.)
    assert reward==pytest.approx(.999)
    x=np.array(context().vector())
    new=policy.choose(context(),(0,1,2))
    a=np.eye(8)+np.outer(x,x)
    q=x@np.linalg.inv(a)@x
    assert new.scores[0]==pytest.approx(reward*q+math.sqrt(q))
    assert new.scores[1]==new.scores[2]==pytest.approx(np.linalg.norm(x))
    with pytest.raises(ValueError):
        policy.update(new.tier,True,.01,20.)
    policy.update(new.tier,False,0.,10.)
    with pytest.raises(RuntimeError):
        policy.update(new.tier,True,0.,20.)


def test_available_and_nonzero_cloud_cost():
    m=LinUCB(.6)
    for available in ((),(False,),(-1,0),(1,1),(3,)):
        with pytest.raises(ValueError):
            m.choose(context(),available)
    assert m.choose(context(),(2,)).tier==2
    assert m.update(2,True,.02,200.)==pytest.approx(-.21)
    assert m.choose(context(),(1,2)).tier==1


@pytest.mark.parametrize("bad",[-1,float('nan'),float('inf'),True,"0"])
def test_no_silent_budget_or_timing_default(bad):
    with pytest.raises(ValueError):
        LinUCB(bad)
    with pytest.raises(ValueError):
        utility(False,bad,4.,.3)
    with pytest.raises(ValueError):
        utility(True,.01,bad,.3)
