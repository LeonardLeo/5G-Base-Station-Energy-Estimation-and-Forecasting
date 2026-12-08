import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
import pytest
from operations_report import exact_lag,forecast,summarise_forecast,build,stats,operating_profile
from data import split_three

@pytest.fixture
def frame():
    rng=np.random.default_rng(11)
    rows=[]
    for station in range(8):
        for t in pd.date_range("2023-01-01",periods=200,freq="h"):
            load=rng.uniform(.1,.9)
            rows.append({"BS":str(station),"Time":t,"Energy":25+station+load*15+np.sin(t.hour/24*2*np.pi),"load":load,"ESMODE":0,"TXpower":7,"hour":t.hour,"weekday":t.dayofweek,"month":t.month})
    return pd.DataFrame(rows)

def test_exact_gap_and_duplicate(frame):
    f=frame[frame.BS=="0"].copy()
    gap=f.Time.iloc[20];f=f[f.Time!=gap]
    for h in [1,6,24]:
        r=exact_lag(f,h)
        assert gap+pd.Timedelta(hours=h) not in set(r.Time)
        assert (r.Time-r.origin==pd.Timedelta(hours=h)).all()
    with pytest.raises(ValueError):exact_lag(pd.concat([f,f.iloc[:1]]),1)
    with pytest.raises(ValueError):exact_lag(f,2)

def test_embargo_and_inputs(frame):
    tr,val,te=split_three(frame)
    a,info=forecast(frame,24,val.Time.min(),te.Time.min())
    assert pd.Timestamp(info["refit_end"])<a.origin.min()
    assert np.array_equal(a.persistence,a.previous_Energy)
    # Alter only target-time operating inputs; the target's lagged features remain unchanged.
    last=a.Time.max()
    changed=frame.copy();changed.loc[changed.Time==last,["load","TXpower"]]=999
    b,_=forecast(changed,24,val.Time.min(),te.Time.min())
    np.testing.assert_allclose(a[["linear","boosted","persistence"]],b[["linear","boosted","persistence"]])

def test_shared_cohort(frame):
    tr,val,te=split_three(frame)
    f,info=forecast(frame,6,val.Time.min(),te.Time.min())
    common=pd.MultiIndex.from_frame(f[["BS","Time"]])
    r=summarise_forecast(f,info,common,[.33,.66])
    assert r["common"]["linear"]["n"]==len(f)
    assert sum(x["n"] for x in r["load_groups"])==len(f)
    assert r["hourly"]==[] # 8 rows per hour, below publication threshold

def test_aggregate_summary(frame):
    r=build(frame,{"source_verified":False,"git_blob_sha":"fixture"})
    assert r["common_n"]>0
    assert len(r["transfer"]["splits"])==3
    assert all(x["train_stations"]+x["test_stations"]==8 for x in r["transfer"]["splits"])
    assert all(f["common"]["persistence"]["n"]==r["common_n"] for f in r["forecasts"])
    assert all(f["selected"]==min(f["validation"],key=lambda m:f["validation"][m]["rmse"]) for f in r["forecasts"])

def test_operating_profile(frame):
    r=operating_profile(frame,frame)
    p=r["profiles"][0]
    assert p["n"]==len(frame)
    assert sum(x["n"] for x in p["cells"])==p["visible_n"]
    assert all(x["n"]>=20 and x["p10"]<=x["median"]<=x["p90"] for x in p["cells"])
    assert r["profiles"][1]["n"]+r["profiles"][2]["n"]==len(frame)
    assert len(r["cuts"]["TXpower"])==1
    assert p["correlations"]["TXpower"]["within_station"] is None
    assert p["correlations"]["TXpower"]["varying_stations"]==0
