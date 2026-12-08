"""Aggregate retrospective energy evaluation; no station-level records are exported."""
from pathlib import Path
import argparse,json,shutil
from importlib.metadata import version
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from data import load_data,split_three
from models import evaluate

ROOT=Path(__file__).resolve().parent
HORIZONS=(1,6,24)
MIN_GROUP=20
LAGS=["Energy","load","ESMODE","TXpower"]
FEATURES=["previous_"+c for c in LAGS]+["hour_sin","hour_cos","weekday"]
NAMES={"persistence":"Persistence","linear":"Linear regression","boosted":"Histogram boosting"}

def exact_lag(df,h):
    if h not in HORIZONS: raise ValueError("Unsupported horizon")
    if df.duplicated(["BS","Time"]).any(): raise ValueError("Ambiguous station-time keys")
    history=df[["BS","Time"]+LAGS].copy()
    history["origin"]=history.Time
    history["Time"]+=pd.Timedelta(hours=h)
    history=history.rename(columns={c:"previous_"+c for c in LAGS})
    result=df.merge(history,on=["BS","Time"],validate="one_to_one")
    assert (result.Time-result.origin==pd.Timedelta(hours=h)).all()
    result["hour_sin"]=np.sin(2*np.pi*result.Time.dt.hour/24)
    result["hour_cos"]=np.cos(2*np.pi*result.Time.dt.hour/24)
    return result.sort_values(["Time","BS"]).reset_index(drop=True)

def predict_models(train,test,features,target="Energy"):
    models={"linear":make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),LinearRegression()),
        "boosted":HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=23,l2_regularization=1,random_state=42)}
    out={}
    for name,model in models.items():
        model.fit(train[features],train[target])
        out[name]=np.maximum(0,model.predict(test[features]))
    return out

def forecast(df,h,validation_start,test_start):
    f=exact_lag(df,h)
    # Prevent training on target observations at or after the first validation
    # forecast origin. Apply the same embargo before the test forecast origins.
    train=f[f.Time<validation_start-pd.Timedelta(hours=h)]
    val=f[(f.Time>=validation_start)&(f.Time<test_start-pd.Timedelta(hours=h))]
    dev=f[f.Time<test_start-pd.Timedelta(hours=h)]
    test=f[f.Time>=test_start].copy()
    if min(len(train),len(val),len(dev),len(test))<MIN_GROUP: raise ValueError(f"Insufficient data for {h}h")
    assert train.Time.max()<val.origin.min() and dev.Time.max()<test.origin.min()
    vp=predict_models(train,val,FEATURES);vp["persistence"]=val.previous_Energy.to_numpy()
    scores={name:evaluate(val.Energy,pred) for name,pred in vp.items()}
    selected=min(scores,key=lambda n:scores[n]["rmse"])
    tp=predict_models(dev,test,FEATURES);tp["persistence"]=test.previous_Energy.to_numpy()
    for name,pred in tp.items(): test[name]=pred
    assert np.isfinite(test[list(NAMES)]).all().all()
    return test,{"hours":h,"selected":selected,"validation":scores,
        "eligible":len(f),"training":len(train),"validation_n":len(val),"refit":len(dev),
        "test_n":len(test),"refit_end":str(dev.Time.max()),"first_test_origin":str(test.origin.min())}

def stats(g,model):
    d=g[model]-g.Energy
    return {"n":len(g),"mae":float(d.abs().mean()),"rmse":float(np.sqrt((d*d).mean())),
            "bias":float(d.mean())}

def summarise_forecast(g,info,common_keys,load_edges):
    chosen=info["selected"];keys=pd.MultiIndex.from_frame(g[["BS","Time"]])
    common=g[keys.isin(common_keys)]
    if len(common)<MIN_GROUP: raise ValueError("Insufficient shared observations")
    result={**info,"test":{m:stats(g,m) for m in NAMES},"common":{m:stats(common,m) for m in NAMES}}
    # All visible series use the identical common station/time population.
    hourly=[]
    for t,sub in common.groupby("Time"):
        if len(sub)<MIN_GROUP:continue
        hourly.append({"time":t.isoformat(),"n":len(sub),"actual":float(sub.Energy.mean()),
            **{m:float(sub[m].mean()) for m in NAMES},
            "mae":{m:stats(sub,m)["mae"] for m in NAMES}})
    groups=[]
    load=common.previous_load
    cut1,cut2=load_edges
    for label,mask in [("Low",load<=cut1),("Middle",(load>cut1)&(load<=cut2)),("High",load>cut2),("Missing",load.isna())]:
        sub=common[mask]
        if len(sub)<MIN_GROUP:continue
        groups.append({"label":label,"n":len(sub),"metrics":{m:stats(sub,m) for m in NAMES}})
    result.update(hourly=hourly,load_groups=groups)
    return result

def transfer(df):
    """Repeated station-held-out same-hour estimation, without station IDs as inputs."""
    features=["load","ESMODE","TXpower","hour","weekday","month"]
    splits=[]; cohorts=[]
    for seed in [17,42,71]:
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(df,groups=df.BS))
        a,b=df.iloc[tr],df.iloc[te].copy()
        assert set(a.BS).isdisjoint(b.BS)
        pred=predict_models(a,b,features)
        b["linear"]=pred["linear"];b["boosted"]=pred["boosted"];b["mean"]=float(a.Energy.mean())
        scores={m:stats(b,m) for m in ["mean","linear","boosted"]}
        splits.append({"seed":seed,"train_stations":a.BS.nunique(),"test_stations":b.BS.nunique(),"metrics":scores})
        if seed==42:
            cuts=a.load.quantile([1/3,2/3]).to_numpy()
            for label,mask in [("Low",b.load<=cuts[0]),("Middle",(b.load>cuts[0])&(b.load<=cuts[1])),("High",b.load>cuts[1]),("Missing",b.load.isna())]:
                g=b[mask]
                if len(g)>=MIN_GROUP:cohorts.append({"label":label,"n":len(g),"metrics":{m:stats(g,m) for m in ["mean","linear","boosted"]}})
    return {"splits":splits,"load_groups":cohorts,"features":features}

def operating_profile(df,train):
    """Descriptive operating cells with common training-derived cut points."""
    cuts={k:np.unique(train[k].quantile([.25,.5,.75]).dropna().to_numpy()).tolist() for k in ["load","TXpower"]}
    rows=[]
    for mode,frame in [("all",df),("zero",df[df.ESMODE.eq(0)]),("nonzero",df[df.ESMODE.notna()&df.ESMODE.ne(0)])]:
        f=frame.dropna(subset=["load","TXpower"]).copy()
        f["load_band"]=np.searchsorted(cuts["load"],f.load,side="left")
        f["power_band"]=np.searchsorted(cuts["TXpower"],f.TXpower,side="left")
        cells=[]
        for (i,j),g in f.groupby(["load_band","power_band"]):
            if len(g)<MIN_GROUP:continue
            q=g.Energy.quantile([.1,.5,.9])
            cells.append({"load":int(i),"power":int(j),"n":len(g),"mean":float(g.Energy.mean()),
                          "p10":float(q.loc[.1]),"median":float(q.loc[.5]),"p90":float(q.loc[.9])})
        correlations={}
        for k in ["load","TXpower"]:
            g=frame.dropna(subset=[k])[["BS",k,"Energy"]].copy()
            centered=g[[k,"Energy"]]-g.groupby("BS")[[k,"Energy"]].transform("mean")
            a=g[k].corr(g.Energy) if g[k].nunique()>1 and g.Energy.nunique()>1 else np.nan
            b=centered[k].corr(centered.Energy) if centered[k].std()>1e-12 and centered.Energy.std()>1e-12 else np.nan
            correlations[k]={"varying_stations":int((g.groupby("BS")[k].nunique()>1).sum()),
                             "pooled":float(a) if np.isfinite(a) else None,
                             "within_station":float(b) if np.isfinite(b) else None}
        rows.append({"mode":mode,"n":len(frame),"visible_n":sum(c["n"] for c in cells),"cells":cells,"correlations":correlations})
    return {"cuts":cuts,"profiles":rows}

def build(df,audit):
    train,val,test=split_three(df)
    frames=[];infos=[]
    for h in HORIZONS:
        f,i=forecast(df,h,val.Time.min(),test.Time.min());frames.append(f);infos.append(i)
    keys=[pd.MultiIndex.from_frame(f[["BS","Time"]]) for f in frames]
    common=keys[0].intersection(keys[1]).intersection(keys[2])
    # Fit load thresholds on training-period origin observations only.
    edges=train.load.quantile([1/3,2/3]).to_numpy()
    if not np.isfinite(edges).all() or edges[0]>=edges[1]:raise ValueError("Invalid load quantiles")
    forecasts=[summarise_forecast(f,i,common,edges) for f,i in zip(frames,infos)]
    # Same target population, even though preceding load groups can differ by horizon.
    for f in forecasts:assert f["common"]["persistence"]["n"]==len(common)
    series_keys=[[(x["time"],x["n"],x["actual"]) for x in f["hourly"]] for f in forecasts]
    for series in series_keys[1:]:
        assert len(series)==len(series_keys[0])
        for a,b in zip(series,series_keys[0]):
            assert a[:2]==b[:2] and np.isclose(a[2],b[2])
    return {"schema":1,"source_verified":audit["source_verified"],"source_blob":audit["git_blob_sha"],
        "rows":len(df),"stations":df.BS.nunique(),"start":str(df.Time.min()),"end":str(df.Time.max()),
        "validation_start":str(val.Time.min()),"test_start":str(test.Time.min()),"test_rows":len(test),
        "common_n":len(common),"minimum_group":MIN_GROUP,"load_edges":edges.tolist(),"forecasts":forecasts,
        "transfer":transfer(df),"operating":operating_profile(df,train),
        "versions":{k:version(k) for k in ["pandas","numpy","scikit-learn"]}}

def run(path,out,verify=True):
    df,audit=load_data(path,verify_source=verify)
    result=build(df,audit)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for f in ["index.html","style.css","app.js"]:shutil.copy2(ROOT/"operations"/f,out/f)
    # Compact, aggregate-only payload for an offline browser. No station identifiers.
    raw=json.dumps(result,allow_nan=False,separators=(",",":"),default=lambda x:x.item())
    (out/"report-data.js").write_text("window.ENERGY_REPORT="+raw+";\n")
    (out/"summary.json").write_text(raw+"\n")
    print("OPERATIONS_SUMMARY "+json.dumps({**result,"forecasts":[{k:v for k,v in f.items() if k!="hourly"} for f in result["forecasts"]]},default=lambda x:x.item(),allow_nan=False),flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--data",required=True);p.add_argument("--output",default="results/operations")
    a=p.parse_args();run(a.data,a.output)
