import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold
from contest_engine import a_kernel
from contest_engine.model import load,source_rows,CLASSES
from scripts.experiment_a_half import OUT,DATA,read_rows,fresh,original,dump
from scripts.evaluate_a_drift import public_metrics
meta=load(DATA/"checkpoint.npz",dataset="A").native
x,y=source_rows(read_rows(OUT/"development.jsonl"),meta)
results=[]
for fold,(train,test) in enumerate(StratifiedKFold(3,shuffle=True,random_state=1701).split(x,y)):
    base=original(fresh(meta.meta,x[train],y[train]),x[train],y[train])
    before=base.predict(x[test])
    record={}
    for view in ("signed_log","hybrid"):
        for c in (.5,2.,8.,32.):
            for gamma in (.25,1.):
                config={"view":view,"c":c,"gamma_factor":gamma,"copies":0}
                side=a_kernel.fit(x[train],y[train],len(CLASSES),**config)
                scores=a_kernel.probabilities(x[test],side)
                for weight in (.35,.65,1.):
                    key=json.dumps({**config,"weight":weight},sort_keys=True)
                    record[key]=public_metrics(y[test],(1-weight)*before+weight*scores)["macro_f1"]
    results.append(record)
    print(json.dumps({"fold":fold,"best":max(record.values())}),flush=True)
averages={key:float(np.mean([r[key] for r in results])) for key in results[0]}
best=max(averages,key=lambda key:(averages[key],-json.loads(key)["c"]))
dump(OUT/"development-views-v2.json",{"folds":results,"averages":averages})
prior=json.loads((OUT/"frozen.json").read_text(encoding="utf-8"))
frozen={"config":json.loads(best),"development_cv_original":prior["development_cv_original"],"development_cv_candidate":averages[best],"selection_basis":"development-only 3-fold Macro-F1; expanded views after first failed validation","holdout_prior_evaluations":1}
dump(OUT/"frozen-v2.json",frozen)
print(json.dumps(frozen),flush=True)
