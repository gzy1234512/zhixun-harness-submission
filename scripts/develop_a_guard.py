import json
import numpy as np
from sklearn.model_selection import StratifiedKFold
from contest_engine import a_kernel,a_drift
from contest_engine.model import load,source_rows,CLASSES
from scripts.experiment_a_half import OUT,DATA,read_rows,fresh,original,dump
from scripts.evaluate_a_drift import public_metrics
frozen=json.loads((OUT/"frozen-v2.json").read_text())
config=dict(frozen["config"]);weight=config.pop("weight")
meta=load(DATA/"checkpoint.npz",dataset="A").native
x,y=source_rows(read_rows(OUT/"development.jsonl"),meta)
records=[]
for fold,(train,test) in enumerate(StratifiedKFold(3,shuffle=True,random_state=1701).split(x,y)):
    base=original(fresh(meta.meta,x[train],y[train]),x[train],y[train])
    side=a_kernel.fit(x[train],y[train],len(CLASSES),**config)
    record={}
    for stress in (False,True):
        values=a_drift.perturb(x[test],22000+fold,.53,.41,.31,.067) if stress else x[test]
        before=base.predict(values);raw=(1-weight)*before+weight*a_kernel.probabilities(values,side)
        logistic=a_drift.probabilities(values,base.extension)
        old_label=before.argmax(1);new_label=raw.argmax(1)
        for guard in ("none","argmax_agreement","pair_agreement"):
            scores=raw.copy()
            if guard=="argmax_agreement":keep=logistic.argmax(1)==new_label
            elif guard=="pair_agreement":keep=logistic[np.arange(len(values)),new_label]>=logistic[np.arange(len(values)),old_label]
            else:keep=np.ones(len(values),dtype=bool)
            scores[~keep]=before[~keep]
            record[str(stress)+"/"+guard]=public_metrics(y[test],scores)["macro_f1"]
        record[str(stress)+"/original"]=public_metrics(y[test],before)["macro_f1"]
    records.append(record)
averages={key:float(np.mean([r[key] for r in records])) for key in records[0]}
dump(OUT/"development-guard-v3.json",{"folds":records,"averages":averages})
guards=("argmax_agreement","pair_agreement")
eligible=[guard for guard in guards if averages["False/"+guard]>=averages["False/original"]]
guard=max(eligible,key=lambda name:averages["True/"+name])
frozen.update(guard="contrast_pair_agreement" if guard=="pair_agreement" else "contrast_argmax_agreement",
    development_cv_candidate=averages["False/"+guard],
    development_stress_original=averages["True/original"],development_stress_candidate=averages["True/"+guard],
    holdout_prior_evaluations=2,selection_basis="development-only comparison: select guard by synthetic stress F1, requiring no clean CV regression")
dump(OUT/"frozen-v3.json",frozen)
print(json.dumps(averages),flush=True)
