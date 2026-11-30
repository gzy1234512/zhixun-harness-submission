"""Additional fixed-seed split replays with frozen parameters; no model selection."""
import json
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from contest_engine.model import CLASSES,load,source_rows,train_action
from scripts.experiment_a_half import DATA,read_rows,fresh,original,dump
from scripts.evaluate_a_drift import public_metrics

def main():
    meta=load(DATA/"checkpoint.npz",dataset="A").native
    x,y=source_rows(read_rows(DATA/"public/train.jsonl"),meta)
    records=[]
    for seed in (42,2026,1129):
        train,test=next(StratifiedShuffleSplit(1,test_size=.5,random_state=seed).split(x,y))
        parent=original(fresh(meta.meta,x[train],y[train]),x[train],y[train])
        before=parent.predict(x[test])
        child,_=train_action(parent,"drift_kernel",x[train],y[train])
        after=child.predict(x[test])
        record={"seed":seed,"train_rows":len(train),"test_rows":len(test),"original":public_metrics(y[test],before),"candidate":public_metrics(y[test],after)}
        records.append(record)
        print(json.dumps({"seed":seed,"old_f1":record["original"]["macro_f1"],"new_f1":record["candidate"]["macro_f1"]}),flush=True)
    dump(DATA.parents[2]/"reports/frozen-split-rechecks.json",{"parameter_selection":False,"seeds":records,"scope":"overlapping repeated splits, not independent external tests"})

if __name__=="__main__":main()
