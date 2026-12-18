import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

DATA="practice-data.csv"
NUM=["tenure_months","monthly_charge","tickets"]
CAT=["contract"]
REQUIRED=["customer_id"]+NUM+CAT+["churn"]

def validate(df):
    problems=[]
    if not set(df.contract.dropna().unique()).issubset({"Monthly","Quarterly","Annual"}):
        problems.append("Unsupported contract category")
    if not set(df.churn.dropna().unique()).issubset({0,1}):
        problems.append("churn must be 0 or 1")
    for col in NUM:
        if (df[col].dropna()<0).any(): problems.append(f"{col} must be non-negative")
    return problems

def main():
    df=pd.read_csv(DATA)
    missing=[c for c in REQUIRED if c not in df.columns]
    if missing: raise ValueError(f"Missing columns: {missing}")
    problems=validate(df)
    if problems: raise ValueError("; ".join(problems))
    split=GroupShuffleSplit(n_splits=1,test_size=0.25,random_state=42)
    train_i,test_i=next(split.split(df,df.churn,groups=df.customer_id))
    train=df.iloc[train_i]
    ni=SimpleImputer(strategy="median").fit(train[NUM])
    ci=SimpleImputer(strategy="most_frequent").fit(train[CAT])
    try: enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
    except TypeError: enc=OneHotEncoder(handle_unknown="ignore",sparse=False)
    enc.fit(ci.transform(train[CAT]))
    n=ni.transform(df[NUM]); c=ci.transform(df[CAT]); e=enc.transform(c)
    out=pd.DataFrame(n,columns=NUM,index=df.index)
    out.insert(0,"customer_id",df.customer_id)
    out["contract"]=df.contract.values
    for i,name in enumerate(enc.get_feature_names_out(CAT)): out[name]=e[:,i].astype(int)
    out["churn"]=df.churn.astype(int).values
    assignment=np.full(len(df),"train",dtype=object); assignment[test_i]="test"
    out["split"]=assignment
    out.to_csv("clean_customer_history.csv",index=False)
    out[out.split=="train"].to_csv("train_customer_history.csv",index=False)
    out[out.split=="test"].to_csv("test_customer_history.csv",index=False)
    overlap=set(df.iloc[train_i].customer_id)&set(df.iloc[test_i].customer_id)
    with open("split_plan.txt","w") as f:
        f.write(f"GroupShuffleSplit; train={len(train_i)}; test={len(test_i)}; ID overlap={sorted(overlap)}\\n")
        f.write("Imputers and encoder fitted on training rows only.\\n")
    print("Preparation complete.")

if __name__=="__main__": main()
