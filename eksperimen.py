import pandas as pd, numpy as np, json, platform, sklearn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay)
SEED=42
df=pd.read_csv("student-mat.csv",sep=";")
df["lulus"]=(df.G3>=10).astype(int)
out={"shape":list(df.shape),"missing":int(df.isna().sum().sum()),"dup":int(df.duplicated().sum()),
     "lulus_n":int(df.lulus.sum()),"tidak_n":int((1-df.lulus).sum()),
     "g3":df.G3.describe().round(2).to_dict(),"g3_zero":int((df.G3==0).sum())}
# korelasi
num=df.select_dtypes("number")
out["corr_g3"]=num.corr()["G3"].drop(["G3","lulus"]).sort_values(key=abs,ascending=False).round(3).head(8).to_dict()
# EDA plots
fig,ax=plt.subplots(1,2,figsize=(10,3.6))
ax[0].hist(df.G3,bins=21,color="#2f5d8a",edgecolor="white");ax[0].axvline(9.5,color="r",ls="--");ax[0].set_title("Distribusi nilai akhir G3");ax[0].set_xlabel("G3");ax[0].set_ylabel("Jumlah siswa")
df.lulus.map({1:"Lulus",0:"Tidak lulus"}).value_counts().plot.bar(ax=ax[1],color=["#2f5d8a","#c0504d"],rot=0);ax[1].set_title("Distribusi kelas target");ax[1].set_ylabel("Jumlah siswa")
plt.tight_layout();plt.savefig("fig/eda_target.png",dpi=160);plt.close()
c=num.drop(columns="lulus").corr()
fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(c,cmap="coolwarm",vmin=-1,vmax=1)
ax.set_xticks(range(len(c)));ax.set_xticklabels(c.columns,rotation=90,fontsize=7);ax.set_yticks(range(len(c)));ax.set_yticklabels(c.columns,fontsize=7)
plt.colorbar(im);ax.set_title("Korelasi antar variabel numerik");plt.tight_layout();plt.savefig("fig/korelasi.png",dpi=160);plt.close()
fig,ax=plt.subplots(1,3,figsize=(11,3.4))
for a,col in zip(ax,["failures","studytime","absences"]):
    df.groupby(col).lulus.mean().plot(ax=a,marker="o",color="#2f5d8a");a.set_title(f"Rasio lulus per {col}");a.set_ylim(0,1);a.set_ylabel("Rasio lulus")
plt.tight_layout();plt.savefig("fig/eda_fitur.png",dpi=160);plt.close()

def run(drop, tag):
    X=df.drop(columns=["G3","lulus"]+drop); y=df.lulus
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,stratify=y,random_state=SEED)
    cat=X.select_dtypes("object").columns.tolist(); numc=[c for c in X.columns if c not in cat]
    def pre(scale):
        return ColumnTransformer([("c",OneHotEncoder(handle_unknown="ignore",drop="if_binary"),cat),
                                  ("n",StandardScaler() if scale else "passthrough",numc)])
    models={
     "Logistic Regression":(Pipeline([("p",pre(True)),("m",LogisticRegression(max_iter=2000,random_state=SEED))]),{"m__C":[0.01,0.1,1,10]}),
     "Decision Tree":(Pipeline([("p",pre(False)),("m",DecisionTreeClassifier(random_state=SEED))]),{"m__max_depth":[3,5,7,None],"m__min_samples_leaf":[1,5,10]}),
     "Random Forest":(Pipeline([("p",pre(False)),("m",RandomForestClassifier(random_state=SEED))]),{"m__n_estimators":[100,300],"m__max_depth":[5,10,None],"m__min_samples_leaf":[1,3]}),
     "Gradient Boosting":(Pipeline([("p",pre(False)),("m",GradientBoostingClassifier(random_state=SEED))]),{"m__n_estimators":[100,200],"m__learning_rate":[0.05,0.1],"m__max_depth":[2,3]}),
    }
    cv=StratifiedKFold(5,shuffle=True,random_state=SEED); res={}
    for n,(p,g) in models.items():
        gs=GridSearchCV(p,g,cv=cv,scoring="f1",n_jobs=-1).fit(Xtr,ytr)
        b=gs.best_estimator_; pr=b.predict(Xte); pp=b.predict_proba(Xte)[:,1]; ptr=b.predict(Xtr)
        res[n]=dict(best=str(gs.best_params_),cv_f1=round(gs.best_score_,4),
            train_acc=round(accuracy_score(ytr,ptr),4),
            acc=round(accuracy_score(yte,pr),4),prec=round(precision_score(yte,pr),4),rec=round(recall_score(yte,pr),4),
            f1=round(f1_score(yte,pr),4),auc=round(roc_auc_score(yte,pp),4),cm=confusion_matrix(yte,pr).tolist())
        if n=="Random Forest" or True: res[n]["_est"]=b
    return res,(Xtr,Xte,ytr,yte)
R={}
for tag,drop in {"A_dengan_G1G2":[],"B_tanpa_G1G2":["G1","G2"],"C_tanpa_G2":["G2"]}.items():
    r,split=run(drop,tag); R[tag]=r
    if tag=="B_tanpa_G1G2": splitB=split
    if tag=="A_dengan_G1G2": splitA=split
    best=max(r,key=lambda k:r[k]["f1"])
    fig,ax=plt.subplots(1,2,figsize=(9,3.6))
    for a,k in zip(ax,[best,"Logistic Regression"]):
        ConfusionMatrixDisplay(np.array(r[k]["cm"]),display_labels=["Tidak lulus","Lulus"]).plot(ax=a,colorbar=False,cmap="Blues");a.set_title(f"{k}\n({tag})",fontsize=9)
    plt.tight_layout();plt.savefig(f"fig/cm_{tag}.png",dpi=160);plt.close()
# feature importance skenario B (RF)
rf=R["B_tanpa_G1G2"]["Random Forest"]["_est"]
names=rf.named_steps["p"].get_feature_names_out(); imp=pd.Series(rf.named_steps["m"].feature_importances_,index=[n.split("__")[1] for n in names]).sort_values(ascending=False).head(10)
out["imp_B"]=imp.round(4).to_dict()
imp[::-1].plot.barh(figsize=(6,3.8),color="#2f5d8a");plt.title("10 fitur terpenting Random Forest (skenario B)");plt.tight_layout();plt.savefig("fig/importance_B.png",dpi=160);plt.close()
# bar perbandingan F1
fig,ax=plt.subplots(figsize=(8,3.6));w=0.27
for i,t in enumerate(R):
    ax.bar(np.arange(4)+i*w,[R[t][k]["f1"] for k in R[t]],w,label=t)
ax.set_xticks(np.arange(4)+w);ax.set_xticklabels(list(R["A_dengan_G1G2"]),fontsize=8);ax.set_ylabel("F1-Score (test)");ax.set_ylim(0.5,1);ax.legend(fontsize=7);plt.tight_layout();plt.savefig("fig/banding_f1.png",dpi=160);plt.close()
# baseline mayoritas
out["baseline_acc"]=round(max(df.lulus.mean(),1-df.lulus.mean()),4)
for t in R:
    for k in R[t]: R[t][k].pop("_est")
out["R"]=R
out["env"]=dict(py=platform.python_version(),sk=sklearn.__version__,pd=pd.__version__,np=np.__version__,mpl=matplotlib.__version__,os=platform.platform())
json.dump(out,open("hasil.json","w"),indent=1)
print(json.dumps(out,indent=1))
