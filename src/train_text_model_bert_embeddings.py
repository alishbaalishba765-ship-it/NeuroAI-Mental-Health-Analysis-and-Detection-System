"NEUROSHIFT - BERT embeddings + participant-level classifier."""
import os, random, pickle
import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.pipeline import Pipeline

SEED=42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

SRC_DIR=os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT=os.path.dirname(SRC_DIR)
FEATURES_DIR=os.path.join(PROJECT_ROOT,"dataset","extracted_features")
INPUT_PATH=os.path.join(FEATURES_DIR,"text_chunks.csv")
MODEL_DIR=os.path.join(PROJECT_ROOT,"models"); os.makedirs(MODEL_DIR,exist_ok=True)
MODEL_OUTPUT_PATH=os.path.join(MODEL_DIR,"text_bert_embeddings_best.pkl")
EMBEDDINGS_OUTPUT_PATH=os.path.join(FEATURES_DIR,"participant_bert_embeddings.csv")
RESULTS_OUTPUT_PATH=os.path.join(FEATURES_DIR,"text_bert_embeddings_cv_results.csv")

MODEL_NAME="bert-base-uncased"
MAX_LEN=256
BATCH_SIZE=8
N_FOLDS=5
INNER_FOLDS=3
CLASSIFIER_C=0.5
MAX_ITER=2000
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\n"+"="*80); print("NEUROSHIFT - BERT EMBEDDINGS + PARTICIPANT-LEVEL CLASSIFIER"); print("="*80)
print(f"\nDevice: {DEVICE}")
if not os.path.exists(INPUT_PATH): raise FileNotFoundError(f"Could not find:\n{INPUT_PATH}")
df=pd.read_csv(INPUT_PATH)
print(f"\nTotal chunks: {len(df)}")
print(f"Unique participants: {df['Participant_ID'].nunique()}")
required=["Participant_ID","Chunk_Text","PHQ8_Binary"]
for c in required:
    if c not in df.columns: raise ValueError(f"Missing required column: {c}")
    print(f"[OK] {c}")

df["Participant_ID"]=df["Participant_ID"].astype(str).str.strip()
df["Chunk_Text"]=df["Chunk_Text"].fillna("").astype(str).str.strip()
df["PHQ8_Binary"]=pd.to_numeric(df["PHQ8_Binary"],errors="coerce")
df=df.dropna(subset=["Participant_ID","PHQ8_Binary"]).copy()
df["PHQ8_Binary"]=df["PHQ8_Binary"].astype(int)
df=df[df["PHQ8_Binary"].isin([0,1])]
df=df[df["Chunk_Text"].str.len()>0].reset_index(drop=True)
print(f"Usable chunks: {len(df)}")

label_check=df.groupby("Participant_ID")["PHQ8_Binary"].nunique()
if (label_check>1).any(): raise ValueError("A participant has inconsistent PHQ8_Binary labels.")
pt=(df.groupby("Participant_ID").agg(label=("PHQ8_Binary","first"),n_chunks=("Chunk_Text","count")).reset_index())
pt["label"]=pt["label"].astype(int)
print(f"Participants: {len(pt)}")
print(f"Non-depressed: {(pt.label==0).sum()}")
print(f"Depressed: {(pt.label==1).sum()}")

print("\n"+"="*80); print("Loading pretrained BERT"); print("="*80)
tokenizer=BertTokenizer.from_pretrained(MODEL_NAME)
bert=BertModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()
for p in bert.parameters(): p.requires_grad=False


def mean_pool(hidden,mask):
    m=mask.unsqueeze(-1).expand(hidden.size()).float()
    return (hidden*m).sum(1)/m.sum(1).clamp(min=1e-9)


def encode_texts(texts):
    out=[]
    for start in range(0,len(texts),BATCH_SIZE):
        batch=texts[start:start+BATCH_SIZE]
        enc=tokenizer(batch,padding=True,truncation=True,max_length=MAX_LEN,return_tensors="pt")
        enc={k:v.to(DEVICE) for k,v in enc.items()}
        with torch.no_grad(): emb=mean_pool(bert(**enc).last_hidden_state,enc["attention_mask"])
        out.append(emb.cpu().numpy().astype(np.float32))
        done=min(start+BATCH_SIZE,len(texts))
        if done==len(texts) or done%(BATCH_SIZE*10)==0: print(f"    Embedded {done}/{len(texts)} chunks")
    return np.vstack(out)

print("\nGenerating chunk embeddings...")
chunk_embeddings=encode_texts(df["Chunk_Text"].tolist())
ids=pt["Participant_ID"].tolist(); y=pt["label"].to_numpy()
participant_embeddings=[]
for pid in ids:
    idx=np.where(df["Participant_ID"].values==pid)[0]
    participant_embeddings.append(chunk_embeddings[idx].mean(axis=0))
X=np.vstack(participant_embeddings).astype(np.float32)
print("Participant embedding shape:",X.shape)

emb_df=pd.DataFrame(X,columns=[f"bert_dim_{i}" for i in range(X.shape[1])])
emb_df.insert(0,"Participant_ID",ids); emb_df["PHQ8_Binary"]=y
emb_df.to_csv(EMBEDDINGS_OUTPUT_PATH,index=False)
print("Participant embeddings saved to:",EMBEDDINGS_OUTPUT_PATH)


def classifier():
    return Pipeline([("scaler",StandardScaler()),("classifier",LogisticRegression(C=CLASSIFIER_C,class_weight="balanced",max_iter=MAX_ITER,solver="liblinear",random_state=SEED))])


def best_threshold(y_true,p):
    best_t,best_s=0.5,-1
    for t in np.arange(0.20,0.81,0.01):
        s=balanced_accuracy_score(y_true,(p>=t).astype(int))
        if s>best_s: best_s=float(s); best_t=float(t)
    return best_t


def training_threshold(Xtr,ytr):
    counts=np.bincount(ytr); n=min(INNER_FOLDS,int(counts.min()))
    if n<2: return 0.5
    cv=StratifiedKFold(n_splits=n,shuffle=True,random_state=SEED)
    oof=np.zeros(len(ytr))
    for a,b in cv.split(Xtr,ytr):
        m=classifier(); m.fit(Xtr[a],ytr[a]); oof[b]=m.predict_proba(Xtr[b])[:,1]
    return best_threshold(ytr,oof)

print("\n"+"="*80); print("PARTICIPANT-LEVEL 5-FOLD CV"); print("="*80)
cv=StratifiedKFold(n_splits=N_FOLDS,shuffle=True,random_state=SEED)
rows=[]; best_score=-np.inf; best_package=None
for fold,(tr,va) in enumerate(cv.split(X,y),1):
    print("\n"+"="*80); print(f"FOLD {fold}/{N_FOLDS}"); print("="*80)
    Xtr,Xv=X[tr],X[va]; ytr,yv=y[tr],y[va]
    print(f"Training participants: {len(tr)} | Validation participants: {len(va)}")
    print(f"Training class distribution: 0={(ytr==0).sum()}, 1={(ytr==1).sum()}")
    print(f"Validation class distribution: 0={(yv==0).sum()}, 1={(yv==1).sum()}")
    m=classifier(); m.fit(Xtr,ytr)
    threshold=training_threshold(Xtr,ytr)
    prob=m.predict_proba(Xv)[:,1]; pred=(prob>=threshold).astype(int)
    acc=accuracy_score(yv,pred); bal=balanced_accuracy_score(yv,pred)
    prec=precision_score(yv,pred,zero_division=0); rec=recall_score(yv,pred,zero_division=0); f1=f1_score(yv,pred,zero_division=0)
    macro=f1_score(yv,pred,average="macro",zero_division=0)
    auc=roc_auc_score(yv,prob)
    cm=confusion_matrix(yv,pred,labels=[0,1])
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {acc:.4f} | Balanced Accuracy: {bal:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
    print("Confusion Matrix:\n",cm)
    rows.append(dict(fold=fold,training_participants=len(tr),validation_participants=len(va),accuracy=acc,balanced_accuracy=bal,precision=prec,recall=rec,f1=f1,macro_f1=macro,roc_auc=auc,threshold=threshold,tn=int(cm[0,0]),fp=int(cm[0,1]),fn=int(cm[1,0]),tp=int(cm[1,1])))
    score=f1+bal
    if score>best_score:
        best_score=score
        best_package={"model":m,"threshold":threshold,"fold":fold,"bert_model_name":MODEL_NAME,"max_len":MAX_LEN,"embedding_method":"mean pooling BERT token embeddings per chunk, then mean pooling all participant chunks","classifier":"StandardScaler + class-weighted LogisticRegression","seed":SEED}
        print("New BEST TEXT MODEL.")

res=pd.DataFrame(rows)
print("\n"+"="*80); print("CROSS-VALIDATION SUMMARY"); print("="*80)
for metric in ["accuracy","balanced_accuracy","precision","recall","f1","macro_f1","roc_auc"]:
    print(f"{metric.upper():20s}: {res[metric].mean():.4f} +/- {res[metric].std():.4f}")
res.to_csv(RESULTS_OUTPUT_PATH,index=False)
with open(MODEL_OUTPUT_PATH,"wb") as f: pickle.dump(best_package,f)
print("\nCV results saved to:",RESULTS_OUTPUT_PATH)
print("Best model saved to:",MODEL_OUTPUT_PATH)
print("\nSTEP COMPLETED: BERT embeddings -> participant pooling -> class-weighted classifier -> participant-level CV -> threshold optimization")