#!/usr/bin/env python
# coding: utf-8

# In[5]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

y_col = "TenYearCHD" # 0/1 target
test_p = 0.20 # test size
val_p = 0.20 # split out of train
lr=0.01 # learning rate
it=10000 #number of iterations
l2=1e-2 # for L2 regularization
pos_w=2.0 # class weight for y=1 in loss/grad
min_var=1e-4 # drop near-const cols
thr_mode="f1" # f1 or fbeta
beta=1.5 # used if thr_mode=fbeta

#sigmoid function
def sig(x): 
    return 1.0/(1.0+np.exp(-x))

def split_strat(X, y, p):
    #p is the fraction used for stratified split
    i1=np.where(y==1)[0]
    i0=np.where(y==0)[0]
    r=np.random.RandomState(42)
    r.shuffle(i1)
    r.shuffle(i0)
    k1=int(len(i1)*(1.0-p))
    k0=int(len(i0)*(1.0-p))
    tr=np.concatenate([i1[:k1],i0[:k0]])
    te=np.concatenate([i1[k1:],i0[k0:]])
    r.shuffle(tr)
    r.shuffle(te)
    return X[tr],X[te],y[tr],y[te]

def split_strat2(X,y,p): # train/test/val splits, stratified twice
    X_tr,X_te,y_tr,y_te=split_strat(X,y,p) #1st stratified split
    X_tr2,X_va,y_tr2,y_va=split_strat(X_tr, y_tr, val_p) #validation and training dataset
    return X_tr2,X_va,X_te,y_tr2,y_va,y_te 

def up_balance(X,y):
    #helper function used in case there are very few positive class rows in the training dataset
    i1=np.where(y==1)[0]
    i0=np.where(y==0)[0]
    if len(i1)==0: 
        return X, y
    mul=int(len(i0)/max(1,len(i1)))-1
    if mul<1: 
        return X,y
    add=np.repeat(i1, mul)
    return np.vstack([X, X[add]]),np.concatenate([y, y[add]])

def loss(y,p,w,l2):
    q=np.clip(p, 1e-9, 1-1e-9)
    cw=np.where(y==1, pos_w, 1.0)
    ce=-(y*np.log(q)+(1-y)*np.log(1-q)) #calculating the log loss
    l=np.mean(cw*ce)+0.5*l2*np.mean(w*w) # computing the weighted average cross-entropy loss + L2 regularization penalty
    return l

def fit(X,y,lr,it,l2):
    n,d=X.shape #n and d are number of samples and features respectively
    w=np.zeros(d) #initializing weight vectors with 0
    ls=[] # to store loss values during training
    for t in range(it):
        z=X.dot(w)
        p=sig(z)
        cw=np.where(y==1,pos_w,1.0)
        g=(X.T.dot((p-y)*cw))/n+l2*w #computing gradient
        w=w-lr*g #updating
        if (t%50)==0:
            ls.append(loss(y,sig(X.dot(w)),w,l2)) #record loss after every 50 iterations
    return w, np.array(ls)

def predp(X,w): 
    return sig(X.dot(w)) #computing predicted probability

def predc(p,thr): 
    return (p>=thr).astype(int) #convert probabilty into 0 or 1

def cm(y,yhat):
    tp=int(((y==1)&(yhat==1)).sum()) #true positive
    tn=int(((y==0)&(yhat==0)).sum()) #true negative
    fp=int(((y==0)&(yhat==1)).sum()) #false positive
    fn=int(((y==1)&(yhat==0)).sum()) #false negative
    return tn,fp,fn,tp

def metr(y,yhat,proba): #return the metrics
    tn,fp,fn,tp=cm(y,yhat) #yhat is the predicted value
    acc=(tn+tp)/float(len(y))
    if (tp+fp==0): pre=0.0
    else: pre=tp/float(tp+fp)
    if (tp+fn==0): rec=0.0
    else: rec=tp/float(tp+fn)
    if (pre+rec==0): f1=0.0
    else: f1=2.0*pre*rec/(pre+rec)
    mse=float(np.mean((proba-y)**2))
    q=np.clip(proba, 1e-9, 1-1e-9)
    ll=-float(np.mean(y*np.log(q)+(1-y)*np.log(1-q))) #log loss computation
    return acc,pre,rec,f1,mse,ll,(tn,fp,fn,tp)

#consider balance of precision and recall, hence consider f1 score
def best_thrf1(y,p):
    ths = np.linspace(0.05, 0.95, 1080) #candidates for threshold
    bt, bv = 0.5, -1.0
    for t in ths:
        yhat=(p>=t).astype(int) #converting probability into binary classes
        tn,fp,fn,tp=cm(y,yhat)
        if (tp+fp==0 or tp+fn==0): v=0.0
        else:v=2.0*tp/(2.0*tp+fp+fn)#f1 from counts
        if v>bv:
            bv,bt=v,t #updating 
    return bt, bv

def roc(y,p):
    #ROC points
    th=np.linspace(0.0,1.0,101)
    tpr2=[] #true positive rate array
    fpr2=[] #false positive rate array
    for t in th:
        yhat=(p>=t).astype(int)
        tn,fp,fn,tp=cm(y,yhat)
        #true positive rate
        if (tp+fn==0): tpr2.append(0.0) 
        else: tpr2.append(tp/float(tp+fn))
        # false positive rate
        if (fp+tn==0): fpr2.append(0.0)
        else: fpr2.append(fp/float(fp+tn))
    return np.array(fpr2),np.array(tpr2) #used for plotting the curve

#returns recall and precision array used for plotting
def pr_curve(y, proba):
    th=np.linspace(0.0,1.0,101)
    r=[] #recall array
    p=[] #precision array
    for t in th:
        yhat=(proba>=t).astype(int)
        tn,fp,fn,tp=cm(y,yhat)
        if (tp+fp)==0: pre=0.0
        else:pre= tp/float(tp+fp)
        if (tp+fn)==0:rec=0.0
        else:rec= tp/float(tp+fn)
        r.append(rec)
        p.append(pre)
    return np.array(r),np.array(p)

#loading the data
df=pd.read_csv("framingham.csv")
#data exploration
print("Data Exploration:")
print("shape:", df.shape)
print(df.head(11))
print(df.info())
print()


# In[6]:


#handling missing values
for c in df.columns:
    if df[c].dtype=="O":
        if df[c].isna().any():
            m=df[c].mode()
            df[c]=df[c].fillna(m[0] if len(m)>0 else "unk")
    else:
        if df[c].isna().any():
            df[c]=df[c].fillna(df[c].mean())

#encoding categories
obj=[]
for c in df.columns:
    if df[c].dtype=="O": obj+=c;
if len(obj)>0:
    df=pd.get_dummies(df, columns=obj, drop_first=True)

if y_col not in df.columns:
    raise ValueError("y_col not in data")

#obtaining feature and target columns
y=df[y_col].values.astype(float)
X=df.drop(columns=[y_col]).values.astype(float)

# add bias
X=np.hstack([np.ones((X.shape[0],1)), X])

#scaling
mx=X[:,1:].mean(axis=0)
sx=X[:,1:].std(axis=0)
sx[sx==0]=1.0
X[:,1:]=(X[:,1:]-mx)/sx

#stratified split
X_tr,X_va,X_te,y_tr,y_va,y_te=split_strat2(X,y,test_p)

#balancing training data
X_tr,y_tr=up_balance(X_tr,y_tr)

#training the data
w,Ls=fit(X_tr,y_tr,lr,it,l2)

#choosing the threshold
p_va=predp(X_va, w)
t_opt,f1_val=best_thrf1(y_va,p_va)
print("t_opt:",round(float(t_opt),3), "val_F1:", round(float(f1_val),4))

#for test dataset
p_te=predp(X_te,w)
yhat_te=predc(p_te,t_opt)

#getting the metrics
acc,pre,rec,f1,mse,ll,mat=metr(y_te,yhat_te,p_te)
tn,fp,fn,tp=mat

print("Test:")
print("accuracy:", round(acc,4))
print("precision:", round(pre,4))
print("recall:", round(rec,4))
print("f1 score:", round(f1,4))
print("mse:", round(mse,6))
print("logloss:", round(ll,6))
print("conf mat [[tn, fp],[fn, tp]] =",[[tn, fp],[fn, tp]])

#plotting 
plt.figure()
plt.plot(np.arange(len(Ls))*50,Ls)
plt.xlabel("iter")
plt.ylabel("train loss")
plt.title("loss")
plt.tight_layout()
plt.show()

# PR and ROC (for the test dataset)
r,p=pr_curve(y_te, p_te)# r=recall, p=precision
plt.figure()
plt.plot(r, p)
plt.xlabel("recall")
plt.ylabel("precision")
#this is used to visualize the balance between precision and recall
plt.title("PR (for test dataset)")
plt.tight_layout()
plt.show()

fpr,tpr=roc(y_te,p_te)
plt.figure()
plt.plot(fpr, tpr)
plt.plot([0,1],[0,1],'-')
plt.xlabel("FPR-false positive rate")
plt.ylabel("TPR-true positive rate")
plt.title("ROC (for test dataset)")
plt.tight_layout()
plt.show()

# Prec/Rec vs threshold (test)
ths=np.linspace(0.01,0.99,999)
ps=[]
rs=[]
f1_list=[]
for t in ths:
    yh=(p_te>=t).astype(int)
    tn,fp,fn,tp=cm(y_te, yh)
    #pre = 0.0 if (tp+fp)==0 else tp/float(tp+fp)
    if (tp+fp==0): pre=0.0
    else: pre=tp/float(tp+fp)
    #rec = 0.0 if (tp+fn)==0 else tp/float(tp+fn)
    if (tp+fn==0): rec=0.0
    else:rec=tp/float(tp+fn)
    ps.append(pre)
    rs.append(rec)
    #f1_list.append(0.0 if (pre+rec)==0 else 2.0*pre*rec/(pre+rec))
    if (pre+rec==0): f1_list.append(0.0)
    else: f1_list.append(2.0*pre*rec/(pre+rec))
plt.figure()
plt.plot(ths,ps,label="prec")
plt.plot(ths,rs,label="rec")
plt.plot(ths,f1_list,label="f1")
plt.axvline(t_opt,linestyle='-')
plt.legend()
plt.xlabel("thr")
plt.ylabel("score")
plt.title("prec/rec/f1 vs thr (test)")
plt.tight_layout()
plt.show()


# In[ ]:




