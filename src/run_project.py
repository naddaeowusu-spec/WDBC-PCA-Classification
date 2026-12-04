"""CISC 5800 final project: PCA and breast tumor classification.
Run: python run_project.py --input /path/to/breast_cancer_wisconsin_diagnostic.xlsx
Dependencies: pandas, openpyxl, numpy, scikit-learn, matplotlib, joblib
"""
from pathlib import Path
import argparse, csv, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score)

ROOT = Path(__file__).resolve().parent

def load_data(path):
    """Read the supplied workbook without any specialized spreadsheet package."""
    df = pd.read_excel(path, sheet_name='WDBC Data', engine='openpyxl')
    expected_first_cols = ['id', 'diagnosis']
    assert df.shape == (569, 32), f'Unexpected workbook shape: {df.shape}'
    assert df.columns[:2].tolist() == expected_first_cols, 'Unexpected dataset schema'
    assert df['id'].nunique() == 569, 'Duplicate sample IDs'
    assert set(df['diagnosis']) == {'M', 'B'}, 'Unexpected diagnosis values'
    X = df.iloc[:, 2:].to_numpy(dtype=float)
    assert X.shape == (569, 30)
    assert np.isfinite(X).all(), 'Missing or infinite numeric values'
    y = (df['diagnosis'] == 'M').astype(int).to_numpy()
    return X, y, df.columns[2:].tolist()

def metrics(y, pred, scores):
    tn, fp, fn, tp = confusion_matrix(y,pred, labels=[0,1]).ravel()
    return {'accuracy':accuracy_score(y,pred),'sensitivity':recall_score(y,pred,zero_division=0),
            'specificity':tn/(tn+fp),'precision':precision_score(y,pred,zero_division=0),
            'f1':f1_score(y,pred,zero_division=0),'roc_auc':roc_auc_score(y,scores),
            'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def main(path):
    (ROOT/'figures').mkdir(parents=True, exist_ok=True)
    X,y,feature_names=load_data(path)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.20,random_state=42,stratify=y)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    configs=[('Logistic regression',LogisticRegression(max_iter=10000,random_state=42),{'clf__C':[.01,.1,1,10,100]}),
             ('Linear SVM',SVC(kernel='linear'),{'clf__C':[.01,.1,1,10,100]}),
             ('RBF SVM',SVC(kernel='rbf'),{'clf__C':[.01,.1,1,10,100], 'clf__gamma':['scale',.001,.01,.1,1]})]
    results=[]; rocs=[]; fitted={}
    majority=DummyClassifier(strategy='most_frequent').fit(Xtr,ytr)
    baseline_pred=majority.predict(Xte)
    # AUC for constant-score baseline is 0.5; 'predict_proba' class order is [0,1]
    results.append({'model':'Majority-class baseline','pca':'No','components':30,'cv_auc':None,
                    'best_params':{},'fit_seconds':None,'predict_seconds':None,
                    **metrics(yte,baseline_pred,majority.predict_proba(Xte)[:,1])})
    for name,clf,grid in configs:
        for pca in (False, True):
            steps=[('scale',StandardScaler())]
            if pca: steps.append(('pca',PCA(svd_solver='full')))
            steps.append(('clf',clf))
            params=dict(grid)
            if pca: params['pca__n_components']=[.90,.95,.99]
            search=GridSearchCV(Pipeline(steps),params,scoring='roc_auc',cv=cv,n_jobs=-1,refit=True,error_score='raise')
            start=time.perf_counter();search.fit(Xtr,ytr);fit_sec=time.perf_counter()-start
            start=time.perf_counter()
            pred=search.predict(Xte)
            scores=search.decision_function(Xte) if hasattr(search,'decision_function') else search.predict_proba(Xte)[:,1]
            pred_sec=time.perf_counter()-start
            components=int(search.best_estimator_.named_steps['pca'].n_components_) if pca else 30
            record={'model':name,'pca':'Yes' if pca else 'No','components':components,
                    'cv_auc':search.best_score_,'best_params':search.best_params_,
                    'fit_seconds':fit_sec,'predict_seconds':pred_sec,**metrics(yte,pred,scores)}
            results.append(record)
            fpr,tpr,_=roc_curve(yte,scores)
            rocs.append((f'{name} ({"PCA" if pca else "no PCA"})',fpr,tpr,record['roc_auc']))
            fitted[(name,pca)]=search.best_estimator_
            print(name,pca,'CV AUC',round(search.best_score_,4),'test AUC',round(record['roc_auc'],4),'sensitivity',round(record['sensitivity'],4),flush=True)
    (ROOT/'results.json').write_text(json.dumps({'dataset':{'n':len(y),'malignant':int(y.sum()),'benign':int((1-y).sum()),'features':len(feature_names),
                'train_n':len(ytr),'test_n':len(yte),'train_malignant':int(ytr.sum()),'test_malignant':int(yte.sum())},
                'methods':{'seed':42,'test_size':.2,'stratification':True,'cv':'5-fold shuffled stratified','primary_tuning':'ROC-AUC','positive_class':'malignant (M) = 1'},
                'models':results},indent=2))
    fields=['model','pca','components','cv_auc','accuracy','sensitivity','specificity','precision','f1','roc_auc','tn','fp','fn','tp','fit_seconds','predict_seconds','best_params']
    with open(ROOT/'model_comparison.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(results)
    plt.figure(figsize=(9,6))
    for title,fpr,tpr,auc in rocs: plt.plot(fpr,tpr,label=f'{title}: AUC={auc:.3f}',linewidth=1.8)
    plt.plot([0,1],[0,1],'k--',alpha=.45,label='Chance')
    plt.xlabel('False positive rate');plt.ylabel('True positive rate (malignant sensitivity)')
    plt.title('Untouched test-set ROC curves');plt.legend(fontsize=8,loc='lower right');plt.tight_layout();plt.savefig(ROOT/'figures'/'roc_curves.png',dpi=170);plt.close()
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for ax,entry in zip(axes.flat,results[1:]):
        mat=np.array([[entry['tn'],entry['fp']],[entry['fn'],entry['tp']]])
        ax.imshow(mat,cmap='Blues');ax.set_title(f"{entry['model']} | PCA: {entry['pca']}",fontsize=10)
        for (i,j),val in np.ndenumerate(mat):ax.text(j,i,str(val),ha='center',va='center',fontsize=15,color='white' if val > mat.max()/2 else 'black')
        ax.set_xticks([0,1],['Benign','Malignant']);ax.set_yticks([0,1],['Benign','Malignant']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual')
    fig.suptitle('Test-set confusion matrices (malignant is positive)');fig.tight_layout();fig.savefig(ROOT/'figures'/'confusion_matrices.png',dpi=170);plt.close(fig)
    scaler=StandardScaler().fit(Xtr)
    pca_full=PCA().fit(scaler.transform(Xtr))
    plt.figure(figsize=(8,5));plt.plot(np.arange(1,31),np.cumsum(pca_full.explained_variance_ratio_),marker='o',markersize=3)
    for level in [.90,.95,.99]:plt.axhline(level,linestyle='--',alpha=.6,label=f'{level:.0%} variance')
    plt.xlabel('Number of principal components');plt.ylabel('Cumulative explained variance');plt.title('PCA fitted on training data only');plt.legend();plt.tight_layout();plt.savefig(ROOT/'figures'/'pca_variance.png',dpi=170);plt.close()
    # Use train-only transformation for an honest exploratory PCA projection.
    two=PCA(n_components=2).fit_transform(scaler.transform(Xtr))
    plt.figure(figsize=(8,5))
    for value,label in [(0,'Benign'),(1,'Malignant')]:
        s=two[ytr==value];plt.scatter(s[:,0],s[:,1],alpha=.65,s=18,label=label)
    plt.xlabel('PC1');plt.ylabel('PC2');plt.title('Training-set tumors projected onto first two PCs');plt.legend();plt.tight_layout();plt.savefig(ROOT/'figures'/'pca_scatter.png',dpi=170);plt.close()
    print('Saved results in',ROOT,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default=str(ROOT/'breast_cancer_wisconsin_diagnostic.xlsx'));args=p.parse_args();main(args.input)
