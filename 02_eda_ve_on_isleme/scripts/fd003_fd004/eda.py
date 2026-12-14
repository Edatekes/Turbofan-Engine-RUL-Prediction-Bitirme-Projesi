"""Descriptive FD003/FD004 EDA. These global-train fits MUST NOT feed CV."""
import sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
os.environ['MPLBACKEND']='Agg';os.environ.setdefault('MPLCONFIGDIR','/tmp/fd002-mpl')
from fd003_fd004.pipeline import *
import argparse
parser=argparse.ArgumentParser();parser.add_argument("--subset",choices=["FD003","FD004"],required=True)
SUBSET=parser.parse_args().subset
NCOND=1 if SUBSET=="FD003" else 6
from scipy.stats import wasserstein_distance,ks_2samp
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

OUT=ROOT/f'results/{SUBSET.lower()}/eda';REPORT=ROOT/f'reports/{SUBSET.lower()}/eda_details.md'
def csv(name,df):df.to_csv(OUT/f'{name}.csv',index=False)
def figsave(name,fig):fig.tight_layout();fig.savefig(OUT/f'{name}.png',dpi=140);plt.close(fig)

def correlations(df,stage):
    rows=[]
    for c in ['all',*range(NCOND)]:
        g=df if c=='all' else df[df.condition==c]
        for s in SENSORS:
            variable=g[s].nunique()>1 and g[s].std(ddof=0)>1e-8
            rows.append(dict(stage=stage,condition=c,sensor=s,rows=len(g),
                pearson=g[s].corr(g.RUL_raw,method='pearson') if variable else np.nan,
                spearman=g[s].corr(g.RUL_raw,method='spearman') if variable else np.nan,
                pearson_cap125=g[s].corr(g.RUL_125,method='pearson') if variable else np.nan,
                spearman_cap125=g[s].corr(g.RUL_125,method='spearman') if variable else np.nan))
    return pd.DataFrame(rows)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=load_subset(SUBSET);test=load_subset(SUBSET,'test',labels=False)
    models={m:processor(m).fit(train) for m in methods(SUBSET)}
    cp=models[methods(SUBSET)[0]];train['condition']=cp.conditions(train);test['condition']=cp.conditions(test)
    normalized={m:(p.transform(train),p.transform(test)) for m,p in models.items()}
    for method,p in models.items():save_json(OUT/f'EDA_ONLY_{method}_fit.json',p.state())
    sizes=[]
    for split,df in [('train',train),('test',test)]:
        g=df.groupby(U)[T].max().rename('observed_cycles').reset_index();g['split']=split;g['is_complete_lifetime']=split=='train';sizes.append(g)
    sizes=pd.concat(sizes,ignore_index=True);csv('engine_lengths',sizes)
    short=sizes[(sizes.split=='test')&(sizes.observed_cycles<40)].copy();csv('short_test_engines',short)
    counts=[];occupancy=[];trans=[];matrices={}
    for split,df in [('train',train),('test',test)]:
        for c,g in df.groupby('condition'):
            counts.append(dict(split=split,condition=int(c),rows=len(g),fraction=len(g)/len(df),engines=g[U].nunique()))
        mat=np.zeros((NCOND,NCOND),dtype=int)
        for u,g in df.groupby(U):
            cc=g.condition.to_numpy();np.add.at(mat,(cc[:-1],cc[1:]),1)
            changes=int(np.sum(cc[1:]!=cc[:-1]));trans.append(dict(split=split,unit_number=int(u),transitions=changes,
                adjacent_pairs=len(g)-1,transition_rate=changes/(len(g)-1),conditions_seen=len(np.unique(cc))))
            for c in range(NCOND):occupancy.append(dict(split=split,unit_number=int(u),condition=c,count=int(sum(cc==c)),fraction=float(np.mean(cc==c))))
        matrices[split]=mat
        csv(f'{split}_transition_matrix',pd.DataFrame(mat,columns=[f'to_{c}' for c in range(NCOND)]).assign(from_condition=range(NCOND)))
    counts=pd.DataFrame(counts);occ=pd.DataFrame(occupancy);trans=pd.DataFrame(trans)
    csv('condition_counts',counts);csv('engine_condition_frequencies',occ);csv('engine_transition_rates',trans)
    csv('condition_centers',pd.DataFrame(cp.centers,columns=SETTINGS).assign(condition=range(NCOND)))
    csv('operation_summary',pd.concat([df[SETTINGS].describe().T.reset_index().rename(columns={'index':'setting'}).assign(split=s) for s,df in [('train',train),('test',test)]]))
    stages={'raw':(train,test),**normalized};variance=[];corr=[];shifts=[]
    for stage,(a,b) in stages.items():
        corr.append(correlations(a,stage))
        for split,df in [('train',a),('test',b)]:
            for c in ['all',*range(NCOND)]:
                g=df if c=='all' else df[df.condition==c]
                for s in SENSORS:variance.append(dict(stage=stage,split=split,condition=c,sensor=s,
                    rows=len(g),mean=g[s].mean(),variance=g[s].var(ddof=0),std=g[s].std(ddof=0),unique=g[s].nunique()))
        for c in ['all',*range(NCOND)]:
            aa=a if c=='all' else a[a.condition==c];bb=b if c=='all' else b[b.condition==c]
            for s in SENSORS:
                sd=aa[s].std(ddof=0)
                shifts.append(dict(stage=stage,condition=c,sensor=s,train_mean=aa[s].mean(),test_mean=bb[s].mean(),
                    mean_shift_over_train_sd=(bb[s].mean()-aa[s].mean())/sd if sd>1e-8 else np.nan,
                    wasserstein=wasserstein_distance(aa[s],bb[s]),ks_statistic=ks_2samp(aa[s],bb[s]).statistic))
    corr=pd.concat(corr,ignore_index=True);var=pd.DataFrame(variance)
    csv('sensor_correlations',corr);csv('sensor_variances',var);csv('train_test_sensor_shift',pd.DataFrame(shifts))
    settingsshift=[]
    for s in SETTINGS:settingsshift.append(dict(setting=s,ks_statistic=ks_2samp(train[s],test[s]).statistic,
        wasserstein=wasserstein_distance(train[s],test[s])))
    csv('train_test_operation_shift',pd.DataFrame(settingsshift))
    # Within-engine+condition centered associations: supplementary descriptive check.
    within=[]
    for c,g in train.groupby('condition'):
        centered=g[SENSORS+['RUL_raw']]-g.groupby(U)[SENSORS+['RUL_raw']].transform('mean')
        for s in SENSORS:within.append(dict(condition=int(c),sensor=s,pearson_within_engine=centered[s].corr(centered.RUL_raw) if centered[s].std()>1e-8 else np.nan))
    csv('within_engine_condition_correlations',pd.DataFrame(within))
    threshold=0.;test_distance=np.zeros(len(test));sil=None
    if NCOND==6:
        train_distance=cp.distance(train);test_distance=cp.distance(test)
        threshold=float(np.quantile(train_distance,.999))
        csv('test_condition_distances',test[[U,T,'condition']].assign(distance=test_distance,above_train_q999=test_distance>threshold))
        from sklearn.metrics import silhouette_score
        with threadpool_limits(limits=1):sil=float(silhouette_score(cp.settings_scaler.transform(train[SETTINGS]),train.condition,sample_size=3000,random_state=42))
    # Plots
    fig,ax=plt.subplots(figsize=(9,4))
    for s in ['train','test']:ax.hist(sizes.loc[sizes.split==s,'observed_cycles'],bins=30,alpha=.5,label=s)
    ax.set(xlabel='Observed cycles (test is truncated)',ylabel='Engines');ax.legend();figsave('01_engine_lengths',fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,s in zip(axs,SETTINGS):
        ax.hist(train[s],bins=35,alpha=.5,density=True,label='train');ax.hist(test[s],bins=35,alpha=.5,density=True,label='test');ax.set_title(s);ax.legend()
    figsave('02_operating_settings',fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for j,(split,df) in enumerate([('train',train),('test',test)]):
        g=counts[counts.split==split];axs[0].bar(g.condition+j*.35,g.fraction,width=.35,label=split)
    axs[0].legend();axs[0].set_title('Condition occupancy')
    pivot=occ[occ.split=='train'].pivot(index=U,columns='condition',values='fraction')
    im=axs[1].imshow(pivot,aspect='auto');axs[1].set_title('Train engine x condition frequency');fig.colorbar(im,ax=axs[1]);figsave('03_conditions',fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for ax,(split,m) in zip(axs,matrices.items()):
        pp=m/m.sum(axis=1,keepdims=True);im=ax.imshow(pp,vmin=0,vmax=1);ax.set_title(f'{split} consecutive-cycle transitions');ax.set(xlabel='Next condition',ylabel='Current condition');fig.colorbar(im,ax=ax)
    figsave('04_transitions',fig)
    fig,ax=plt.subplots(figsize=(12,4))
    for c in ['all',*range(NCOND)]:
        g=var[(var.stage=='raw')&(var.split=='train')&(var.condition==c)].set_index('sensor').loc[SENSORS]
        ax.plot(range(1,22),np.maximum(g.variance,1e-16),label=str(c))
    ax.set_yscale('log');ax.set(xlabel='Sensor',ylabel='Population variance');ax.legend(ncol=7);figsave('05_sensor_variances',fig)
    fig,axs=plt.subplots(1,len(stages),figsize=(5*len(stages),5))
    for ax,stage in zip(axs,stages):
        g=corr[corr.stage==stage].pivot(index='sensor',columns='condition',values='spearman').reindex(SENSORS)
        # Mixed numeric/string condition columns get explicit stable ordering.
        g=g.reindex(columns=['all',*range(NCOND)])
        im=ax.imshow(g.to_numpy(float),vmin=-1,vmax=1,cmap='coolwarm',aspect='auto');ax.set_title(stage);ax.set_xticks(range(NCOND+1),['all',*range(NCOND)]);ax.set_yticks(range(21),SENSORS);fig.colorbar(im,ax=ax)
    figsave('06_spearman_correlations',fig)
    fig,axs=plt.subplots(len(stages),1,figsize=(12,3*len(stages)),sharex=True)
    for ax,(stage,(a,b)) in zip(axs,stages.items()):
        g=a[a[U]==1];ax.scatter(g[T],g.sensor_11,c=g.condition,s=10,cmap='tab10');ax.set_ylabel(stage+' sensor11')
    axs[-1].set_xlabel('Engine1 chronological cycle');figsave('07_before_after_engine1',fig)
    fig,axs=plt.subplots(1,len(stages),figsize=(5*len(stages),4))
    for ax,(stage,(a,b)) in zip(axs,stages.items()):
        ax.hist(a.sensor_11,bins=50,density=True,alpha=.5,label='train');ax.hist(b.sensor_11,bins=50,density=True,alpha=.5,label='test');ax.set_title(stage+' sensor11');ax.legend()
    figsave('08_train_test_normalized',fig)
    summary=dict(train_rows=len(train),train_engines=train[U].nunique(),test_rows=len(test),test_engines=test[U].nunique(),
        train_lifetime_min=int(train.groupby(U)[T].max().min()),train_lifetime_max=int(train.groupby(U)[T].max().max()),
        short_test_engines=short[U].tolist(),train_silhouette=sil,constant_candidates=cp.constant_candidates,
        mean_engine_transition_rate_train=float(trans[trans.split=='train'].transition_rate.mean()),
        mean_engine_transition_rate_test=float(trans[trans.split=='test'].transition_rate.mean()),
        test_above_training_distance_q999=int(sum(test_distance>threshold)),distance_threshold=threshold,
        source_hashes={name:FILE_SHA256[name] for name in [f'train_{SUBSET}.txt',f'test_{SUBSET}.txt']},
        eda_only=True,global_eda_fits_not_for_cv=True,official_test_labels_used=False)
    # Convert numpy scalar counts for JSON.
    for k,v in summary.items():
        if isinstance(v,np.integer):summary[k]=int(v)
    save_json(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
