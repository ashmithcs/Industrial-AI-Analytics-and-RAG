"""Analyse cyclone sensor data, operating states and one-hour forecasts.

All time features are causal. Offline event consolidation is retrospective and
is never used as a forecasting predictor. Intervals are [start, end).
"""
from __future__ import annotations
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.preprocessing import RobustScaler
from scipy.stats import fisher_exact
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'results'
PLOTS = BASE / 'plots'
SEED = 42
SENSORS = ['Cyclone_Inlet_Gas_Temp','Cyclone_Gas_Outlet_Temp','Cyclone_Material_Temp',
           'Cyclone_Outlet_Gas_draft','Cyclone_cone_draft','Cyclone_Inlet_Draft']
TEMPS, DRAFTS = SENSORS[:3], SENSORS[3:]
TARGET = SENSORS[0]
LOG = logging.getLogger('task1')
sns.set_theme(style='whitegrid', palette='colorblind', font_scale=.9)
plt.rcParams.update({'figure.dpi':120, 'savefig.dpi':180})


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(PLOTS / f'{name}.png', bbox_inches='tight')
    plt.close()


def runs(mask: pd.Series) -> pd.DataFrame:
    """Find consecutive true rows on the time grid; the end is exclusive."""
    values = mask.fillna(False).to_numpy(dtype=bool)
    # Padding closes runs that touch either end of the observation
    # window.
    edges = np.diff(np.r_[False, values, False].astype(int))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return pd.DataFrame({'start_time':mask.index[starts],
                         'end_time':mask.index[stops - 1] + pd.Timedelta(minutes=5),
                         'duration_minutes':(stops - starts)*5})


def prepare(path: Path, refresh_cache: bool = False) -> tuple[pd.DataFrame, dict]:
    """Treat sensor error text as missing and keep extreme numeric readings."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cache = RESULTS / 'raw_cache.parquet'
    cache_meta = RESULTS / 'raw_cache_metadata.json'
    # Reuse cached rows only when the source hash and dtype metadata
    # match.
    metadata = json.loads(cache_meta.read_text()) if cache_meta.exists() else {}
    if not refresh_cache and cache.exists() and metadata.get('sha256') == digest and 'source_dtypes' in metadata:
        raw = pd.read_parquet(cache)
    else:
        book = pd.ExcelFile(path)
        sheets = {s:list(book.parse(s, nrows=0).columns) for s in book.sheet_names}
        matches = [s for s,c in sheets.items() if set(['time',*SENSORS]).issubset(c)]
        if len(matches) != 1:
            raise ValueError(f'Expected one dataset sheet, found {matches}')
        source = book.parse(matches[0])
        metadata = {'sha256':digest, 'sheet':matches[0],
                    'source_dtypes':source.dtypes.astype(str).to_dict()}
        raw = source.astype('string')
        raw.to_parquet(cache,index=False)
        write_json(RESULTS/'workbook_schema.json',sheets)
        write_json(cache_meta,metadata)
    parsed = pd.to_datetime(raw['time'],errors='coerce')
    # Communication-status text is missing telemetry, not evidence of
    # machine downtime.
    numeric = raw[SENSORS].apply(pd.to_numeric,errors='coerce').astype('float64')
    invalid = raw[SENSORS].notna() & numeric.isna()
    invalid_tokens = {c:raw.loc[invalid[c],c].value_counts().to_dict() for c in SENSORS}
    numeric = numeric.replace([np.inf,-np.inf], np.nan)
    dq = {'source_rows':len(raw),'invalid_timestamps':int(parsed.isna().sum()),
          'raw_missing':raw[SENSORS].isna().sum().to_dict(),
          'nonnumeric_tokens':invalid_tokens,'source_dtypes':metadata['source_dtypes'],
          'duplicate_timestamps':int(parsed.dropna().duplicated().sum()),
          'timezone':'Unspecified in source; naive source-clock timestamps retained; no UTC conversion.',
          'units':'Not supplied; figures use recorded sensor units. No pressure unit conversion inferred.'}
    numeric.index = pd.DatetimeIndex(parsed, name='time')
    numeric = numeric.loc[numeric.index.notna()].sort_index()
    # Median duplicate reduction is explicit and does not change other
    # timestamps.
    numeric = numeric.groupby(level=0).median()
    intervals = numeric.index.to_series().diff().dt.total_seconds().div(60).dropna()
    dq['interval_counts_minutes'] = {str(k):int(v) for k,v in intervals.value_counts().items()}
    if (numeric.index != numeric.index.floor('5min')).any():
        raise ValueError('Off-grid timestamps require explicit reconciliation; no silent rounding.')
    grid = pd.date_range(numeric.index.min(),numeric.index.max(),freq='5min',name='time')
    dq.update(start=str(grid.min()),end=str(grid.max()),grid_rows=len(grid),
              inserted_missing_timestamps=len(grid)-len(numeric))
    # Insert absent timestamps as missing values; do not infer sensor
    # readings.
    data = numeric.reindex(grid)
    dq['missing_after_coercion_and_reindex'] = data.isna().sum().to_dict()
    dq['complete_rows'] = int(data.notna().all(axis=1).sum())
    dq['all_missing_rows'] = int(data.isna().all(axis=1).sum())
    dq['negative_temperature_counts'] = (data[TEMPS]<0).sum().to_dict()
    dq['positive_draft_counts'] = (data[DRAFTS]>0).sum().to_dict()
    q1,q3 = data.quantile(.25),data.quantile(.75)
    dq['outer_iqr_flag_counts_retained'] = ((data<q1-3*(q3-q1))|(data>q3+3*(q3-q1))).sum().to_dict()
    dq['span_days'] = len(grid)/288
    data.describe(percentiles=[.01,.05,.5,.95,.99]).to_csv(RESULTS/'summary_statistics.csv')
    data.corr().to_csv(RESULTS/'correlation_matrix.csv')
    runs(data.isna().any(axis=1)).to_csv(RESULTS/'missing_data_periods.csv',index=False)
    write_json(RESULTS/'data_quality.json',dq)
    data.to_parquet(RESULTS/'cleaned_data.parquet')
    LOG.info('Data: %s rows, %s to %s; %s complete rows',len(data),grid.min(),grid.max(),dq['complete_rows'])
    return data,dq


def eda(data: pd.DataFrame) -> None:
    fig,ax=plt.subplots(figsize=(13,4))
    sns.heatmap(data.isna().resample('MS').mean().T, ax=ax,cmap='magma',vmin=0,
                cbar_kws={'label':'Missing fraction within month'})
    ax.set_xticklabels(data.resample('MS').size().index.strftime('%Y-%m'),rotation=90)
    ax.set_title('Missing fraction by sensor and month (includes telemetry errors)')
    savefig('missing_patterns')
    data.hist(bins=70,figsize=(12,8)); plt.suptitle('Sensor distributions; numeric extremes retained')
    savefig('sensor_distributions')
    plt.figure(figsize=(8,6)); sns.heatmap(data.corr(),annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag')
    plt.title('Pairwise Pearson correlations (pairwise observed measurements)'); savefig('correlation_heatmap')
    daily_complete=data.notna().all(axis=1).resample('D').mean()
    week=daily_complete.rolling(7).mean().idxmax()-pd.Timedelta(days=6)
    segment=data.loc[week:week+pd.Timedelta(days=7)]
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    segment[TEMPS].plot(ax=axes[0]); segment[DRAFTS].plot(ax=axes[1])
    axes[0].set_title('Representative week: first highest-completeness seven-day window')
    for ax in axes: ax.set_ylabel('Recorded sensor units')
    savefig('one_week_trends')
    year=int(data.index.year.value_counts().idxmax())
    annual=data.loc[str(year)]
    fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
    annual[TEMPS].resample('D').median().plot(ax=axes[0]); annual[DRAFTS].resample('D').median().plot(ax=axes[1])
    axes[0].set_title(f'{year}: daily medians for readability; analysis retains 5-minute events')
    for ax in axes: ax.set_ylabel('Recorded sensor units')
    savefig('one_year_trends')
    axes=data.resample('7D').std().plot(subplots=True,figsize=(13,12),legend=False)
    for ax,sensor in zip(axes,SENSORS):
        ax.set_title(sensor,loc='left',fontsize=10);ax.set_ylabel('Recorded units')
    plt.suptitle('Weekly sensor standard deviations (observed values)'); savefig('sensor_variability')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    data.isna().mean().mul(100).rename(index=lambda x:x.replace('Cyclone_','')).plot.bar(ax=axes[0])
    axes[0].set_ylabel('Missing measurements (%)')
    data[TEMPS].min().plot.bar(ax=axes[1]); axes[1].set_title('Minimum temperatures: retained for diagnosis')
    savefig('data_quality')


def shutdowns(data: pd.DataFrame, train_end: int) -> tuple[pd.Series,dict,pd.Series]:
    """Use training-based hysteresis; missing data resets the state."""
    complete=data.notna().all(axis=1)
    ref=data.iloc[:train_end].dropna()
    # Training-period 75th percentiles set relative activity scales
    # without assuming units.
    t_ref=ref[TEMPS].quantile(.75)
    d_ref=ref[DRAFTS].abs().quantile(.75)
    t=(data[TEMPS]/t_ref).median(axis=1)
    d=(data[DRAFTS].abs()/d_ref).median(axis=1)
    enter=(t<.35)&(d<.25)&complete
    stay=(t<.45)&(d<.35)&complete
    def detect(entry: pd.Series, retain: pd.Series, minimum: int=6) -> pd.Series:
        # Hysteresis tolerates small rebounds; accepted episodes are
        # backdated offline.
        output=np.zeros(len(data),bool); on=False; start=0
        for i,(e,s) in enumerate(zip(entry.to_numpy(),retain.to_numpy())):
            if not on and e: on=True; start=i
            if on and (not s or i==len(data)-1):
                end=i if not s else i+1
                if end-start>=minimum: output[start:end]=True
                on=False
        return pd.Series(output,index=data.index)
    off=detect(enter,stay)
    events=runs(off)
    events['duration_hours']=events.duration_minutes/60
    events['detection_reason']='Low median normalized temperature (<0.35 entry, <0.45 retain) and absolute draft (<0.25 entry, <0.35 retain), >=30 min; all six sensors observed.'
    events.to_csv(BASE/'shutdown_periods.csv',index=False)
    # Count rows within each month so boundary-spanning events are
    # apportioned.
    monthly=pd.DataFrame({'suspected_downtime_hours':off.resample('MS').sum()/12,
                          'observed_hours':complete.resample('MS').sum()/12,
                          'unknown_hours':(~complete).resample('MS').sum()/12})
    monthly['events_started']=events.set_index('start_time').resample('MS').size().reindex(monthly.index,fill_value=0)
    monthly.to_csv(RESULTS/'monthly_downtime.csv')
    monthly.resample('YS').sum().to_csv(RESULTS/'yearly_downtime.csv')
    # Compare KMeans on temperature/draft activity, without treating it
    # as truth.
    activity=pd.DataFrame({'thermal':t,'draft':d}).where(complete)
    reference=activity.iloc[:train_end].dropna().iloc[::5]
    km=KMeans(n_clusters=2,random_state=SEED,n_init=10).fit(reference)
    low=int(np.argmin(km.cluster_centers_.sum(axis=1)))
    alt=pd.Series(False,index=data.index)
    alt.loc[complete]=km.predict(activity.loc[complete])==low
    sensitivity=[]
    for factor in [.8,1.,1.2]:
        m=detect((t<.35*factor)&(d<.25*factor)&complete,
                 (t<.45*factor)&(d<.35*factor)&complete)
        sensitivity.append({'threshold_multiplier':factor,'events':len(runs(m)),'hours':float(m.sum()/12)})
    pd.DataFrame(sensitivity).to_csv(RESULTS/'shutdown_sensitivity.csv',index=False)
    info={'event_count':len(events),'downtime_hours':float(off.sum()/12),
          'median_duration_hours':float(events.duration_hours.median()),'max_duration_hours':float(events.duration_hours.max()),
          'complete_observation_hours':float(complete.sum()/12),'unknown_hours':float((~complete).sum()/12),
          'observed_nonidle_fraction':float(1-off.sum()/complete.sum()),
          'not_detected_idle_fraction_bounds':[float((complete&~off).sum()/len(data)),float(1-off.sum()/len(data))],
          'temperature_reference_q75':t_ref.to_dict(),'absolute_draft_reference_q75':d_ref.to_dict(),
          'alternative_low_activity_hours':float(alt.sum()/12),
          'alternative_jaccard':float((alt&off).sum()/(alt|off).sum()),
          'interval_convention':'[start_time,end_time), each observed row represents 5 minutes; missing breaks episodes.',
          'status':'Inferred sustained low-activity/idle, not verified mechanical shutdown or contractual availability.'}
    write_json(RESULTS/'shutdown_metrics.json',info)
    year=int(data.index.year.value_counts().idxmax())
    fig,ax=plt.subplots(figsize=(13,4))
    data.loc[str(year),TARGET].resample('D').median().plot(ax=ax,label='Daily median inlet temperature')
    for e in events.itertuples():
        if e.start_time.year<=year<=e.end_time.year: ax.axvspan(e.start_time,e.end_time,color='#e57354',alpha=.25)
    ax.set_xlim(pd.Timestamp(year,1,1),pd.Timestamp(year+1,1,1));ax.set_title(f'{year}: suspected idle episodes shaded');ax.legend()
    savefig('shutdown_year')
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    axes[0].hist(events.duration_hours,bins=40);axes[0].set(xlabel='Event duration (hours)',ylabel='Events',title='Suspected idle duration distribution')
    monthly.suspected_downtime_hours.plot.bar(ax=axes[1]);axes[1].set_xticklabels(monthly.index.strftime('%Y-%m'),rotation=90,fontsize=7)
    axes[1].set(title='Monthly suspected downtime',ylabel='Hours');savefig('shutdown_duration_monthly')
    chosen=events.sort_values('duration_minutes').iloc[np.unique(np.linspace(0,len(events)-1,min(3,len(events))).astype(int))]
    review=[]
    for n,e in enumerate(chosen.itertuples(),1):
        window=data.loc[e.start_time-pd.Timedelta(hours=3):e.end_time+pd.Timedelta(hours=3)]
        fig,axes=plt.subplots(2,1,figsize=(13,6),sharex=True)
        window[TEMPS].plot(ax=axes[0]);window[DRAFTS].plot(ax=axes[1])
        for ax in axes:ax.axvspan(e.start_time,e.end_time,color='orange',alpha=.2)
        axes[0].set_title(f'Idle review {n}: {e.start_time} to {e.end_time}');savefig(f'shutdown_review_{n}')
        selected=data.loc[(data.index>=e.start_time)&(data.index<e.end_time)]
        review.append({'start_time':e.start_time,'end_time':e.end_time,'duration_hours':e.duration_hours,
                       'median_temperature':float(selected[TEMPS].median(axis=1).median()),
                       'median_absolute_draft':float(selected[DRAFTS].abs().median(axis=1).median())})
    write_json(RESULTS/'shutdown_review.json',review)
    return off,info,enter


def features(data: pd.DataFrame) -> pd.DataFrame:
    """History ending at t only: no backfill, centered windows, or future values."""
    x=data.copy()
    x['gas_temperature_drop']=data[TEMPS[0]]-data[TEMPS[1]]
    x['material_minus_gas']=data[TEMPS[2]]-data[TEMPS[0]]
    x['draft_inlet_minus_outlet']=data[DRAFTS[2]]-data[DRAFTS[0]]
    x['draft_cone_minus_outlet']=data[DRAFTS[1]]-data[DRAFTS[0]]
    # Require all six samples for each trailing 30-minute statistic.
    for c in SENSORS:
        x[f'{c}_diff']=data[c].diff()
        x[f'{c}_mean6']=data[c].rolling(6,min_periods=6).mean()
        x[f'{c}_std6']=data[c].rolling(6,min_periods=6).std()
    for lag in [1,3,6,12]:x[f'inlet_lag{lag}']=data[TARGET].shift(lag)
    x['inlet_slope30']=(data[TARGET]-data[TARGET].shift(6))/30
    return x


def segment(data: pd.DataFrame, x: pd.DataFrame, off: pd.Series, train_end: int) -> tuple[pd.Series,dict]:
    """Compare stable sensor states using observed histories outside idle periods."""
    valid=x.notna().all(axis=1)&~off
    reference=x.iloc[:train_end].loc[valid.iloc[:train_end]].iloc[::4]
    scaler=RobustScaler().fit(reference)
    # Cap extreme scaled features only for clustering; keep original
    # sensor readings.
    z=scaler.transform(reference).clip(-12,12)
    rng=np.random.default_rng(SEED)
    sample=z[rng.choice(len(z),min(2500,len(z)),replace=False)]
    candidates=[]; models={}
    for k in [2,3,4,5]:
        model=MiniBatchKMeans(n_clusters=k,random_state=SEED,batch_size=2048,n_init=5).fit(z)
        labels=model.predict(sample)
        second=MiniBatchKMeans(n_clusters=k,random_state=SEED+1,batch_size=2048,n_init=5).fit(z)
        row={'method':'MiniBatchKMeans','k':k,'silhouette':silhouette_score(sample,labels),
             'davies_bouldin':davies_bouldin_score(sample,labels),'stability_ari':adjusted_rand_score(labels,second.predict(sample)),
             'smallest_cluster_fraction':np.bincount(model.labels_,minlength=k).min()/len(z)}
        candidates.append(row);models[k]=model
    # Prefer interpretable stable separation with >=2% reference
    # support, penalize extra states.
    eligible=[r for r in candidates if r['smallest_cluster_fraction']>=.02 and r['stability_ari']>=.75]
    if not eligible:eligible=candidates
    chosen=max(eligible,key=lambda r:r['silhouette']-.015*(r['k']-2))
    k=chosen['k'];model=models[k]
    alternate=KMeans(n_clusters=k,n_init=5,random_state=SEED).fit(z[::2])
    lab=alternate.predict(sample)
    candidates.append({'method':'KMeans','k':k,'silhouette':silhouette_score(sample,lab),
                       'davies_bouldin':davies_bouldin_score(sample,lab),
                       'stability_ari':adjusted_rand_score(model.predict(sample),lab),
                       'smallest_cluster_fraction':np.bincount(lab,minlength=k).min()/len(lab)})
    pd.DataFrame(candidates).to_csv(RESULTS/'cluster_candidates.csv',index=False)
    # Negative IDs distinguish unknown rows from inferred idle
    # observations.
    state=pd.Series(-2,index=data.index,name='state_id')
    state.loc[off]=-1
    state.loc[valid]=model.predict(scaler.transform(x.loc[valid]).clip(-12,12))
    summaries=[]
    for s in range(k):
        block=data.loc[state==s];episodes=runs(state==s)
        row={'state_id':s,'state_name':f'State {s}','observations':len(block),'percent_of_clustered_active':100*len(block)/valid.sum(),
             'episodes':len(episodes),'median_episode_minutes':float(episodes.duration_minutes.median()),
             'max_episode_minutes':int(episodes.duration_minutes.max())}
        for c in SENSORS:
            for metric,value in [('mean',block[c].mean()),('std',block[c].std()),('p05',block[c].quantile(.05)),('p50',block[c].median()),('p95',block[c].quantile(.95))]:row[f'{c}_{metric}']=value
        row['characteristics']=f"Median inlet {block[TARGET].median():.1f}; absolute outlet draft {block[DRAFTS[0]].abs().median():.1f}; median inlet 30-min variability {x.loc[state==s,TARGET+'_std6'].median():.1f}. Descriptive regime, no health label."
        summaries.append(row)
    summary=pd.DataFrame(summaries)
    ranks=summary[f'{TARGET}_p50'].rank(method='first').astype(int)
    names={int(row.state_id):f"State {int(row.state_id)}: {'lower' if ranks.iloc[i]==1 else 'higher' if ranks.iloc[i]==k else 'intermediate'} temperature" for i,row in enumerate(summary.itertuples())}
    summary['state_name']=summary.state_id.map(names)
    summary.to_csv(BASE/'clusters_summary.csv',index=False)
    # Compare draft and variability as well as temperature; these are
    # descriptive effects.
    comparison_features=pd.DataFrame({'inlet_draft':data[DRAFTS[2]],'outlet_draft':data[DRAFTS[0]],
        'cone_draft':data[DRAFTS[1]],'inlet_minus_outlet_draft':data[DRAFTS[2]]-data[DRAFTS[0]],
        'inlet_30min_std':x[TARGET+'_std6'],'inlet_change_5min_abs':data[TARGET].diff().abs()})
    comparisons=[]
    for left in range(k):
        for right in range(left+1,k):
            for feature in comparison_features:
                a=comparison_features.loc[state==left,feature];b=comparison_features.loc[state==right,feature]
                row={'feature':feature,'left_state':left,'right_state':right}
                for label,values in [('left',a),('right',b)]:
                    row.update({f'{label}_median':values.median(),f'{label}_mean':values.mean(),
                                f'{label}_p25':values.quantile(.25),f'{label}_p75':values.quantile(.75)})
                scale=np.sqrt((a.var()+b.var())/2)
                row['standardized_mean_difference']=(a.mean()-b.mean())/scale if scale else 0.
                comparisons.append(row)
    pd.DataFrame(comparisons).to_csv(RESULTS/'state_comparison.csv',index=False)
    joblib.dump({'scaler':scaler,'model':model,'feature_columns':list(x.columns),'names':names},RESULTS/'state_model.joblib')
    # Adjacent rows only, never count a transition across a gap or idle
    # interval.
    prev=state.shift(1);mask=(state>=0)&(prev>=0)
    transition=pd.crosstab(prev[mask],state[mask]).reindex(index=range(k),columns=range(k),fill_value=0)
    transition.to_csv(RESULTS/'state_transition_counts.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    axes[0].bar(summary.state_name,summary.percent_of_clustered_active);axes[0].tick_params(axis='x',rotation=20);axes[0].set_ylabel('% clustered active observations')
    sns.heatmap(transition.div(transition.sum(axis=1),axis=0),annot=True,fmt='.2f',ax=axes[1],cmap='Blues');axes[1].set_title('Next-interval state probabilities')
    savefig('state_distribution_transitions')
    plt.figure(figsize=(12,5));ax=sns.heatmap(summary.set_index('state_name')[[f'{c}_mean' for c in SENSORS]],annot=True,fmt='.1f',cmap='viridis')
    ax.set_yticklabels(ax.get_yticklabels(),rotation=0);ax.set_ylabel('')
    plt.title('Mean sensor values by state (recorded units)');savefig('state_sensor_statistics')
    projection=PCA(n_components=2,random_state=SEED).fit_transform(sample)
    plt.figure(figsize=(9,5));points=plt.scatter(projection[:,0],projection[:,1],c=model.predict(sample),s=5,cmap='tab10',alpha=.5)
    handles,values=points.legend_elements();plt.legend(handles,values,title='State ID')
    plt.xlabel('Principal component 1');plt.ylabel('Principal component 2');plt.title('Training sample: robust scaled features');savefig('state_pca')
    # Show a real transition, chosen from labels only for this
    # retrospective display.
    changes=(state>=0)&(state.shift(1)>=0)&(state!=state.shift(1))
    change_times=state.index[changes]
    start=max(data.index[0],change_times[0]-pd.Timedelta(days=3)) if len(change_times) else data.index[train_end]
    window=data.loc[start:start+pd.Timedelta(days=7)]
    fig,axes=plt.subplots(2,1,figsize=(13,6),sharex=True)
    window[TARGET].plot(ax=axes[0]);state.loc[window.index].plot(ax=axes[1],drawstyle='steps-post')
    axes[0].set_title('Seven-day context around the first classified state transition')
    axes[0].set_ylabel('Recorded temperature units');axes[1].set_ylabel('State (-1 idle; -2 unknown)');savefig('state_timeline')
    info={'k':k,'selection':chosen,'names':names,'clustered_active_rows':int(valid.sum()),
          'unclassified_nonidle_rows':int(((state==-2)&~off).sum()),'reference_end_exclusive':str(data.index[train_end]),
          'selection_rule':'Stable (ARI >= .75) and >=2% population if available; silhouette minus .015 per extra state; compare full KMeans; name by observed thermal rank.'}
    write_json(RESULTS/'cluster_metrics.json',info)
    return state,info


def anomalies(data: pd.DataFrame, x: pd.DataFrame, state: pd.Series, train_end: int) -> tuple[pd.Series,dict]:
    """Score unusual readings within each state, with separate calibration data."""
    score=pd.Series(np.nan,index=data.index)
    flag=pd.Series(False,index=data.index)
    deviation=pd.DataFrame(np.nan,index=data.index,columns=SENSORS)
    params=[]
    for s in sorted(state[state>=0].unique()):
        ref=data.iloc[:int(train_end*.8)].loc[state.iloc[:int(train_end*.8)]==s]
        # The normal-consistency factor puts MAD on a standard-deviation
        # scale.
        med=ref.median();mad=(ref-med).abs().median()*1.4826
        # Scale floors keep near-constant sensors from dominating the
        # robust score.
        scale=mad.clip(lower=data.iloc[:train_end].std()*.03).clip(lower=1e-6)
        ids=state==s
        z=((data.loc[ids]-med)/scale).abs()
        deviation.loc[ids]=z
        current=np.sqrt((z**2).mean(axis=1))
        calibration=current.loc[(current.index>=data.index[int(train_end*.8)])&(current.index<data.index[train_end])]
        # Use the full training period when calibration has too few
        # state rows.
        if len(calibration)<100:calibration=current.loc[current.index<data.index[train_end]]
        # Apply a conservative floor to the state-specific percentile
        # cutoff.
        threshold=max(3.,float(calibration.quantile(.99)))
        score.loc[ids]=current/threshold
        flag.loc[ids]=current>threshold
        params.append({'state':int(s),'reference_rows':len(ref),'calibration_rows':len(calibration),'threshold':threshold,'median':med.to_dict(),'robust_scale':scale.to_dict()})
    # Two consecutive points in the same operational state; no bridging
    # missing points.
    records=[]
    for s in sorted(state[state>=0].unique()):
        events=runs(flag&(state==s));events=events.loc[events.duration_minutes>=10]
        for e in events.itertuples():
            sel=(data.index>=e.start_time)&(data.index<e.end_time)
            top=deviation.loc[sel].mean().nlargest(2).index.tolist()
            behavior='; '.join(f'{c}: event median {data.loc[sel,c].median():.2f}, mean absolute robust deviation {deviation.loc[sel,c].mean():.2f}' for c in top)
            hypothesis=('Draft disturbance: possible flow change, restriction, fan control change, or sensor offset.' if any(c in DRAFTS for c in top) else 'Thermal disturbance: possible process load/fuel change, startup/cooldown, or temperature sensor fault.')
            records.append({'start_time':e.start_time,'end_time':e.end_time,'duration_minutes':e.duration_minutes,'operational_state':int(s),
                            'anomaly_score':float(score.loc[sel].max()),'implicated_variables':'; '.join(top),'observed_behavior':behavior,
                            'root_cause_hypothesis':hypothesis,'confidence_or_uncertainty':'Unconfirmed; no maintenance logs, flow/fan measurements or instrument calibration records.'})
    events=pd.DataFrame(records).sort_values('start_time').reset_index(drop=True)
    events.insert(0,'event_id',[f'A{i+1:04d}' for i in range(len(events))])
    events.to_csv(BASE/'anomalous_periods.csv',index=False)
    eventmask=pd.Series(False,index=data.index)
    for e in events.itertuples():eventmask.loc[(data.index>=e.start_time)&(data.index<e.end_time)]=True
    chosen=events.sort_values('anomaly_score',ascending=False).drop_duplicates('operational_state').head(4)
    if len(chosen)<4:chosen=pd.concat([chosen,events.sort_values('duration_minutes',ascending=False)]).drop_duplicates('event_id').head(4)
    reviews=[]
    for e in chosen.itertuples():
        start=e.start_time-pd.Timedelta(hours=2);end=e.end_time+pd.Timedelta(hours=2)
        window=data.loc[start:end]
        fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True,gridspec_kw={'height_ratios':[2,2,1]})
        window[TEMPS].plot(ax=axes[0]);window[DRAFTS].plot(ax=axes[1]);state.loc[window.index].plot(ax=axes[2],drawstyle='steps-post')
        for ax in axes:ax.axvspan(e.start_time,e.end_time,color='#e57354',alpha=.25)
        jump_time=window[TARGET].diff().abs().idxmax()
        axes[0].set_title(f'{e.event_id}: state {e.operational_state}, peak normalized score {e.anomaly_score:.2f}')
        axes[0].text(.01,.04,f'Largest inlet step in context: {jump_time}',transform=axes[0].transAxes,fontsize=9,bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
        axes[2].set_ylabel('State');savefig(f'anomaly_{e.event_id}')
        before=data.loc[(data.index>=start)&(data.index<e.start_time)]
        during=data.loc[(data.index>=e.start_time)&(data.index<e.end_time)]
        after=data.loc[(data.index>=e.end_time)&(data.index<=end)]
        jumps=window.diff().abs()
        review={'event_id':e.event_id,'start':str(e.start_time),'end':str(e.end_time),'hypothesis':e.root_cause_hypothesis,
                'before_median':before.median().to_dict(),'during_median':during.median().to_dict(),'after_median':after.median().to_dict(),
                'largest_change_times':{c:str(jumps[c].idxmax()) for c in SENSORS},
                'state_before':int(state.loc[before.index[-1]]) if len(before) else -2,'state_after':int(state.loc[after.index[0]]) if len(after) else -2}
        reviews.append(review)
    write_json(RESULTS/'anomaly_case_studies.json',reviews)
    write_json(RESULTS/'anomaly_parameters.json',params)
    info={'events':len(events),'raw_flagged_rows':int(flag.sum()),'consolidated_rows':int(eventmask.sum()),
          'active_event_fraction':float(eventmask.sum()/(state>=0).sum()),'selected_events':chosen.event_id.tolist(),
          'score_definition':'RMS state-specific robust deviations / state-specific calibration threshold; >1 anomalous; at least 10 minutes within same state.'}
    write_json(RESULTS/'anomaly_metrics.json',info)
    return eventmask,info


def error_metrics(actual: np.ndarray, prediction: np.ndarray) -> dict:
    err=actual-prediction
    return {'mae':float(np.abs(err).mean()),'rmse':float(np.sqrt(np.square(err).mean()))}


def forecast(data: pd.DataFrame, x: pd.DataFrame, state: pd.Series, low_now: pd.Series, train_end: int, val_end: int) -> dict:
    """Use a residual forest for 12 horizons, keeping targets within each split."""
    y=pd.concat([data[TARGET].shift(-h).rename(h) for h in range(1,13)],axis=1)
    # Future values belong only in labels. Purge origins whose 12th
    # target crosses a split.
    valid=x.notna().all(axis=1)&y.notna().all(axis=1)
    positions=np.arange(len(data))
    train=np.flatnonzero(valid&(positions+12<train_end))
    val=np.flatnonzero(valid&(positions>=train_end)&(positions+12<val_end))[::12]
    test=np.flatnonzero(valid&(positions>=val_end)&(positions+12<len(data)))[::12]
    rng=np.random.default_rng(SEED)
    train=np.sort(rng.choice(train,min(40000,len(train)),replace=False))
    baseline_val=np.repeat(data[TARGET].iloc[val].to_numpy()[:,None],12,axis=1)
    rows=[];models={}
    for leaf in [10,40]:
        model=RandomForestRegressor(n_estimators=80,min_samples_leaf=leaf,max_depth=18,max_features=.8,n_jobs=4,random_state=SEED)
        # Learn changes from the latest temperature, then add it back at
        # prediction time.
        model.fit(x.iloc[train],y.iloc[train].to_numpy()-data[TARGET].iloc[train].to_numpy()[:,None])
        prediction=baseline_val+model.predict(x.iloc[val])
        rows.append({'min_samples_leaf':leaf,**error_metrics(y.iloc[val].to_numpy(),prediction)})
        models[leaf]=model
    selected=min(rows,key=lambda r:r['mae'])
    model=models[selected['min_samples_leaf']]
    # Test opened only after selection; no refit on validation.
    actual=y.iloc[test].to_numpy();baseline=np.repeat(data[TARGET].iloc[test].to_numpy()[:,None],12,axis=1)
    pred=baseline+model.predict(x.iloc[test])
    origin=data.index[test]
    # Regime labels describe errors; they are not inputs to the forecast
    # model.
    operational=state.iloc[test].astype(str).map(lambda s:'State '+s)
    operational.loc[state.iloc[test]<0]='Unclassified'
    operational.loc[low_now.iloc[test].to_numpy()]='Low activity (current sensors)'
    change=x['inlet_slope30'].abs()
    slope_limit=float(change.iloc[:train_end].quantile(.95))
    operational.loc[(change.iloc[test]>slope_limit).to_numpy()]='Transition (historical slope)'
    frame=pd.DataFrame({'forecast_origin':np.repeat(origin,12),
                        'target_timestamp':np.repeat(origin,12)+pd.to_timedelta(np.tile(np.arange(1,13)*5,len(test)),unit='min'),
                        'horizon_step':np.tile(np.arange(1,13),len(test)),
                        'actual_temperature':actual.ravel(),'persistence_prediction':baseline.ravel(),'ml_prediction':pred.ravel(),
                        'operating_state':np.repeat(operational.to_numpy(),12)})
    frame.to_csv(BASE/'forecasts.csv',index=False)
    horizon=pd.DataFrame([{'horizon_step':h+1,'minutes':(h+1)*5,
                          **{f'persistence_{k}':v for k,v in error_metrics(actual[:,h],baseline[:,h]).items()},
                          **{f'ml_{k}':v for k,v in error_metrics(actual[:,h],pred[:,h]).items()}} for h in range(12)])
    horizon.to_csv(RESULTS/'forecast_horizon_metrics.csv',index=False)
    regimes=[]
    for name,g in frame.groupby('operating_state'):
        regimes.append({'state':name,'origins':g.forecast_origin.nunique(),'pairs':len(g),
                        **{f'persistence_{k}':v for k,v in error_metrics(g.actual_temperature.to_numpy(),g.persistence_prediction.to_numpy()).items()},
                        **{f'ml_{k}':v for k,v in error_metrics(g.actual_temperature.to_numpy(),g.ml_prediction.to_numpy()).items()}})
    pd.DataFrame(regimes).to_csv(RESULTS/'forecast_regime_metrics.csv',index=False)
    pd.DataFrame(rows).to_csv(RESULTS/'forecast_validation_metrics.csv',index=False)
    bounds={'train_origin_min':str(data.index[train.min()]),'train_origin_max':str(data.index[train.max()]),
            'train_target_max':str(data.index[train.max()+12]),'validation_origin_min':str(data.index[val.min()]),
            'validation_target_max':str(data.index[val.max()+12]),'test_origin_min':str(data.index[test.min()]),
            'test_target_max':str(data.index[test.max()+12]),'train_boundary_exclusive':str(data.index[train_end]),
            'test_boundary_inclusive':str(data.index[val_end]),'training_origins':len(train),'validation_origins':len(val),'test_origins':len(test),
            'origin_stride':'Every 12th eligible origin in chronological order; all 12 observed future targets required.',
            'selection':'Validation MAE only; final model fitted on training only; joint direct residual RandomForest.'}
    assert data.index[train.max()+12]<data.index[val.min()]
    assert data.index[val.max()+12]<data.index[test.min()]
    # Perturb future observations and require every feature through the
    # origin to remain identical.
    cut=val_end;perturbed=data.iloc[:cut+30].copy();perturbed.iloc[cut+1:]=123456.
    pd.testing.assert_frame_equal(features(perturbed).iloc[:cut+1],x.iloc[:cut+1])
    bounds['future_perturbation_test']='passed; changing all sensors strictly after a test origin leaves earlier features unchanged'
    write_json(RESULTS/'forecast_splits.json',bounds)
    joblib.dump({'model':model,'features':list(x.columns)},RESULTS/'forecast_model.joblib',compress=3)
    metrics={'persistence':error_metrics(actual,baseline),'ml':error_metrics(actual,pred),'selected_leaf':selected['min_samples_leaf'],
             'origins':len(test),'pairs':int(actual.size),'validation_baseline':error_metrics(y.iloc[val].to_numpy(),baseline_val),
             'historical_slope_transition_threshold':slope_limit}
    metrics['mae_improvement_percent']=100*(1-metrics['ml']['mae']/metrics['persistence']['mae'])
    # Block bootstrap per-origin MAE difference; blocks capture local
    # serial dependence.
    diff=np.abs(actual-pred).mean(axis=1)-np.abs(actual-baseline).mean(axis=1)
    blocks=[diff[i:i+24].mean() for i in range(0,len(diff),24) if len(diff[i:i+24])==24]
    bootstrap=np.mean(rng.choice(blocks,size=(1000,len(blocks)),replace=True),axis=1)
    metrics['ml_minus_persistence_mae_block_bootstrap_95pct']=np.quantile(bootstrap,[.025,.975]).tolist()
    write_json(RESULTS/'forecast_metrics.json',metrics)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axes,['mae','rmse']):
        horizon.plot(x='minutes',y=[f'persistence_{metric}',f'ml_{metric}'],ax=ax,marker='o')
        ax.set(xlabel='Forecast horizon (minutes)',ylabel=metric.upper(),title=f'{metric.upper()} on identical test origins')
    savefig('forecast_horizon_errors')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for a,p,name in [(actual,baseline,'Persistence'),(actual,pred,'RandomForest')]:
        axes[0].hist((p-a).ravel(),bins=np.linspace(-200,200,100),alpha=.5,label=name)
    axes[0].legend();axes[0].set_title('Forecast errors (display range -200 to 200)')
    axes[1].scatter(actual.ravel()[::20],pred.ravel()[::20],s=3,alpha=.3)
    lo,hi=np.nanmin(actual),np.nanmax(actual);axes[1].plot([lo,hi],[lo,hi],'k--');axes[1].set(xlabel='Actual',ylabel='ML prediction',title='Test predictions, every 20th pair')
    savefig('forecast_errors_actual_predicted')
    ids=[len(test)//2,int(np.argmax(np.std(actual,axis=1)))]
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,i in zip(axes,ids):
        ts=origin[i]+pd.to_timedelta(np.arange(1,13)*5,unit='min')
        ax.plot(ts,actual[i],label='Actual',marker='o');ax.plot(ts,baseline[i],label='Persistence');ax.plot(ts,pred[i],label='ML')
        ax.set_title(f'Origin {origin[i]}');ax.tick_params(axis='x',rotation=30);ax.legend()
    savefig('forecast_examples')
    return metrics


def insights(data: pd.DataFrame, off: pd.Series, eventmask: pd.Series, state: pd.Series, dq: dict, shut: dict, cl: dict, an: dict, fc: dict) -> None:
    # One-hour precursor comparison across eligible, nonoverlapping
    # clock-hour windows.
    hourly=pd.DataFrame({'anomaly':eventmask,'active':state>=0,'off':off}).resample('h').agg({'anomaly':'max','active':'sum','off':'max'})
    starts=off&~off.shift(1,fill_value=False)
    # This future label is for retrospective association, not
    # forecasting.
    future=starts.resample('h').max().shift(-1)
    eligible=(hourly.active==12)&future.notna()
    a=hourly.loc[eligible,'anomaly'];b=future.loc[eligible].astype(bool)
    table=pd.crosstab(a,b).reindex(index=[False,True],columns=[False,True],fill_value=0)
    odds,p=fisher_exact(table.to_numpy())
    association={'table':table.to_numpy().tolist(),'row_order':['no anomaly','anomaly'],'column_order':['no shutdown next hour','shutdown next hour'],
                 'eligible_hour_windows':int(eligible.sum()),'odds_ratio':float(odds) if np.isfinite(odds) else None,'fisher_p':float(p),
                 'limitation':'Exploratory association; hourly serial dependence, inferred idle labels and confounding prevent causal or validated early-warning claims.'}
    write_json(RESULTS/'precursor_association.json',association)
    findings=[f"{dq['source_rows']:,} original rows cover {dq['start']} to {dq['end']} ({dq['span_days']:.1f} days); {dq['all_missing_rows']:,} grid rows have no usable sensors.",
              f"{shut['event_count']} suspected low-activity events total {shut['downtime_hours']:.1f} hours. Median {shut['median_duration_hours']:.2f} h; maximum {shut['max_duration_hours']:.2f} h. This is not verified downtime.",
              f"{cl['k']} descriptive active regimes; {an['events']} consolidated state-conditional anomaly events. Obtain fan status, flow, maintenance and calibration records before assigning fault labels.",
              f"ML test MAE {fc['ml']['mae']:.2f}, RMSE {fc['ml']['rmse']:.2f}; persistence MAE {fc['persistence']['mae']:.2f}, RMSE {fc['persistence']['rmse']:.2f}. Relative MAE improvement {fc['mae_improvement_percent']:.2f}%.",
              f"Exploratory precursor analysis uses {association['eligible_hour_windows']} complete active hourly windows; Fisher p={p:.4g}, odds ratio={association['odds_ratio']}. Validate prospectively with true shutdown logs; correlation cannot establish cause."]
    write_json(RESULTS/'findings.json',findings)
    report=['# Machine data analysis','',*['- '+f for f in findings],'',
            '## Preprocessing','',json.dumps(dq,indent=2),'',
            'Original inputs are preserved. Excel serial dates were rendered as naive source-clock timestamps. Telemetry text errors and nonfinite values become missing. Duplicate timestamps use the median. Off-grid timestamps cause a hard failure. Numeric extremes, negative temperatures and positive drafts are flagged and retained because no validated instrument ranges or units were supplied.',
            'No interpolation or backfilling is applied. Analysis requires complete current sensor measurements; model features require a complete historical window. This conservative exclusion can bias results toward better-observed operation. Missing intervals always break episodes. Data gaps are unknown, not downtime.',
            '', '## Methods and interpretation','',
            'Shutdown rules use temperature and absolute draft normalized by first-60%-period 75th percentiles. Entry thresholds .35/.25, retention .45/.35, minimum 30 minutes. The sensitivity table and two-cluster activity comparison quantify dependence on thresholds. Detection is retrospective and inferred; machine availability is not verified.',
            'Clustering uses raw values, physically interpretable differences, trailing 30-minute moments, one-step changes, lags and slopes. Robust scaling is fitted on the training period. Extreme scaled features are capped at +/-12 for clustering only. Candidate counts, stability and full KMeans comparison are saved. State names describe temperature rank, not efficiency or health.',
            'Anomalies use state-specific medians and MAD scales from the first 48% of time, with thresholds calibrated in the next 12%. Threshold is max(3, calibration 99th percentile) in RMS robust-deviation units. Consecutive 10-minute events must remain in one state; missing and state changes split events. Deviations are associations, not causal attribution.',
            'Forecasts are joint direct predictions of 12 temperature changes from the current temperature. Two RandomForest leaf sizes are selected on chronological validation. Last training/validation targets precede the next split. Complete input history and all 12 measured targets are required. The final test uses identical origins for both models and is opened only after selection. Descriptive consolidated shutdown labels are excluded from predictors. Origin regime labels are diagnostic only; transition uses a past-only slope.',
            '', '## Recommendations','',
            '1. Route telemetry communication failures to a data-quality alert independent of equipment alarms.',
            '2. Review sustained low thermal activity plus low draft with fan status and operator logs; monitor state-conditional sensor deviations for at least two intervals.',
            '3. Prioritize anomaly case studies for instrument calibration, fan/control and process-load review; confirm mechanisms before maintenance actions.',
            '4. Track forecast error by regime and date; use the baseline when the ML advantage is not stable. No calibrated prediction intervals are implemented.',
            '5. Add true operating status, airflow, fuel/feed rate, pressure units, maintenance events and sensor range metadata. Efficiency and financial savings cannot be estimated from these six measurements alone.']
    (RESULTS/'analysis_report.md').write_text('\n'.join(report),encoding='utf-8')


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=BASE.parent/'inputs'/'data.xlsx')
    parser.add_argument('--refresh-cache',action='store_true',help='Parse the original workbook even if its cache exists.')
    args=parser.parse_args()
    RESULTS.mkdir(exist_ok=True);PLOTS.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    with threadpool_limits(limits=4):
        data,dq=prepare(args.input,args.refresh_cache)
        train_end,val_end=int(len(data)*.6),int(len(data)*.8)
        LOG.info('EDA');eda(data)
        LOG.info('Shutdown detection');off,shut,low_now=shutdowns(data,train_end)
        LOG.info('Causal feature engineering and clustering');x=features(data);state,cl=segment(data,x,off,train_end)
        LOG.info('Contextual anomalies');eventmask,an=anomalies(data,x,state,train_end)
        pd.DataFrame({'shutdown':off,'state_id':state,'anomaly_event':eventmask}).to_parquet(RESULTS/'row_labels.parquet')
        LOG.info('Chronological forecast training and evaluation');fc=forecast(data,x,state,low_now,train_end,val_end)
        insights(data,off,eventmask,state,dq,shut,cl,an,fc)
        write_json(RESULTS/'run_summary.json',{'data':dq,'shutdown':shut,'clustering':cl,'anomaly':an,'forecast':fc})
        LOG.info('Task 1 completed successfully')


if __name__=='__main__':
    main()
