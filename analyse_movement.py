"""Batch TrackMate simple Tracks XML analysis; see README.md."""
import argparse
import itertools
import json
import math
import re
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from scipy.stats import f, studentized_range, ttest_ind

CENTRES = np.arange(2.5, 180, 5)
EDGES = np.arange(0, 181, 5)
KEY = ['genotype', 'sex', 'day', 'date', 'vial']
ANGLE_ENDPOINTS = ['mean_abs_turn_deg']


def parse_name(path, default_sex=None, default_day=None):
    # Dates/batch IDs are opaque strings. Never infer date order or group identity.
    stem = path.stem
    if '__' in stem:
        fields = re.sub(r'_Tracks$', '', stem, flags=re.I).split('__')
        if len(fields) != 5:
            raise ValueError(f'{path.name}: use date__group__sex__age__vial-repeat_Tracks.xml')
        date,group,sex,age,ids = (x.strip() for x in fields)
        if not date or not group:
            raise ValueError('Date/batch and group fields cannot be empty')
        # Parse the non-date fields through the same age/window rules.
        meta = parse_name(Path(f'BATCH {group} {sex} {age} {ids}_Tracks.xml'), default_sex, default_day)
        meta['date'] = date
        return meta
    pattern = r'^(?P<date>\S+)\s+(?P<genotype>.+?)\s+(?P<sex>m|f|male|female)\s+(?P<day>\d+)d(?:ays?)?[\s_-]*(?P<ids>\d+(?:-\d+)?)_Tracks$'
    window = re.fullmatch(r'(?P<prefix>\S+\s+.+?)\s+(?P<start>\d+)-(?P<end>\d+)-(?P<age>\d+)(?:d(?:ays?)?)?[\s_-]+(?P<ids>\d+(?:-\d+)?)_Tracks', path.stem, re.I)
    if window:
        w=window.groupdict()
        start,end,age=map(int,[w['start'],w['end'],w['age']])
        if not 0 <= start < end <= age:
            raise ValueError('Treatment window must satisfy 0 <= start < end <= measurement age')
        meta=parse_name(Path(w['prefix']+' '+str(age)+'d '+w['ids']+'_Tracks.xml'),default_sex,default_day)
        meta.update(treatment_start_day=start,treatment_end_day=end,treatment_duration_days=end-start)
        meta['genotype'] += f' [treatment {start}-{end}d]'
        return meta
    m = re.fullmatch(pattern, path.stem, re.I)
    if not m and default_sex:
        patched = re.sub(r'(\s+)(\d+d(?:ays?)?)(?=[\s_-])', lambda x: x.group(1)+default_sex+' '+x.group(2), path.stem, count=1, flags=re.I)
        m = re.fullmatch(pattern, patched, re.I)
    if not m:
        # A missing age marker is ambiguous. Only split a compact token such as
        # 601-1 with an independently supplied, unambiguous folder age (60d).
        if default_day is not None:
            compact = re.fullmatch(
                rf'(?P<prefix>\S+\s+.+?)\s+{int(default_day)}(?P<ids>\d+-\d+)_Tracks',
                path.stem, re.I)
            if compact:
                normalized = Path(f'{compact["prefix"]} {int(default_day)}d {compact["ids"]}_Tracks.xml')
                meta = parse_name(normalized, default_sex)
                meta['name_parse_note'] = f'Missing age marker: interpreted using folder age {int(default_day)}d; verify vial/repeat in file_mapping.csv'
                return meta
        raise ValueError(f'Unrecognised filename: {path.name}; use manifest.csv')
    d = m.groupdict()
    ids = d.pop('ids').split('-')
    d['vial'], d['repeat'] = (ids if len(ids) == 2 else ['default', ids[0]])
    d['sex'] = {'male':'m', 'female':'f'}.get(d['sex'].lower(), d['sex'].lower())
    d['day'] = int(d['day'])
    d['genotype'] = ' '.join(d['genotype'].split())
    d.update(treatment_start_day=None,treatment_end_day=None,treatment_duration_days=None)
    d['name_parse_note'] = ''
    return d



def treatment(name):
    tokens=set(re.findall(r'[a-z]+', name.lower()))
    hits=tokens & {'in','out'}
    return next(iter(hits)) if len(hits)==1 else None


def palette_for(name, group_names):
    """Keep established palettes when unambiguous; separate any other two groups."""
    red = ['#E78AC3','#D62728','#7B3294']
    blue = ['#2166AC','#238B45','#00BFC4']
    yellow = ['#E6B800','#F5A623','#E66101']
    def preferred(g):
        base=g.split(' [treatment')[0].lower()
        if treatment(g)=='in' and any(treatment(x)!='in' for x in group_names):
            return yellow
        if '2' in base and '8' not in base: return red
        if '8' in base and '2' not in base: return blue
        return None
    ordered=sorted(group_names)
    chosen={}; used=[]
    for g in ordered:
        palette=preferred(g)
        if palette is not None and palette not in used:
            chosen[g]=palette; used.append(palette)
    for g in ordered:
        if g not in chosen:
            palette=next((x for x in [red,blue,yellow] if x not in used),red)
            chosen[g]=palette; used.append(palette)
    return chosen.get(name,red)


def extract(path, fps, scale, threshold, override_labels=False):
    root = ET.parse(path).getroot()
    if root.tag != 'Tracks':
        raise ValueError(f'{path.name}: expected simple TrackMate Tracks XML, not full session XML')
    if not override_labels and root.get('spaceUnits', '').lower() not in ['pixel', 'pixels']:
        raise ValueError(f'{path.name}: expected pixel coordinates; avoid applying calibration twice')
    if not override_labels and root.get('timeUnits', '').lower() not in ['frame', 'frames']:
        raise ValueError(f'{path.name}: expected frame timestamps')
    distances, angles = [], []
    gaps = spots = total_links = 0
    for particle in root.findall('particle'):
        a = np.array([[float(s.get(k)) for k in ['t', 'x', 'y']] for s in particle.findall('detection')])
        if len(a) == 0:
            continue
        if not np.isfinite(a).all():
            raise ValueError(f'{path.name}: nonfinite coordinates')
        a = a[np.argsort(a[:, 0])]
        dt = np.diff(a[:, 0])
        if (dt <= 0).any():
            raise ValueError(f'{path.name}: duplicate timestamps in a trajectory')
        if not np.allclose(a[:,0], np.round(a[:,0])):
            raise ValueError(f'{path.name}: frame indices must be integers')
        v = np.diff(a[:, 1:], axis=0) * scale
        length = np.linalg.norm(v, axis=1)
        valid = np.isclose(dt, 1)
        distances.extend(length[valid])
        gaps += int((~valid).sum())
        total_links += len(dt)
        spots += len(a)
        if len(v) >= 2:
            keep = valid[:-1] & valid[1:] & (length[:-1] > threshold/fps) & (length[1:] > threshold/fps)
            ix = np.flatnonzero(keep)
            if len(ix):
                cos = np.einsum('ij,ij->i', v[ix], v[ix+1])/(length[ix]*length[ix+1])
                angles.extend(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    speeds = np.array(distances)*fps
    if not len(speeds):
        raise ValueError(f'{path.name}: no consecutive-frame links')
    histogram = np.histogram(angles, EDGES)[0]
    frequency = histogram/histogram.sum() if histogram.sum() else np.full(36, np.nan)
    summary = dict(speed=float(speeds.mean()), inactive=float(100*np.mean(speeds < threshold)),
                   mean_abs_turn_deg=float(np.mean(angles)) if angles else np.nan,
                   tracks=len(root.findall('particle')), spots=spots, links=total_links,
                   valid_links=len(speeds), gap_links=gaps, angle_events=len(angles),
                   tracked_observation_seconds=len(speeds)/fps)
    return summary, frequency


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    out = np.empty(len(values))
    out[order] = np.minimum(1, np.maximum.accumulate(values[order]*(len(values)-np.arange(len(values)))))
    return out


def stats_tables(vials, output):
    omnibus, pairs = [], []
    for (sex, day), cell in vials.groupby(['sex','day']):
        for endpoint in ['speed','inactive',*ANGLE_ENDPOINTS]:
            groups = {g: c[endpoint].dropna().to_numpy() for g,c in cell.groupby('genotype')}
            base = dict(sex=sex, day=day, endpoint=endpoint)
            # Zero variances make the Welch/Games-Howell formula undefined. Do not invent P values.
            if len(groups)<2 or any(len(a)<2 or a.var(ddof=1)<=0 for a in groups.values()):
                omnibus.append(dict(**base, status='not_tested: need >=2 vials and positive variance in every group'))
                continue
            arrays = list(groups.values())
            n = np.array([len(a) for a in arrays], float)
            means = np.array([a.mean() for a in arrays])
            var = np.array([a.var(ddof=1) for a in arrays])
            k = len(arrays)
            w = n/var
            weighted_mean = np.sum(w*means)/w.sum()
            term = np.sum((1-w/w.sum())**2/(n-1))
            df2 = (k*k-1)/(3*term)
            statistic = (np.sum(w*(means-weighted_mean)**2)/(k-1))/(1+2*(k-2)*term/(k*k-1))
            omnibus.append(dict(**base, status='ok', statistic=statistic, df1=k-1, df2=df2, p_raw=f.sf(statistic,k-1,df2)))
            for ga,gb in itertools.combinations(groups,2):
                a,b = groups[ga],groups[gb]
                va,vb = a.var(ddof=1)/len(a),b.var(ddof=1)/len(b)
                df = (va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
                q = abs(a.mean()-b.mean())/np.sqrt((va+vb)/2)
                p = float(studentized_range.sf(q,k,df))
                pairs.append(dict(**base, group_A=ga, group_B=gb, n_A=len(a), n_B=len(b),
                                  difference=a.mean()-b.mean(), df=df, q=q,
                                  p_GH=p if endpoint!='mean_abs_turn_deg' else np.nan,
                                  p_welch_raw=float(ttest_ind(a,b,equal_var=False).pvalue) if endpoint=='mean_abs_turn_deg' else np.nan))
    om = pd.DataFrame(omnibus)
    if 'p_raw' in om:
        for _,ix in om[(om.status=='ok') & (om.endpoint!='mean_abs_turn_deg')].groupby(['sex','endpoint']).groups.items():
            om.loc[ix,'p_holm_ages'] = holm(om.loc[ix,'p_raw'])
    pr = pd.DataFrame(pairs)
    if len(pr):
        pr['p_corrected_all_ages'] = np.nan
        # Retain existing corrections for speed/inactivity only.
        for (sex,endpoint),ix in pr.groupby(['sex','endpoint']).groups.items():
            if endpoint == 'mean_abs_turn_deg':
                continue  # mean angle is reported without multiplicity correction
            n_days = vials.loc[vials.sex==sex,'day'].nunique()
            pr.loc[ix,'p_corrected_all_ages'] = np.minimum(1, pr.loc[ix,'p_GH']*n_days)
    om.to_csv(output/'welch_anova.csv',index=False)
    pr.to_csv(output/'pairwise_games_howell.csv',index=False)
    return pr


def save(fig, output, name):
    fig.tight_layout()
    for ext in ['png','svg']:
        fig.savefig(output/f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def stars(p):
    if not np.isfinite(p):
        return 'not tested'
    return '****' if p<.0001 else '***' if p<.001 else '**' if p<.01 else '*' if p<.05 else 'ns'


def style_metric_axes(ax, positions, side_margin=.13):
    """Compact, consistent side margins and 18 pt scalar metric labels."""
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlim(min(positions)-side_margin, max(positions)+side_margin)
    ax.tick_params(axis='both', labelsize=18)
    ax.xaxis.label.set_size(18)
    ax.yaxis.label.set_size(18)
    ax.title.set_fontsize(18)


def plot(vials, hist, pairs, output, cumulative_stats=None):
    plt.rcParams.update({'svg.fonttype':'none','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    for sex, data in vials.groupby('sex'):
        groups = sorted(data.genotype.unique())
        positions = np.arange(len(groups)) * .6
        days = sorted(data.day.unique())
        colours = dict(zip(groups, ['#0072B2','#009E73','#D55E00','#CC79A7','#E69F00','#56B4E9']*(1+len(groups)//6)))
        colours.update({g: palette_for(g, groups)[1] for g in groups})
        ncol=min(3,len(days)); nrow=math.ceil(len(days)/ncol)
        for endpoint,ylabel,name in [('speed','Mean speed (cm/s)','speed'),('inactive','Inactivity (%)','inactivity')]:
            fig,axes=plt.subplots(nrow,ncol,figsize=((4.5 if endpoint=='speed' else 6.5)*ncol,5*nrow),squeeze=False,sharey=True)
            factor=.1 if endpoint=='speed' else 1
            peaks=[]
            for _,c in data.groupby(['genotype','day']):
                a=c[endpoint]*factor
                peaks.append(max(a.max(),a.mean()+(a.std(ddof=1) if len(a)>1 else 0)))
            high=max(max(peaks),.01); spacing=high*.10
            # Display every computed P value, including nonsignificant comparisons.
            sig=pairs[(pairs.sex==sex)&(pairs.endpoint==endpoint)] if len(pairs) else pd.DataFrame()
            max_b=max([len(sig[sig.day==d]) for d in days]) if len(sig) else 0
            for ax,day in zip(axes.flat,days):
                for number,g in enumerate(groups):
                    x=positions[number]
                    a=data[(data.genotype==g)&(data.day==day)][endpoint].to_numpy()*factor
                    if not len(a): continue
                    ax.scatter(x+np.linspace(-.09,.09,len(a)),a,color=colours[g],s=25)
                    ax.errorbar(x,a.mean(),yerr=a.std(ddof=1) if len(a)>1 else None,fmt='_',markersize=15,capsize=4,color=colours[g])
                if len(sig):
                    for level,r in enumerate(sig[sig.day==day].itertuples()):
                        left,right=sorted([positions[groups.index(r.group_A)],positions[groups.index(r.group_B)]])
                        y=high+spacing*(level+1)
                        ax.plot([left,left,right,right],[y-.15*spacing,y,y,y-.15*spacing],color='#333333',lw=.8)
                        ax.text((left+right)/2,y,stars(r.p_corrected_all_ages),ha='center',va='bottom',fontsize=18)
                if not len(sig) or not (sig.day==day).any():
                    ax.text(.5,.96,'not tested',transform=ax.transAxes,ha='center',va='top',fontsize=18)
                ax.set(title=f'Day {day}',xticks=positions,xticklabels=groups,ylim=(0,high+spacing*(max_b+3)))
                ax.tick_params(axis='x',rotation=30); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.18)
                style_metric_axes(ax,positions,side_margin=.13 if endpoint=='speed' else .7)
                if endpoint=='speed':
                    # Avoid duplicate labels when the speed range is smaller than 0.1.
                    if ax.get_ylim()[1] < .1:
                        ax.set_ylim(0, .1)
                    ax.yaxis.set_major_locator(MultipleLocator(.1))
                    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
            for ax in list(axes.flat)[len(days):]: ax.set_visible(False)
            save(fig,output,f'{sex}_{name}')
        cells={}
        for (g,d),c in data.groupby(['genotype','day']):
            h=np.stack([hist[i] for i in c.index]); h=h[np.isfinite(h).all(axis=1)]
            if len(h): cells[g,d]=h
        fig,axes=plt.subplots(len(groups),len(days),figsize=(2.7*len(days),2.7*len(groups)),subplot_kw={'projection':'polar'},squeeze=False)
        largest=max([h.mean(0).max() for h in cells.values()]+[.14])
        for row,g in enumerate(groups):
            for col,d in enumerate(days):
                ax=axes[row,col]; ax.set_title(f'{g} | Day {d}',fontsize=9)
                if (g,d) not in cells: ax.set_visible(False); continue
                ax.bar(np.deg2rad(CENTRES),np.sqrt(cells[g,d].mean(0)),width=np.deg2rad(5),color=colours[g],edgecolor='white',linewidth=.2)
                ax.set_thetamin(0); ax.set_thetamax(180); ax.set_theta_zero_location('E')
                ax.set_ylim(0,np.sqrt(largest*1.08)); ax.set_xticks(np.deg2rad([0,90,180]),['0°','90°','180°'])
                ax.set_yticks(np.sqrt([.04,.08,.12]),['','','']); ax.grid(alpha=.3)
        fig.suptitle('Sector area proportional to frequency; arcs: 4%, 8%, 12%')
        save(fig,output,f'{sex}_turn_angle_rose')
        for kind in ['frequency', 'cumulative']:
            fig,axes=plt.subplots(1,len(days),figsize=(6*len(days),5),squeeze=False,sharey=True)
            for col,d in enumerate(days):
                ax=axes[0,col]
                for g in groups:
                    if (g,d) not in cells: continue
                    h=cells[g,d]; mean=h.mean(0)
                    if kind=='frequency':
                        sd=h.std(0,ddof=1) if len(h)>1 else np.zeros(36)
                        ax.plot(CENTRES,100*mean,color=colours[g])
                        if len(h)>1:
                            ax.fill_between(CENTRES,100*np.maximum(0,mean-sd),100*(mean+sd),color=colours[g],alpha=.1)
                    else:
                        ax.step(EDGES,np.r_[0,np.cumsum(mean)],where='post',color=colours[g])
                ax.set(title=f'Day {d}',xlim=(0,180),xlabel='Absolute turn angle (deg)')
                if kind=='frequency':
                    ax.set_ylim(bottom=0)
                else:
                    ax.set_ylim(0,1.15)
                    result = cumulative_stats[(cumulative_stats.sex==sex)&(cumulative_stats.day==d)&
                                              (cumulative_stats.effect=='group_x_angle')] if cumulative_stats is not None and len(cumulative_stats) else pd.DataFrame()
                    if len(result) and result.iloc[0].status=='ok':
                        r=result.iloc[0]
                        label=f'Group x angle: {stars(r.p_GG)} (GG p={r.p_GG:.4g})'
                    else:
                        label='Group x angle: not tested'
                    ax.text(.02,.97,label,transform=ax.transAxes,ha='left',va='top',fontsize=11)
                ax.tick_params(labelsize=14)
                ax.xaxis.label.set_size(16); ax.title.set_fontsize(16)
            axes[0,0].set_ylabel('Frequency per 5 deg bin (%)' if kind=='frequency' else 'Cumulative frequency',fontsize=16)
            save(fig,output,f'{sex}_turn_angle_{kind}')



def plot_individual_vials(vials, hist, output):
    """Separate per-vial frequency/CDF figures; identities remain in colour mapping CSV."""
    mapping=[]
    for (sex,day),cell in vials.groupby(['sex','day']):
        figures={kind:plt.subplots(figsize=(8,5)) for kind in ['frequency','cumulative']}
        for genotype,gcell in cell.groupby('genotype',sort=True):
            palette=palette_for(genotype, list(cell.genotype.unique()))
            for number,(idx,r) in enumerate(gcell.sort_values(['date','vial']).iterrows(),1):
                h=hist[idx]; colour=palette[(number-1)%len(palette)]
                label=f'{genotype} | {r["date"]} | vial {r["vial"]} (n videos={r.n_videos})'
                mapping.append(dict(genotype=genotype,sex=sex,day=day,date=r['date'],vial=r.vial,colour=colour,label=label))
                if not np.isfinite(h).all(): continue
                figures['frequency'][1].plot(CENTRES,100*h,color=colour,lw=1.6)
                figures['cumulative'][1].step(EDGES,np.r_[0,np.cumsum(h)],where='post',color=colour,lw=1.6)
        for kind,(fig,ax) in figures.items():
            ax.set(title=f'Day {day} | {sex} | individual vial means',xlim=(0,180),
                   xlabel='Absolute turn angle (deg)',
                   ylabel='Frequency per 5 deg bin (%)' if kind=='frequency' else 'Cumulative frequency')
            ax.set_ylim(0,None if kind=='frequency' else 1.02)
            ax.grid(alpha=.15)
            save(fig,output,f'{sex}_day{day}_six_vial_{kind}')
    pd.DataFrame(mapping).to_csv(output/'vial_colour_mapping.csv',index=False)



def cumulative_mixed_anova(vials,hist,output):
    """Balanced split-plot ANOVA: group between vials, angle repeated within vial.

    Test 35 fixed interior boundaries (5..175 deg), excluding deterministic 0/180.
    Pooled within-group contrast covariance supplies GG epsilon for angle and
    interaction. Small-sample exploratory approximation, not an event-level test.
    """
    records=[]; long_rows=[]
    for (sex,day),cell in vials.groupby(['sex','day']):
        arrays={}; excluded=0
        for group,c in cell.groupby('genotype',sort=True):
            curves=[]
            for idx,r in c.iterrows():
                h=np.asarray(hist[idx],float)
                if h.shape!=(36,) or not np.isfinite(h).all():
                    excluded+=1; continue
                y=np.cumsum(h)[:-1]
                curves.append(y)
                for angle,value in zip(EDGES[1:-1],y):
                    long_rows.append(dict(sex=sex,day=day,genotype=group,date=r['date'],vial=r.vial,
                                          subject_id=int(idx),angle_boundary_deg=int(angle),cumulative_frequency=float(value)))
            arrays[group]=np.asarray(curves)
        sizes={g:len(a) for g,a in arrays.items()}; g=len(arrays); N=sum(sizes.values()); k=35
        base=dict(sex=sex,day=day,n_groups=g,n_vials=N,n_by_group=json.dumps(sizes),
                  excluded_vials=excluded,n_angle_levels=k,angle_range='5..175 deg at 5 deg intervals',
                  method='balanced two-way mixed-design ANOVA; vial is subject; GG from pooled within-group covariance',
                  note='exploratory n=3/group; common within-group covariance and model assumptions required; no Holm adjustment')
        reason=None
        if g<2 or any(n<2 for n in sizes.values()):
            reason='need >=2 groups and >=2 complete independent vials/group'
        elif len(set(sizes.values()))!=1:
            reason='balanced groups required; unequal valid vial counts are not silently analysed'
        if reason:
            for effect in ['group','angle','group_x_angle']:
                records.append(dict(**base,effect=effect,status='not_tested: '+reason,F=np.nan,p_raw=np.nan,p_GG=np.nan))
            continue
        Y=np.concatenate(list(arrays.values())); grand=Y.mean(); time_mean=Y.mean(0)
        group_means={name:a.mean(0) for name,a in arrays.items()}
        ss_group=k*sum(len(a)*(a.mean()-grand)**2 for a in arrays.values())
        ss_subject=k*sum(np.sum((a.mean(1)-a.mean())**2) for a in arrays.values())
        ss_angle=N*np.sum((time_mean-grand)**2)
        ss_interaction=sum(len(a)*np.sum((group_means[name]-a.mean()-time_mean+grand)**2)
                           for name,a in arrays.items())
        residual=np.concatenate([a-a.mean(1,keepdims=True)-a.mean(0,keepdims=True)+a.mean()
                                 for a in arrays.values()])
        ss_error=float(np.sum(residual**2))
        cov=residual.T@residual/(N-g)
        trace=float(np.trace(cov)); trace2=float(np.sum(cov*cov))
        eps=float(np.clip(trace**2/((k-1)*trace2),1/(k-1),1)) if trace2>0 else np.nan
        for effect,ss,df1,df2,error,epsilon in [
            ('group',ss_group,g-1,N-g,ss_subject,1.),
            ('angle',ss_angle,k-1,(N-g)*(k-1),ss_error,eps),
            ('group_x_angle',ss_interaction,(g-1)*(k-1),(N-g)*(k-1),ss_error,eps)]:
            result=dict(**base,effect=effect,SS=float(ss),SS_error=float(error),df1=df1,df2=df2,
                        epsilon_GG=epsilon,df1_GG=df1*epsilon,df2_GG=df2*epsilon,
                        F=np.nan,p_raw=np.nan,p_GG=np.nan,partial_eta_squared=np.nan,status='not_tested: zero error variance')
            if error>1e-24 and np.isfinite(epsilon):
                statistic=(ss/df1)/(error/df2)
                result.update(status='ok',F=float(statistic),p_raw=float(f.sf(statistic,df1,df2)),
                              p_GG=float(f.sf(statistic,df1*epsilon,df2*epsilon)),
                              partial_eta_squared=float(ss/(ss+error)))
            records.append(result)
    results=pd.DataFrame(records)
    results.to_csv(output/'cumulative_two_way_anova.csv',index=False)
    pd.DataFrame(long_rows).to_csv(output/'cumulative_vial_data.csv',index=False)
    for r in results[results.effect=='group_x_angle'].itertuples():
        if r.status=='ok':
            print(f'Cumulative group x angle interaction | sex={r.sex}, day={r.day}: F={r.F:.6g}, GG p={r.p_GG:.6g} ({stars(r.p_GG)}); raw p={r.p_raw:.6g}')
        else:
            print(f'Cumulative group x angle interaction | sex={r.sex}, day={r.day}: {r.status}')
    return results



def plot_and_export_mean_angle(vials, pairs, output):
    """Mean of raw angles per video, then equal video weight per independent vial."""
    records = []
    for (sex, day), cell in vials.groupby(['sex', 'day']):
        groups = sorted(cell.genotype.unique())
        positions = np.arange(len(groups)) * .6
        arrays = {g: cell.loc[cell.genotype==g, 'mean_abs_turn_deg'].dropna().to_numpy() for g in groups}
        fig, ax = plt.subplots(figsize=(4.5, 5))
        high = max([max(a.max(), a.mean()+(a.std(ddof=1) if len(a)>1 else 0))
                    for a in arrays.values() if len(a)] + [1.])
        spacing = max(high*.12, 1.)
        labels = []
        for number, g in enumerate(groups):
            x=positions[number]
            a = arrays[g]; labels.append(f'{g}\n(n={len(a)} vials)')
            if not len(a): continue
            colour = palette_for(g, groups)[1]
            ax.scatter(x+np.linspace(-.09,.09,len(a)), a, color=colour, s=35)
            ax.errorbar(x,a.mean(),yerr=a.std(ddof=1) if len(a)>1 else None,
                        fmt='_',markersize=16,capsize=4,color=colour)
        for level, (ga, gb) in enumerate(itertools.combinations(groups,2)):
            a,b = arrays[ga],arrays[gb]
            match = pairs[(pairs.sex==sex)&(pairs.day==day)&(pairs.endpoint=='mean_abs_turn_deg')&
                          (pairs.group_A==ga)&(pairs.group_B==gb)] if len(pairs) else pd.DataFrame()
            record = dict(sex=sex,day=day,group_A=ga,group_B=gb,n_A=len(a),n_B=len(b),
                          mean_A_deg=float(a.mean()) if len(a) else np.nan,
                          mean_B_deg=float(b.mean()) if len(b) else np.nan,
                          sd_A_deg=float(a.std(ddof=1)) if len(a)>1 else np.nan,
                          sd_B_deg=float(b.std(ddof=1)) if len(b)>1 else np.nan,
                          difference_deg=float(a.mean()-b.mean()) if len(a) and len(b) else np.nan,
                          ci95_unadjusted_low_deg=np.nan,ci95_unadjusted_high_deg=np.nan,
                          t_welch=np.nan,df_welch=np.nan,p_welch_raw=np.nan,
                          status='not_tested: need >=2 vials and positive variance in every group',
                          multiplicity_correction='none; uncorrected exploratory comparisons')
            label='not tested'
            if len(match):
                r=match.iloc[0]; test=ttest_ind(a,b,equal_var=False)
                va,vb=a.var(ddof=1)/len(a),b.var(ddof=1)/len(b)
                df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1))
                # Explicit formula supports SciPy versions without confidence_interval().
                from scipy.stats import t as t_distribution
                half=t_distribution.ppf(.975,df)*np.sqrt(va+vb)
                record.update(status='ok',t_welch=float(test.statistic),df_welch=float(df),
                              p_welch_raw=float(test.pvalue),
                              ci95_unadjusted_low_deg=float(a.mean()-b.mean()-half),
                              ci95_unadjusted_high_deg=float(a.mean()-b.mean()+half))
                label=stars(float(test.pvalue))
            records.append(record)
            left,right=positions[groups.index(ga)],positions[groups.index(gb)]; y=high+spacing*(level+1)
            ax.plot([left,left,right,right],[y-.15*spacing,y,y,y-.15*spacing],color='#333333',lw=.8)
            ax.text((left+right)/2,y+.08*spacing,label,ha='center',va='bottom',fontsize=18)
        ax.set(title=f'Day {day} | {sex}\nMean absolute turn angle',
               ylabel='Mean absolute turn angle (deg)',xticks=positions,xticklabels=labels,
               ylim=(0,high+spacing*(math.comb(len(groups),2)+3)))
        ax.tick_params(axis='x',rotation=20); ax.grid(axis='y',alpha=.18)
        style_metric_axes(ax,positions)
        save(fig,output,f'{sex}_day{day}_mean_abs_turn_angle')
    pd.DataFrame(records).to_csv(output/'mean_abs_turn_tests.csv',index=False)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,nargs='?',default=Path('xml'))
    p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--manifest',type=Path)
    p.add_argument('--require-design',action='store_true',help='Require one sex/age, two genotypes, three vials per genotype, three videos per vial')
    p.add_argument('--fps',type=float,default=6.)
    p.add_argument('--override-unit-labels',action='store_true',help='Treat stored XY values as pixel numbers and t as frame indices, regardless of XML labels; only for confirmed unit calibration=1 and timestamp step=1 exports')
    p.add_argument('--area-px2',type=float,default=270673.)
    p.add_argument('--diameter-mm',type=float,default=90.)
    p.add_argument('--inactive-mm-s',type=float,default=1.)
    args=p.parse_args(argv)
    if min(args.fps,args.area_px2,args.diameter_mm)<=0 or args.inactive_mm_s<0:
        p.error('Calibration must be positive; threshold must be nonnegative')
    scale=args.diameter_mm/(2*np.sqrt(args.area_px2/np.pi))
    args.output.mkdir(parents=True,exist_ok=True)
    manifest=pd.read_csv(args.manifest,dtype={'date':str,'vial':str,'repeat':str,'genotype':str,'sex':str},keep_default_na=False) if args.manifest else None
    if manifest is not None:
        required=set(KEY+['repeat','filename'])
        if not required.issubset(manifest.columns): raise ValueError('manifest.csv is missing columns: '+', '.join(sorted(required-set(manifest.columns))))
        for col in KEY+['repeat','filename']:
            if manifest[col].astype(str).str.strip().eq('').any(): raise ValueError(f'manifest.csv contains empty {col} values')
        manifest['genotype']=manifest.genotype.str.split().str.join(' ')
        manifest['sex']=manifest.sex.str.lower().replace({'male':'m','female':'f'})
        manifest['day']=pd.to_numeric(manifest.day,errors='raise')
        if not manifest.sex.isin(['m','f']).all(): raise ValueError('manifest.csv sex must be m/f/male/female')
    if manifest is not None and manifest.filename.duplicated().any(): raise ValueError('Duplicate manifest filenames')
    rows=[]; freqs=[]
    files=sorted(x for x in args.input.iterdir() if x.suffix.lower()=='.xml')
    if not files: raise ValueError('No XML files found')
    for path in files:
        if manifest is None:
            sex_tokens = re.findall(r'(?<![a-z])(male|female|m|f)(?![a-z])', args.input.resolve().name.lower())
            sexes = set('m' if t in ['m','male'] else 'f' for t in sex_tokens)
            fallback_sex = next(iter(sexes)) if len(sexes)==1 else None
            folder_days = set(int(x) for x in re.findall(r'(?<![a-z0-9])(\d+)d(?:ays?)?(?![a-z0-9])', args.input.resolve().name.lower()))
            fallback_day = next(iter(folder_days)) if len(folder_days)==1 else None
            meta=parse_name(path, fallback_sex, fallback_day)
        else:
            match=manifest[manifest.filename==path.relative_to(args.input).as_posix()]
            if len(match)!=1: raise ValueError(f'Manifest needs exactly one row: {path.name}')
            meta={k:match.iloc[0][k] for k in KEY+['repeat']}
        local_scale=float(match.iloc[0].get('mm_per_pixel',scale)) if manifest is not None else scale
        local_fps=float(match.iloc[0].get('fps',args.fps)) if manifest is not None else args.fps
        if not np.isfinite([local_scale,local_fps]).all() or min(local_scale,local_fps)<=0: raise ValueError('Invalid per-file calibration')
        summary,h=extract(path,local_fps,local_scale,args.inactive_mm_s,args.override_unit_labels)
        root_meta=ET.parse(path).getroot().attrib
        summary.update(xml_space_units=root_meta.get('spaceUnits',''),xml_time_units=root_meta.get('timeUnits',''),xml_frame_interval=root_meta.get('frameInterval',''),unit_labels_overridden=args.override_unit_labels)
        rows.append(dict(**meta,**summary,filename=path.relative_to(args.input).as_posix(),mm_per_pixel=local_scale,fps=local_fps)); freqs.append(h)
    videos=pd.DataFrame(rows)
    mapping_columns = KEY+['repeat','filename']
    if 'name_parse_note' in videos:
        mapping_columns.append('name_parse_note')
    videos[mapping_columns].to_csv(args.output/'file_mapping.csv',index=False)
    if args.require_design:
        if videos.sex.nunique()!=1 or videos.day.nunique()!=1 or videos.genotype.nunique()!=2:
            raise ValueError('Expected one sex, one age and exactly two distinct group names. Check file_mapping.csv; use manifest.csv to unify equivalent names.')
        if not videos.groupby(KEY).size().eq(3).all() or not videos.groupby(KEY).size().groupby(level='genotype').size().eq(3).all():
            raise ValueError('Expected 3 independent vials per genotype and 3 videos per vial. Check file_mapping.csv; dates and vial IDs must consistently identify samples.')
    if videos.duplicated(KEY+['repeat']).any(): raise ValueError('Duplicate vial/repeat identity; use explicit vial IDs or manifest')
    videos.to_csv(args.output/'video_metrics.csv',index=False)
    vial_rows=[]; vial_hist={}; angle_rows=[]
    for key,c in videos.groupby(KEY,sort=True):
        h=np.stack([freqs[i] for i in c.index]); h=h[np.isfinite(h).all(axis=1)]
        idx=len(vial_rows)
        vial_rows.append(dict(zip(KEY,key))|dict(speed=c.speed.mean(),inactive=c.inactive.mean(),n_videos=len(c),n_angle_videos=len(h),treatment_start_day=c.get('treatment_start_day',pd.Series([None])).iloc[0],treatment_end_day=c.get('treatment_end_day',pd.Series([None])).iloc[0],treatment_duration_days=c.get('treatment_duration_days',pd.Series([None])).iloc[0]))
        mean=h.mean(0) if len(h) else np.full(36,np.nan)
        vial_hist[idx]=mean
        vial_rows[-1]['mean_abs_turn_deg'] = c.mean_abs_turn_deg.mean()
        vial_rows[-1]['n_mean_abs_turn_videos'] = int(c.mean_abs_turn_deg.notna().sum())
        for j,value in enumerate(mean): angle_rows.append(dict(zip(KEY,key))|dict(bin_lower_deg=EDGES[j],bin_upper_deg=EDGES[j+1],bin_centre_deg=CENTRES[j],frequency=value))
    vials=pd.DataFrame(vial_rows)
    vials.to_csv(args.output/'vial_metrics.csv',index=False)
    pd.DataFrame(angle_rows).to_csv(args.output/'angle_vial_frequencies.csv',index=False)
    vials.groupby(['sex','genotype','day']).size().rename('n_independent_vials').to_csv(args.output/'sample_sizes.csv')
    pairs=stats_tables(vials,args.output)
    plot_and_export_mean_angle(vials,pairs,args.output)
    cumulative_stats=cumulative_mixed_anova(vials,vial_hist,args.output)
    plot(vials,vial_hist,pairs,args.output,cumulative_stats)
    plot_individual_vials(vials,vial_hist,args.output)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    settings.update(mm_per_pixel=scale,aggregation='equal weight videos within vial; equal weight vials within cell',statistics='Welch ANOVA; Games-Howell within day; speed/inactivity pairs Bonferroni across ages; mean absolute angle: uncorrected two-sided Welch t-test; speed/inactivity Welch omnibus Holm across ages per endpoint',angle_policy='three consecutive frames, both displacements > inactivity threshold/fps; no interpolation',speed_units='mm/s in CSV; cm/s in figures',inactive_denominator='valid tracked consecutive-frame observation time only',status='provisional inactivity threshold; not original archived statistics')
    settings['mean_abs_turn_analysis'] = dict(endpoint='mean_abs_turn_deg', units='degrees',
        calculation='mean of ALL raw valid absolute turn angles per video, then equal-weight average of valid videos within each vial; no bin-centre approximation',
        test='uncorrected two-sided independent Welch t-test for each pair',
        correction='none for mean absolute angle',
        result_file='mean_abs_turn_tests.csv', primary_p_column='p_welch_raw',
        confidence_interval='unadjusted 95% Welch interval for mean difference; not simultaneous',
        missing_policy='videos without valid angles have NaN, not zero; report n_mean_abs_turn_videos; no test when insufficient vials or zero group variance',
        interpretation='exploratory difference in mean angle, not a test of full distribution or evidence of tremor')
    settings['cumulative_anova'] = dict(between='genotype/treatment group', within='angle boundary',
        subject='independent vial', angles='35 interior boundaries: 5..175 degrees; exclude fixed 0 and 180 endpoints',
        method='balanced split-plot mixed ANOVA, Greenhouse-Geisser epsilon from pooled within-group contrast covariance',
        primary_interaction='cumulative_two_way_anova.csv: effect=group_x_angle, p_GG',
        note='GG is a repeated-measures sphericity adjustment, not Holm; exploratory with n=3/group; common covariance assumed; no multiplicity correction across runs/days',
        plot_files='*_turn_angle_frequency and *_turn_angle_cumulative; no legends; identities in vial_colour_mapping.csv')
    (args.output/'analysis_settings.json').write_text(json.dumps(settings,indent=2),encoding='utf-8')
    print(f'Done: {len(videos)} videos -> {len(vials)} independent vial observations. Output: {args.output.resolve()}')
    print('Check video_metrics.csv for gaps and coverage. XML cannot identify untracked flies or time.')

if __name__=='__main__':
    main()
