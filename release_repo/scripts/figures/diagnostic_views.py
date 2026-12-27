"""Time-calibrated intervals and diagnostic views. No smoothing or model inference."""
from style import *

def intervals():
    p=read('t08_week_20220718_24')
    s=read('t08_conformal_metrics')
    sub=(s.method==LABEL)&(s.calibration=='previous_backtest')
    score=s[sub].set_index(['horizon','nominal_pct'],verify_integrity=True)
    if len(score) != 10:
        raise ValueError('Figure 7 requires July scores initialized with held-out June predictions.')
    assert np.allclose(score.covered_n/score.n*100,score.PICP_pct)
    assert np.allclose(score.mean_width_kW/score.target_range_kW*100,score.PINAW_pct)
    p=p[(p.method==LABEL)&(p.calibration=='previous_backtest')].copy()
    for k in ['target_time','origin_time','first_q','last_q']:
        p[k]=pd.to_datetime(p[k])
    assert ((p.last_q<=p.origin_time)&(p.first_q>p.origin_time-pd.Timedelta(days=7))).all()
    assert ((p.target_time-p.origin_time)==pd.to_timedelta(p.horizon*15,unit='min')).all()
    f=canvas(387)
    xp=np.arange(672)/96.
    week=pd.date_range('2022-07-18',periods=672,freq='15min')
    values=None
    for j,(h,label,top,bottom) in enumerate([(4,'(a)  1 h',62,183),(96,'(b)  24 h',225,346)]):
        d=p[p.horizon==h].sort_values('target_time')
        assert d.target_time.tolist()==week.tolist()
        assert (np.diff(d[['lower90','lower80','prediction','upper80','upper90']],axis=1)>=0).all()
        if d.lower90.min()<1000 or d.upper90.max()>2600:
            raise ValueError('Forecast scale differs from the published test. Adapt Figure 7 axis limits first.')
        if values is None:values=d.y_true.to_numpy()
        else:np.testing.assert_array_equal(values,d.y_true)
        ax=axes(f,53,top,493,bottom)
        ax.axvspan(5,7,fc='#EFF1F3',zorder=-3)
        for day in range(1,7):
            ax.axvline(day,color='#B8C8D2',lw=.55,ls=(0,(2.5,2.5)),zorder=-1)
        # A constant target-time grid avoids date conversion jitter and timezone shifts.
        for level,fill in [(90,'#D2E6F3'),(80,'#87BDD9')]:
            ax.fill_between(xp,d[f'lower{level}'].to_numpy(),d[f'upper{level}'].to_numpy(),
                            color=fill,lw=0,zorder=1 if level==90 else 2)
        actual,=ax.plot(xp,values,lw=.95,color='#AB400B',label='Observed',zorder=4)
        center,=ax.plot(xp,d.prediction.to_numpy(),lw=1.04,color=BLUE,label=LABEL,zorder=5)
        xt=[f'{n} {v.day}' for n,v in zip(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'],week[::96])]
        polish(ax,np.arange(7)+.5,'','Net load (kW)',xt=xt,ylim=(1000,2600),
               yt=[1000,1400,1800,2200,2600],xlim=(0,7))
        ax.tick_params(axis='x',length=0,pad=5)
        if j==0:ax.tick_params(axis='x',labelbottom=False)
        else:ax.set_xlabel('Target date in July 2022')
        txt(f,53,top-18,label,10.8,True)
        txt(f,113,top-18,'Full July',9.4,True,SUB)
        for pct,xx in [(80,164),(90,336)]:
            r=score.loc[(h,pct)]
            txt(f,xx,top-18,f'{pct}% PI',9.2,True,BLUE)
            txt(f,xx+34,top-18,f'PICP {r.PICP_pct:.2f}%',9.1)
            txt(f,xx+94,top-18,f'PINAW {r.PINAW_pct:.2f}%',9.1)
        line(f,325,top-24,325,top-12,EDGE,.65)
    key(f,[actual,center,Patch(fc='#87BDD9',label='80% PI'),Patch(fc='#D2E6F3',label='90% PI'),
           Patch(fc='#EFF1F3',ec='#B0BDC8',lw=.5,label='Weekend')],251,14,fontsize=9.5,gap=1.65)
    line(f,8,28,495,28,EDGE,.55)
    line(f,8,191,495,191,EDGE,.55)
    return f

def diagnostics():
    t=read('t10_channel_errors')
    cov=read('t10_error_covariance')
    groups=read('t10_e3_groups')
    effect=read('t10_e3_ablation').set_index('horizon')
    v=read('t10_variance_decomposition').set_index('horizon')
    data=matrix(t,key='channel',value='rmse_kw')
    for h in H:
        m=cov[cov.horizon==h].pivot(index='row',columns='column',values='error_covariance_kw2').loc[data.index,data.index].values
        var=t[t.horizon==h].set_index('channel').loc[data.index].variance_kw2.to_numpy()
        np.testing.assert_allclose(np.diag(m),var,rtol=0,atol=1e-8)
        np.testing.assert_allclose(m,m.T,rtol=0,atol=1e-8)
        assert abs(m.sum()-v.loc[h,'variance_e3_kw2'])<1e-8
    # H is ascending. The final iteration represents the 24 h components.
    total=m.sum();diag=var.sum();offset=total-diag
    assert round(offset,2)==740.24 and round(total,2)==13830.34
    g=groups[groups.horizon==96].set_index('group')
    leader=g.loc['changed_leader']
    e=effect.loc[96]
    assert abs(g.delta_rmse_contribution_kw.sum()-e.delta_rmse_kw)<1e-8
    assert round(leader.delta_rmse_contribution_kw,4)==.7845
    dr=read('t05_weight_drift').set_index(['month','horizon'],verify_integrity=True)
    assert len(dr)==20 and np.allclose(dr.test_grid_lambda-dr.validation_lambda,dr.drift)
    f=canvas(414)
    txt(f,8,12,'(a)  E3 channel errors',10.9,True)
    txt(f,253,12,'(b)  Residual weight by horizon',10.9,True)
    line(f,8,24,234,24,EDGE,.6);line(f,253,24,496,24,EDGE,.6)
    line(f,243,6,243,406,LIGHT,.65)
    ax=axes(f,47,59,230,194)
    polish(ax,np.arange(5),'Forecast horizon','RMSE (kW)',xt=HL,ylim=(0,125),yt=[0,30,60,90,120],xlim=(-.32,4.32))
    handles=[]
    for i,(ch,col,marker) in enumerate([('p1',BLUE,'o'),('p2',ORANGE,'s'),('p3',TEAL,'D')],1):
        handle,=ax.plot(np.arange(5),data.loc[ch].to_numpy(),color=col,lw=1.55,ms=8.3 if i==1 else 4.8,
                marker=marker,mec=col if i==1 else 'white',mew=1.05 if i==1 else .7,
                mfc='white' if i==1 else col,label=r'$p_'+str(i)+'$')
        handles.append(handle)
    key(f,handles,133,39,fontsize=10,gap=1.8)
    txt(f,8,251,'24 h error variance (kW²)',10.3,True)
    l=8;r=233;div=l+(r-l)*diag/total
    rect(f,l,264,div,275,'#6195B9')
    rect(f,div,264,r,275,'#E79454')
    for i,(keyname,value,color) in enumerate([('Sum of channel variances',f'{diag:,.2f}','#6195B9'),
                                            ('Twice the covariance sum',f'{offset:+,.2f}','#E79454')]):
        y=289+15*i
        rect(f,8,y-3.8,16,y+3.8,color)
        txt(f,22,y,keyname,9.5)
        txt(f,233,y,value,9.6,False,INK,'right')
    line(f,8,314,233,314,EDGE,.55)
    txt(f,8,325,'Variance of the sum',9.8,True)
    txt(f,233,325,f'{total:,.2f}',9.8,True,INK,'right')
    txt(f,8,345,'24 h change in RMSE with E3',10.2,True)
    txt(f,8,359,'Highest-output channel changed',9.4)
    txt(f,233,359,f'{leader.delta_rmse_contribution_kw:+.4f} kW',9.6,True,ORANGE,'right')
    txt(f,8,372,'Remaining targets',9.4)
    txt(f,233,372,f'{e.delta_rmse_kw-leader.delta_rmse_contribution_kw:+.4f} kW'.replace('-','−'),9.6,False,INK,'right')
    txt(f,8,385,'All targets',9.5,True)
    txt(f,233,385,f'{e.delta_rmse_kw:+.2f} kW',9.7,True,INK,'right')
    txt(f,8,401,f'Highest-output channel changed in {int(leader.n):,} of {int(e.n_usable):,} pairs.',9.1,False,SUB)
    # Independent endpoint positions on a common [0,1] axis. A hollow diamond also shows exact ties.
    emblem=[Line2D([],[],color=BLUE,ms=5.2,marker='o',ls='none',label='Validation'),
            Line2D([],[],mec=ORANGE,mfc='none',ms=5.4,mew=1.1,marker='D',ls='none',label='Post hoc (test)')]
    key(f,emblem,372,39,gap=1.45,fontsize=9.5)
    x0=317;x1=454
    barrows=[]
    for i,mo in enumerate(range(4,8)):
        top=66+i*78.4
        txt(f,253,top+28,MONTHS[mo-3],9.8,True)
        for j,h in enumerate(H):
            ypos=top+14*j
            z=dr.loc[(mo,h)]
            mark=abs(z.drift)>=.39999
            barrows.append((ypos,z,mark))
            if mark:rect(f,274,ypos-6.7,498,ypos+6.7,'#FFF0E1')
            txt(f,307,ypos,HL[j],9.2,mark,SUB,'right')
            delta=f'{z.drift:+.3f}'.replace('-','−') if abs(z.drift)>.00001 else '0.000'
            txt(f,495,ypos,delta,9.2,mark,ORANGE if mark else INK,'right')
        if i<3:line(f,253,top+67.2,496,top+67.2,LIGHT)
    txt(f,307,52,'Lead',9.2,True,SUB,'right')
    txt(f,493,52,r'$\Delta\lambda_h$',9.7,True,SUB,'right')
    for tval in [0,.25,.5,.75,1]:
        loc=x0+(x1-x0)*tval
        line(f,loc,60,loc,364,LIGHT,.55)
        txt(f,loc,374,f'{tval:g}',9.1,False,SUB,'center')
    txt(f,(x1+x0)/2,52,r'Residual share $\lambda_h$',9.2,True,SUB,'center')
    for y,z,mark in barrows:
        v=x0+(x1-x0)*z.validation_lambda
        q=x0+(x1-x0)*z.test_grid_lambda
        line(f,v,y,q,y,'#AF551B' if mark else '#8497A4',1.45 if mark else 1.0)
        for u,marker,fc,ec,ms,ew in [(v,'o',BLUE,'white',5.4,.55),(q,'D','none',ORANGE,5.4,1.15)]:
            f.add_artist(Line2D([u/W],[1-y/f.ht],transform=f.transFigure,marker=marker,markersize=ms,
                               markerfacecolor=fc,markeredgecolor=ec,markeredgewidth=ew,ls='none',zorder=5))
    txt(f,375,399,r'$\Delta\lambda_h$ = post hoc weight $-$ validation weight',9.4,False,INK,'center')
    return f

