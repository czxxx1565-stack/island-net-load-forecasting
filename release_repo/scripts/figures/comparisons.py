"""Figures 2–6. Values are always computed from unrounded observations or scores."""
from style import *
def baseline():
    main=matrix(read(T1).query('Table==4'))
    tn=read('t03_timesnet_metrics').set_index('horizon_steps').loc[H]
    new=matrix(read('t09_baseline_metrics'),value='RMSE')
    np.testing.assert_allclose(tn.original_RMSE_kW,main.loc['TimesNet'],atol=1e-10,rtol=0)
    assert np.array_equal(np.round(tn.single_RMSE_kW.values,2),[99.85,109.20,114.46,111.34,116.43])
    values={'fusion':main.loc['Proposed'],'direct':main.loc['Direct XGB'],'linear':main.loc['DLinear'],
       'patch':main.loc['PatchTST'],'it':main.loc['iTransformer'],'tn':tn.single_RMSE_kW,
       'equal':new.loc['Direct XGB + DLinear (50/50)'],'ets':new.loc['Seasonal ETS']}
    names={'fusion':LABEL,'direct':'Direct XGBoost','linear':'DLinear','it':'iTransformer',
           'patch':'PatchTST','tn':'TimesNet (single origin)','ets':'Seasonal ETS',
           'equal':'Equal blend (0.5 Direct XGB + 0.5 DLinear)'}
    f=canvas(477);x=np.arange(5)
    for idx,(t,b,tags) in enumerate([(32,145,['fusion','direct','linear','equal']),
                                 (195,308,['fusion','tn','patch','it']),(357,437,['fusion','ets'])]):
        ax=axes(f,53,t,491,b)
        yl,yt=((65,145),[70,85,100,115,130,145]) if idx<2 else ((58,233),[70,120,170,220])
        polish(ax,x,'Forecast horizon' if idx==2 else '',xt=HL,ylim=yl,yt=yt,xlim=(-.205,4.205))
        curves=[]
        for k in tags:
            y=values[k].values
            assert y.min()>yl[0] and y.max()<yl[1]
            opt={'ms':7.2,'mfc':'none','zorder':5} if k=='it' else {}
            curves.append(plot(ax,x,y,k,names[k],**opt))
        if idx==2:
            for j,u in enumerate(values['ets'].values):
                ax.annotate(f'{u:.2f}',(j,u),xytext=(0,7),textcoords='offset points',ha='center',va='bottom',
                            color=RED,fontsize=9.1)
        txt(f,12,t-17,'('+chr(97+idx)+')',10.8,True)
        key(f,curves,266,t-17,gap=1.15 if idx==0 else 1.65,fontsize=9.1 if idx==0 else 9.6)
    return f
def ablation():
    raw=matrix(read(T1).query('Table==5'))
    names=['Without E3','Without online correction','Equal weights','Rolling residual']
    diff=100*(raw.loc[names].div(raw.loc['Proposed'])-1)
    np.testing.assert_allclose(diff[96].round(2),[-.32,2.11,-.67,5.18])
    f=canvas(216)
    left=154;right=497;top=47;bottom=177;w=(right-left)/5;h=(bottom-top)/4
    txt(f,8,13,'RMSE change relative to Fusion model (%)',11,True)
    txt(f,8,33,'Ablation',10,True,SUB)
    for j,v in enumerate(HL):txt(f,left+(j+.5)*w,33,v,10,True,SUB,'center')
    line(f,8,44,496,44,EDGE,.65)
    rows=['Without E3','Without online correction','Equal weights (E1–E3)','Residual branch only']
    for i,label in enumerate(rows):
        y=top+i*h
        txt(f,8,y+h/2,label,9.7)
        if i:line(f,8,y,149,y,LIGHT,.6)
        for j in range(5):
            v=diff.iat[i,j];l=left+j*w
            light=np.array(mpl.colors.to_rgb('#FAFBFC'))
            # Symmetric square-root intensity. Positive and negative values share one magnitude scale.
            base=np.array(mpl.colors.to_rgb('#175888' if v<0 else '#973B13'))
            amt=min(1,np.sqrt(abs(v)/16))
            fill=light+(base-light)*amt
            rect(f,l+.8,y+.8,l+w-.8,y+h-.8,fill)
            txt(f,l+w/2,y+h/2,f'{v:+.2f}'.replace('-','−'),10.0,amt>.54,
                'white' if amt>.70 else '#0A1C2B','center')
    line(f,8,179,496,179,EDGE,.65)
    rect(f,11,192,21,202,'#256694');txt(f,27,197,'Lower RMSE (−)',9.5)
    rect(f,137,192,147,202,'#A2441E');txt(f,153,197,'Higher RMSE (+)',9.5)
    txt(f,495,197,'Fusion model at 0%',9.5,False,SUB,'right')
    return f

def window():
    t=read(T1).query('Table==7').copy()
    t['days']=t['Manuscript row label'].astype(int)
    d=matrix(t,'days').sort_index()
    assert list(d.index)==[1,3,7,14]
    assert t[t.days>1].n.eq(2865).all()
    assert t[t.days==1].set_index('horizon').loc[H].n.tolist()==[2841,2838,2826,2819,2819]
    f=canvas(342);ax=axes(f,53,26,432,298)
    polish(ax,d.index,'Error history window (days)',ylim=(65,110),yt=np.arange(65,111,5),xlim=(.22,14.83))
    ax.axvspan(6.55,7.45,fc='#EBF3F9',zorder=-2)
    ax.axvline(7,ls=(0,(2,3)),color='#A5C0D0',lw=.8,zorder=-1)
    names=['fusion','linear','patch','direct','it']
    for i,h in enumerate(H):
        vals=d[h].to_numpy();tag=names[i];cc=STYLE[tag][0]
        plot(ax,d.index,vals,tag,HL[i],ls='-',lw=1.5,ms=5.2)
        ax.text(1.025,vals[-1],HL[i],transform=ax.get_yaxis_transform(),fontsize=10,color=cc,fontweight='bold',va='center')
        for j,(u,v) in enumerate(zip(d.index,vals)):
            dy=-9.5 if i in (0,2,3) else 9.5
            ax.annotate(f'{v:.2f}',(u,v),xytext=(0,dy),textcoords='offset points',ha='center',
                         va='center',fontsize=9.0,color=INK,weight='bold' if u==7 else 'normal',
                         bbox=dict(fc='#EBF3F9' if u==7 else 'white',ec='none',pad=.1))
    txt(f,53,12,'Fusion model',10.5,True,INK)
    txt(f,445,12,'Horizon',9.8,True,SUB)
    for a in ax.get_xticklabels():
        if a.get_text()=='7':a.set_weight('bold');a.set_color(BLUE)
    return f

def training():
    src=read(T1).query('Table==8')
    g=src.groupby(['training_days','method'])['RMSE (kW)']
    assert g.size().eq(5).all()
    d=g.mean().unstack()
    aux=read('t01_table8_means').pivot(index='training_days',columns='method',values='RMSE (kW)')
    np.testing.assert_allclose(d,aux.loc[d.index,d.columns],rtol=0,atol=1e-10)
    f=canvas(261);ax=axes(f,54,33,491,217)
    x=d.index.astype(int).to_numpy()
    polish(ax,x,'Training target window (days)','Mean RMSE (kW)',ylim=(88,115.5),
           yt=[90,95,100,105,110,115],xlim=(22,158))
    handles=[]
    for k,tag,name,dy in [('Proposed','fusion',LABEL,-11),('Direct XGB','direct','Direct XGBoost',10),('DLinear','linear','DLinear',10)]:
        y=d[k].to_numpy()
        handles.append(plot(ax,x,y,tag,name))
        for u,v in zip(x,y):
            ax.annotate(f'{v:.2f}',(u,v),xytext=(0,dy),textcoords='offset points',ha='center',va='center',
                fontsize=9.3,color=STYLE[tag][0],fontweight='bold' if tag=='fusion' else 'normal')
    key(f,handles,271,13,gap=2.65,fontsize=9.8)
    return f

def rolling():
    table=read(T1).query('Table==9')
    xtra=read('t05_march_metrics')
    adapt=read('t05_weight_drift')
    idx=[3,4,5,6,7]
    keys=[('Rolling residual','residual','residual_RMSE'),('DLinear','linear','linear_RMSE'),
          ('Proposed','fusion','fixed_RMSE')]
    values={}
    for method,branch,col in keys:
        reference=matrix(table[table.method==method],'month').sort_index()
        monthly=matrix(adapt,'month',col).sort_index()
        np.testing.assert_allclose(reference,monthly,atol=1e-10,rtol=0)
        march=xtra[xtra.method==branch].set_index('horizon').loc[H].RMSE
        values[branch]=np.r_[march.mean(),reference.mean(axis=1)]
    values['adapt']=matrix(adapt,'month','adaptive_RMSE').sort_index().mean(axis=1).values
    assert len(values['adapt'])==4
    f=canvas(351)
    ax=axes(f,55,51,490,241)
    polish(ax,idx,None,'Mean RMSE (kW)',xt=MONTHS,ylim=(60,182),yt=[60,80,100,120,140,160,180],xlim=(2.43,7.57))
    ax.tick_params(axis='x',labelbottom=False)
    hs=[]
    for tag,name in [('residual','Residual branch'),('linear','DLinear'),('fusion',r'Fusion model (fixed $\lambda_h$)'),
                     ('adapt',r'Fusion model (causal adaptive $\lambda_h$)')]:
        x=idx[1:] if tag=='adapt' else idx
        y=values[tag]
        kw=dict(ms=8.3,mew=1.1) if tag=='adapt' else dict(ms=6.0)
        hs.append(plot(ax,x,y,tag,name,**kw))
        if tag!='adapt':
            ax.annotate(f'{y[0]:.2f}',(3,y[0]),xytext=(-8,0),
                textcoords='offset points',ha='right',va='center',color=STYLE[tag][0],fontsize=9.2,fontweight='bold',
                bbox=dict(fc='white',ec='none',pad=.25))
    key(f,hs,267,23,ncol=2,fontsize=9.7,gap=3.0,align='center')
    # A zero-centred strip makes sub-kW differences legible without moving the lines.
    delta=values['adapt']-values['fusion'][1:]
    assert np.allclose(np.round(delta,2),[-1.42,-2.10,-.63,.04])
    txt(f,54,256,'Adaptive minus fixed RMSE (kW)',9.6,True)
    ax2=axes(f,55,266,490,310)
    ax2.set_xlim(*ax.get_xlim());ax2.set_ylim(-2.62,.64)
    ax2.spines['left'].set_visible(False);ax2.set_yticks([])
    ax2.set_xticks(idx,MONTHS);ax2.tick_params(axis='x',length=0)
    ax2.axhline(0,color=EDGE,lw=.75,zorder=1)
    ax2.bar(idx[1:],delta,width=.29,fc='#E19763',edgecolor=ORANGE,lw=.65,zorder=2)
    ax2.text(3,-1,'N/A',ha='center',va='center',fontsize=9.2,color=SUB)
    for u,v in zip(idx[1:],delta):
        ax2.text(u+.22,-1.04,f'{v:+.2f}'.replace('-','−'),ha='left',va='center',color=INK,fontsize=9.4)
    ax2.set_xlabel('Test month in 2022')
    return f

