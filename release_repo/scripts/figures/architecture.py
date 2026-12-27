"""Figure 1. Distances are in typographic points from the top left."""
from style import *

def architecture():
    f=canvas(603)
    ax=axes(f,0,0,W,f.ht)
    ax.set(xlim=(0,W),ylim=(f.ht,0));ax.axis('off')
    a,b,c=154,404,252
    C='#0E527D';D='#006451'; A='#ABC8DD';B='#98C9BF'
    def label(x,y,s,fs=9.6,bold=False,color=INK,**kw):
        return txt(f,x,y,s,fs,bold,color,'center',**kw)
    def box(l,t,r,b,fc='white',ec=A,lw=.8,**kw):
        rect(f,l,t,r,b,fc,ec,lw,4,z=.8,**kw)
    def edge(pts,col=SUB,arrow=True,dash=False):
        ax.plot(*zip(*pts),color=col,lw=1.02,ls=(0,(3,2)) if dash else '-',solid_joinstyle='round')
        if arrow:
            x,y=pts[-1]
            ax.add_patch(Polygon([(x-3.1,y-5.0),(x+3.1,y-5.0),(x,y)],closed=True,fc=col,ec='none',zorder=3))
    def down(x,y,z,col=SUB,dash=False):edge([(x,y),(x,z-1)],col,dash=dash)
    # Branch outlines sit underneath the connectors. A dashed outline identifies the new module.
    rect(f,7,74,301,397,'#F2F8FC',C,1.0,6,z=-1,linestyle=(0,(4,2.6)))
    rect(f,312,74,496,397,'#EFF8F6',D,1.0,6,z=-1)
    box(7,6,496,54,'#F1F5F8','#587285')
    label(c,20,r'Forecast origin $\tau$',11,True)
    label(c,39,r'Historical power $X_{\leq\tau}$   and   known calendar $C_{\tau+h}$',10.3)
    edge([(c,54),(c,63)],arrow=False)
    edge([(a,63),(b,63)],arrow=False)
    down(a,63,74,C);down(b,63,74,D)
    # Tabular branch
    label(a,88,'Tabular Residual Branch',11,True,C)
    label(a,104,'185 explicit features',10,True,C)
    label(a,120,'Historical power, lags, rolling statistics and ramps')
    label(a,133,'Calendar features and telemetry quality flag')
    label(a,153,'25 XGBoost models · 5 regressors × 5 horizons',9.6,True,C)
    edge([(a,160),(a,166)],C,False)
    edge([(59,166),(245,166)],C,False)
    for x,t,rows in [(59,'E1',['Current net-load','residual']),
                     (150,'E2',['Latest same-time-','of-day residual',r'Baseline time $<\tau$']),
                     (245,'E3',['Residual sum for','conventional units',r'$p_1$, $p_2$ and $p_3$'])]:
        l,r={59:(15,103),150:(107,193),245:(197,293)}[x]
        down(x,166,177,C)
        box(l,177,r,240)
        label(x,189,t,10.5,True,C)
        for j,s in enumerate(rows):
            label(x,(207 if len(rows)==2 else 203)+j*12.6,s,9.1)
        edge([(x,240),(x,249)],C,False)
    edge([(59,249),(245,249)],C,False)
    down(a,249,259,C)
    box(16,259,292,305)
    label(a,270,'7-day causal error window',10.2,True,C)
    label(a,283,r'Observed targets only    $\tau-7\,\mathrm{d}<q_i\leq\tau$',9.4)
    label(a,296,r'Inverse-RMSE weighting    $w_m \propto (\mathrm{RMSE}_m+\epsilon)^{-\gamma_h}$',9.5)
    down(a,305,319,C)
    box(16,319,292,361)
    label(a,332,'Dual online bias correction',10.1,True,C)
    label(a,348,r'Global $G_h$ and time-of-day $S_{h,s}$ with weights $\alpha_h$ and $1-\alpha_h$',9.4)
    down(a,361,374,C)
    label(a,384,r'Residual forecast   $\hat{y}_{\mathrm{RR},h}$',10.3,True,C)
    # Linear path
    label(b,88,'Sequence Linear Branch',10.9,True,D)
    label(b,104,'672 × 16 channels',10,True,D)
    label(b,120,'7 power and 8 calendar channels',9.5)
    label(b,133,'plus 1 telemetry quality flag',9.5)
    down(b,141,159,D)
    box(321,159,487,237,ec=B)
    label(b,173,'DLinear',10.6,True,D)
    label(b,190,'25-point moving average',9.6)
    label(b,204,'Trend and remainder',9.6)
    label(b,218,'Sum of two linear projections',9.5)
    down(b,237,252,D)
    box(321,252,487,301,ec=B)
    label(b,265,'96-step output per seed',10,True,D)
    label(b,283,'Select steps 1, 4, 16, 32 and 96',9.4)
    down(b,301,315,D)
    box(321,315,487,361,ec=B)
    label(b,327,'Online bias correction',10,True,D)
    label(b,341,'Correct each seed separately',9.5)
    label(b,353,'Average the 3 corrected forecasts',9.3)
    down(b,361,374,D)
    label(b,384,r'Linear forecast   $\hat{y}_{\mathrm{L},h}$',10.3,True,D)
    # Both branch outputs feed the fusion equation.
    down(a,397,416,C);down(b,397,416,D)
    box(7,416,496,484,'#E7F2FA',C,1.25)
    label(c,430,'Fusion model   ·   Horizon-specific fusion',11,True,C)
    label(c,450,r'$\hat{y}_{\mathrm{F}}(\tau+h\mid\tau)=\lambda_h\,\hat{y}_{\mathrm{RR},h}+(1-\lambda_h)\,\hat{y}_{\mathrm{L},h}$',12.2,False,INK)
    label(c,471,r'Rolling validation selects $\lambda_h$ for each horizon. Weights stay fixed during testing.',9.6)
    down(c,484,499,C)
    box(7,499,496,538,C,C,.9)
    label(c,511,'Multi-horizon net load forecasts',10.7,True,'white')
    label(c,526,'15 min     ·     1 h     ·     4 h     ·     8 h     ·     24 h',10,False,'white')
    down(c,538,554,SUB,True)
    box(7,554,496,596,'#FAFBFC',SUB,.9,linestyle=(0,(4,2.6)))
    label(c,567,'Rolling split conformal prediction intervals',10.4,True,INK)
    label(c,583,r'80% and 90% prediction intervals   ·   7-day causal calibration   $(q_i\leq\tau)$',9.6)
    visible=' '.join(x.get_text().lower() for x in f.texts)
    assert not any(bad in visible for bad in ['meteorological data','previous-month statistics','672 × 21','june validation','before t'])
    assert all(token in visible for token in ['672 × 16','185 explicit features','25 xgboost models','96-step','7-day causal'])
    return f

