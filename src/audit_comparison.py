"""Direction and precision figures for the audit paper. Reconstruct risk from the three moments."""
from audit_figs import *
import sys


def covmatrix(rows, method):
    r1,r2=sorted([r for r in rows if r['method']==method],key=lambda r:r['side'])
    a,b,d=float(r1['mse']),float(r2['mse']),float(r1['diff_mse'])
    assert d==float(r2['diff_mse'])
    cov=(a+b-d)/2
    assert cov**2<=a*b+1.e-17
    return np.array([[a,cov],[cov,b]])


def db_direction(ax):
    rows=[r for r in table('point/prior_law.csv') if int(r['source'])==26]
    assert all(r['dataset']=='dbpedia' and r['unit']=='olmo7_11_sequential' for r in rows)
    theta=np.linspace(0,np.pi,901)
    w=np.array([np.cos(theta),np.sin(theta)])
    def v(alg):
        return np.sum(w*(covmatrix(rows,alg)@w),axis=0)
    base=v('quota')
    grid(ax)
    ax.set_yticks([.7,1,1.3,1.6],['0.7','1.0','1.3','1.6'])
    ax.set_xticks([0,45,90,135,180],[r'$t_1$',r'$t_1+t_2$',r'$t_2$',r'$t_2-t_1$',r'$-t_1$'])
    ax.set_xlim(-5,185)
    ax.set_ylim(.53,1.91)
    ax.set_xlabel('Linear query on the same sample',labelpad=2.3)
    ax.set_ylabel('RMSE relative to quota',labelpad=3.1)
    ax.axhline(1,color=GRAY,lw=.9,ls=(0,(2,2)))
    for alg,col,ls in [('stopped',TEAL,'-'),('mixed',RED,'-')]:
        r=np.sqrt(v(alg)/base)
        print('DB',alg,'comparisons',r[::225],r.min(),r.max(),flush=True)
        ax.plot(np.degrees(theta),r,color=col,lw=1.4,ls=ls)
        ax.scatter(np.arange(5)*45,r[::225],s=16,edgecolors='white',color=col,lw=.5,zorder=3)
    ax.text(29,1.606,'Mixed, 3 batches',color=RED,fontweight='bold',fontsize=7.6,ha='left')
    ax.text(180,.69,'4 batches',color=TEAL,fontweight='bold',fontsize=7.6,ha='right')
    ax.plot([176,176],[.793,.959],lw=.65,color=TEAL)
    ax.text(0,1.725,'1.63',color=RED,ha='center',fontsize=7.25)
    ax.text(90,.562,'0.70',color=RED,ha='center',fontsize=7.25)
    ax.text(3,.81,'Quota',color=GRAY,fontsize=7.3)
    ax.plot([5,5],[.9,.97],lw=.55,color=GRAY)


def crossing(ax,fresh):
    data=table('audit/dense_prior.csv')+(table('audit/dense_fresh.csv') if fresh else [])
    grid(ax)
    x0=5624/(50000-2*5624)
    x=np.linspace(.17,1,250)
    y=1-1/(1+2*x0*(1-x))
    ax.fill_between(x,np.maximum(.004,y),.004,color='#deefec',alpha=.8)
    ax.set_yscale('log')
    ax.set_xlim(.154,1.023)
    ax.set_ylim(.004,1.27)
    ax.plot(x,np.maximum(.004,y),color=INK,lw=1.05)
    xx=21402/50000
    case=[r for r in data if int(r['study'])==89 and int(r['source'])==26]
    assert len(case)==2
    ax.plot([xx,xx],[1-float(r['v']) for r in case],color=INK,lw=.75,ls=(0,(2.,2.)))
    for r in data:
        high=float(r['observed'])>1
        col=RED if high else TEAL
        hi=r in case
        ax.scatter(float(r['x']),1-float(r['v']),s=32 if hi else 16,
                   marker='o' if int(r['study'])!=107 else 'D',color=col,
                   lw=.82 if hi else .34,edgecolors=INK if hi else 'white',zorder=6 if hi else 4)
    ax.set_yticks([.005,.01,.03,.1,.3,1],['0.5','1','3','10','30','100'])
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xticks([.2,.4,.6,.8,1],['20','40','60','80','100'])
    ax.set_xlabel('Current error rate  (%)',labelpad=2.8)
    ax.set_ylabel('Old error rate on hits  (%)',labelpad=2.6)
    ax.text(.716,.265,'Mixed worse',ha='center',fontweight='bold',color=RED,fontsize=7.5)
    ax.text(.218,.008,'Mixed better',ha='left',fontweight='bold',color=TEAL,fontsize=7.5)
    ax.text(xx+.026,.45,r'$t_1$',ha='left',color=INK,fontsize=8)
    ax.text(xx+.022,.023,r'$t_2$',ha='left',color=INK,fontsize=8)
    print('plotted',len(data),'range',min(1-float(r['v']) for r in data),max(1-float(r['v']) for r in data))


def reversal(fresh=True):
    fig=plt.figure(figsize=(6.74,2.10))
    left=fig.add_axes([.086,.227,.391,.654]);right=fig.add_axes([.6,.227,.386,.654])
    crossing(left,fresh);db_direction(right)
    for x,t in ((.016,'a    When does the mixed rule help?'),(.524,'b    One DBpedia update, different queries')):
        fig.text(x,.945,t,fontsize=8.4,color=INK,fontweight='bold',ha='left')
    save(fig,'reversal' if fresh else 'reversal_prior')


if __name__=='__main__':
    reversal(sys.argv[1:]!=['prior'])

