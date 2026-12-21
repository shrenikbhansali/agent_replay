"""Draw the four-seed interaction and the non-overlap checks from the frozen analysis."""
from skills_fig import *
def interval(ax,u,y,c,mark='o',label=None):
    v,lo,hi=[100*float(u[k])for k in ('mean','lo','hi')]
    ax.plot([lo,hi],[y,y],lw=1.4,color=c,solid_capstyle='round')
    ax.plot([v],[y],marker=mark,ms=5.2,mfc=c,mec='white',mew=.6,lw=0,label=label)
    return v,lo,hi
def main():
    f,(a,b)=plt.subplots(1,2,figsize=(6.6,1.86),gridspec_kw={'width_ratios':[1.1,1]})
    f.subplots_adjust(left=.12,right=.984,wspace=.53,bottom=.22,top=.79)
    def design(ax,t,xt,lab):
        floating(ax)
        ax.grid(axis='x',color=SEAM,lw=.58)
        ax.set_title(t,loc='left',pad=19,fontweight='bold',fontsize=8.35)
        ax.axvline(0,lw=.88,color=SLATE,ls=(0,(2,1.8)),zorder=0)
        ax.set_xticks(xt)
        ax.set_xlabel(lab,labelpad=3)
        ax.tick_params(axis='y',colors=INK)
    design(a,'A   Which search wins?',[-6,-3,0,3,6],'Together minus apart (points)')
    design(b,'B   How much does practice change this?',[0,3,6,9,12],'Three-way interaction (points)')
    info={m:read('api','test272_confirm_primary_m'+str(m)+'_summary')for m in (1,7)}
    for j,(m,p)in enumerate([(1,'visible'),(1,'pair'),(7,'visible'),(7,'pair')]):
        u=3-j
        if j%2==0:a.axhspan(u-.45,u+.45,color='#F3F7F9',zorder=-3)
        for i,(addr,name,c,mark)in enumerate([('random','Random read',B,'o'),('fill','Targeted read',R,'s')]):
            row=take(info[m],subset='all',policy=p,metric=addr+'_gap')
            v,l,r=interval(a,row,u+.106-.212*i,c,mark,name if j==0 else None)
            left=v<0
            a.text(l-.23 if left else r+.23,u+.106-.212*i,f'{v:+.1f}',fontsize=6.35,va='center',ha='right'if left else'left',color=c)
    a.axhline(1.5,color=SEAM,lw=.8)
    a.set_yticks([3,2,1,0],labels=['1B   Single','1B   Paired','7B   Single','7B   Paired'])
    a.set_xlim(-7.65,8.3);a.set_ylim(-.52,3.52)
    for j,(key,label)in enumerate([('all','All requests'),('novel','Fresh calls'),('seen','Both seen'),('held','Any new')]):
        if j%2==0:b.axhspan(3-j-.45,3-j+.45,color='#F3F7F9',zorder=-3)
        for i,(m,c,mark)in enumerate([(1,SLATE,'o'),(7,T,'D')]):
            row=take(info[m],subset=key,policy='pair--visible',metric='address')
            v,l,r=interval(b,row,3-j+.143-.286*i,c,mark,str(m)+'B writer'if j==0 else None)
    b.set_yticks([3,2,1,0],labels=['All requests','Fresh calls','Both seen','Any new'])
    b.set_xlim(-.2,12.17);b.set_ylim(-.52,3.52)
    for ax in (a,b):ax.legend(loc='lower left',bbox_to_anchor=(-.045,1.015),ncol=2,fontsize=6.6,columnspacing=1.3,handletextpad=.22,borderaxespad=0,handlelength=1.3)
    save(f,'skill_confirm')
if __name__=='__main__':main()

