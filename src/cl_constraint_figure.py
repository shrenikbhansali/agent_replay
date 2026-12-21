"""Constructive witness and measured feasible sets over fixed logits."""
from cl_memory_fig import *
from itertools import product
def draw():
    f=plt.figure(figsize=(6.75,2.42))
    ax=f.add_axes([0,0,1,1]);ax.set(xlim=(0,675),ylim=(0,242));ax.set_axis_off()
    menus=np.asarray([[0,1,2,1],[1,2,0,0],[2,0,1,2]])
    scores=np.asarray([[8,0,0],[5,2,3],[5,2,1]])
    paths=np.array(list(product(range(3),repeat=3)))
    best=lambda a: max(a,key=lambda row:sum(scores[i,w]for i,w in enumerate(row)))
    def summarize(a):
        row=best(a)
        return ''.join('ABC'[v]for v in row),sum(scores[i,w]for i,w in enumerate(row))
    info=[summarize(a)for a in (paths,[r for r in paths if len(set(r))==3],menus.T)]
    assert info==[('AAA',18),('ACB',13),('ABC',11)]
    text(ax,1,228,'An example with three menus',9.4,bold=True)
    text(ax,325,228,'Exact execution on all 81 menus',9.4,bold=True)
    for x in (1,325):ax.plot([x,298 if x==1 else 674],[214,214],lw=.8,color=INK)
    text(ax,108,199,'Public entries',7.9,SUB,bold=True,ha='center')
    text(ax,241,199,'Action scores',7.9,SUB,bold=True,ha='center')
    for j in range(4):
        xp=66+j*29
        text(ax,xp,181,str(j+1),7.6,ha='center')
        for i in range(3):
            yp=162-i*21;v=menus[i,j]
            ax.add_patch(Rectangle((xp-13.5,yp-9.5),27,19,fc=LABEL[v],ec='none'))
            text(ax,xp,yp,'ABC'[v],7.4,(INK if v==1 else 'white'),bold=True,ha='center')
    for j in range(3):
        xp=210+j*32
        text(ax,xp,181,'ABC'[j],7.6,ha='center')
        for i in range(3):
            yp=162-i*21;v=scores[i,j]
            if j==0:ax.add_patch(Rectangle((xp-15,yp-9.5),30,19,fc='#CDE8E4',ec='none'))
            text(ax,xp,yp,str(v),7.6,bold=j==0,ha='center')
    for i in range(3):text(ax,1,162-i*21,'Menu '+str(i+1),7.3,SUB)
    ax.plot([1,298],[101,101],color=GRID,lw=.7)
    text(ax,1,88,'Allowed responses',7.6,SUB,bold=True)
    text(ax,207,88,'Winner',7.6,SUB,bold=True,ha='center')
    text(ax,292,88,'Score',7.6,SUB,bold=True,ha='right')
    for i,k in enumerate(['Any three answers','Each action once','One entry throughout']):
        py=67-i*23
        if i==2:ax.add_patch(Rectangle((0,py-10),298,20,fc='#EDF6F3',ec='none'))
        text(ax,1,py,k,7.8,TEAL if i==2 else INK,bold=i==2)
        text(ax,207,py,' '.join(info[i][0]),7.8,TEAL if i==2 else INK,bold=True,ha='center')
        text(ax,292,py,str(info[i][1]),7.8,TEAL if i==2 else INK,bold=True,ha='right')
    fields=['direct','count','per_orbit','rotate','display','permutation','entry']
    labels=['Any actions','Balanced counts','Balanced triples','Rotate actions','Use listed actions','All label swaps','One entry']
    data=[]
    for m in ('olmo1','olmo7'):
        r,=[r for r in read('nested_'+m+'/pooled') if r['subset']=='all'and r['orders']=='1']
        data.append([100*float(r[k])for k in fields])
    text(ax,325,198,'Constraints added',7.7,SUB,bold=True)
    def coord(v):return 469+1.63*v
    for tick in [0,25,50,75]:
        xp=coord(tick);ax.plot([xp,xp],[22,183],color=GRID,lw=.65,zorder=0)
        text(ax,xp,198,str(tick)+'%',7.1,SUB,ha='center')
    for p,k,c in [(634,'1B',INDIGO),(671,'7B',TEAL)]:
        text(ax,p,198,k,7.9,c,bold=True,ha='right')
    for i,title in enumerate(labels):
        py=174-i*24
        if i==6:ax.add_patch(Rectangle((324,py-10),350,20,fc='#EDF6F3',ec='none',zorder=-1))
        text(ax,325,py,title,7.6,bold=i==6)
        x,y=[a[i]for a in data]
        ax.plot([coord(x),coord(y)],[py,py],lw=1.4,color='#8197A3')
        ax.plot(coord(x),py,'o',ms=4.4,color=INDIGO,mec='white',mew=.55)
        ax.plot(coord(y),py,'D',ms=4.3,color=TEAL,mec='white',mew=.55)
        for p,k,c in [(634,x,INDIGO),(671,y,TEAL)]:text(ax,p,py,f'{k:.1f}',7.3,c,bold=i==6,ha='right')
    write(f,'constraints')
if __name__=='__main__':draw()
