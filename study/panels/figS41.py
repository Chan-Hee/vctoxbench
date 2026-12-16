"""Compare the group contrast with intact candidate profiles after reassignment."""
from followup import *
from matplotlib.patches import Rectangle

NEAR, RANDOM = "#43A8AB", "#EF9665"
ORDER = [*MODELS, "M2"]
LAB = [*LABELS, "Measured RNA"]


def draw():
    hist = table(B,"exchange_draws")
    meta = table(B,"profile_exchange").query("dose==100 and bins==10 and score=='paired'")
    assert len(meta)==18 and len(hist)==90000
    plate=Plate("FigS41",140)
    for i,(x,col,txt) in enumerate([(22,NEAR,"Within QSAR deciles"),(67,RANDOM,"Random, matched counts")]):
        plate.ax.add_patch(Rectangle((x,1.65),3.45,2.36,facecolor=col,edgecolor=edge(col,.76),lw=.42))
        plate.lt(x+4.8,2.84,txt,8)
    plate.ax.plot(125.5,2.84,marker="D",mfc=INK,mec=INK,ms=3.4,ls="")
    plate.lt(128.7,2.84,"Original profiles",8)
    for idx,(cell,title) in enumerate([("MCF7","MCF-7, 6 h"),("HepaRG","HepaRG, 24 h")]):
        left=23.8+idx*76.5
        t=meta[meta.setting==cell].set_index("source")
        heading(plate,(.9 if idx==0 else left-3.4),10.0,chr(97+idx),"")
        plate.txt(left+35.2,10.3,title+" (n = "+str(t.n.iloc[0])+")",8,INK,True)
        a=plate.axes(left,15.4,71.2,110.7)
        a.set(xlim=(-.75,.80),ylim=(8.64,-.58),xticks=np.arange(-.6,.81,.2),yticks=np.arange(9))
        a.set_yticklabels(LAB if idx==0 else [""]*9)
        a.tick_params(axis="y",length=0,pad=5)
        a.spines["left"].set_visible(False)
        a.axvline(0,color="#878F99",lw=.5,ls=(0,(3,2.5)),zorder=1)
        a.axhline(7.53,color="#A5ACB3",lw=.4)
        for row,name in enumerate(ORDER):
            z=hist[(hist.setting==cell)&(hist.source==name)]
            assert len(z)==5000
            a.axhline(row,ls="-",color="#E5E7EA",lw=.3,zorder=.3)
            for col,sign,k in [(NEAR,-1,"exchange"),(RANDOM,1,"random")]:
                lo,q1,md,q3,hi=np.quantile(z[k],[.025,.25,.5,.75,.975])
                assert np.isclose(md,t.at[name,k+"_median"])
                mid=row+sign*.183
                a.hlines([mid,mid],[lo,q3],[q1,hi],color=edge(col),lw=.63,zorder=2)
                a.plot([lo,hi],[mid,mid],marker="|",ls="",ms=3.25,mew=.56,color=edge(col))
                if q1!=q3:
                    a.add_patch(Rectangle((q1,mid-.101),q3-q1,.202,
                                lw=.53,edgecolor=edge(col,.78),facecolor=col,alpha=.77,zorder=4))
                a.vlines(md,mid-.101,mid+.101,color=edge(col,.28),lw=.75,zorder=5)
            a.plot(t.at[name,"observed"],row,marker="D",ls="",mfc=INK,mec="white",ms=4.55,mew=.56,zorder=6)
    plate.txt(97,136.2,"Agreement across 62 pathways (Spearman ρ)",8)
    export(plate,"Reassigning profiles between chemicals with similar QSAR scores")


if __name__=="__main__":
    draw()
