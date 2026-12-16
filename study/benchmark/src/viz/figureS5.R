# Nested exclusions, transfer and paired uncertainty in a second HepaRG series.
source("src/viz/common.R")
figid <- "FigS5"
a <- gettab("a")
b <- gettab("b")
u <- gettab("c")
r <- gettab("c_curve")
m <- c("Mean","kNN","Ridge","PR","LDM","DIC")
nn <- c("Mean","1-NN","Ridge","PRnet","LDM","DeepICER")
b$model <- factor(b$model,levels=m,labels=nn)
stopifnot(nrow(a)==5,nrow(b)==30,nrow(u)==8)
b$x <- match(b$key,a$key)
names1 <- c("All compounds","New parent","New scaffold","Unlisted in two sets","Unlisted in three sets")
a$group <- factor(a$key,levels=rev(a$key),labels=rev(paste0(a$key,"    ",names1)))
overview <- ggplot(a,aes(n,group))+
    geom_col(width=.62,fill=H)+geom_text(aes(label=n),size=5.93,size.unit="pt",family=ff,hjust=-.26)+
    scale_x_continuous(limits=c(0,376),breaks=seq(0,300,100),expand=c(0,0))+
    labs(x="No. of compounds",y=NULL,title="HepaRG (GSE296254)")+
    classic_x+theme(plot.margin=margin(.68,1.,.15,1.1,unit="mm"))
facetplot <- function(target){
  corr <- target=="rho"
  base <- if(corr)0 else 50
  y <- if(corr)"Mean Spearman ρ" else "Identification (%)"
  d <- b
  multiple <- if(corr)1 else 100
  d$score <- d[[target]]*multiple
  d$lo <- d[[paste0(target,"_lo")]]*multiple
  d$hi <- d[[paste0(target,"_hi")]]*multiple
  rg <- if(corr)c(-.046,.144) else c(44.9,65)
  tks <- if(corr)c(-.04,0,.04,.08,.12) else seq(45,65,5)
  bbb <- if(corr)fmt else function(u)formatn(u,0)
  stopifnot(min(d$lo)>=rg[1],max(d$hi)<=rg[2])
  col <- if(corr) "#5569A1" else "#369F94"
  z <- ggplot(d,aes(x=x,y=score))+
    geom_hline(yintercept=base,colour=dimc,linewidth=.173,linetype="32")+
    geom_line(aes(group=model),colour=col,linewidth=.26)+
    geom_errorbar(aes(ymin=lo,ymax=hi),width=.245,linewidth=.209,colour=col)+
    geom_point(colour=col,shape=16,size=1.2,stroke=.08)+
    scale_x_continuous(limits=c(.52,5.48),breaks=1:5,labels=a$key,expand=c(0,0))+
    scale_y_continuous(limits=rg,breaks=tks,labels=bbb,expand=c(0,0))+
    facet_grid(cols=vars(model))+
    labs(x=NULL,y=y)+classic_y+
    theme(panel.spacing.x=mm(2.74),plot.margin=margin(1.,1.18,1.22,1.1,unit="mm"))
  if(!corr)z <- z+theme(strip.text=element_blank())
  z
}
st <- facetplot("rho")/facetplot("id")+plot_layout(heights=c(1,1))
arm <- c("Q","Q+HV","Q+HDIC","Q+HM")
desc <- c("QSAR","QSAR + predicted RNA","QSAR + DeepICER","QSAR + measured RNA")
hues <- setNames(c(Q,V,DIC,M),arm)
r$arm <- factor(r$arm,levels=arm)
names2 <- c("ARE","MMP")
pos <- u$positive[match(names2,u$endpoint)]
r$ep <- factor(r$endpoint,levels=names2,labels=paste0(names2," (",pos,"/59 active)"))
ticks <- seq(0,1,.2)
labs0 <- function(u) ifelse(u==0|u==1,as.character(as.integer(round(u))),formatn(u,1))
curves <- ggplot(r,aes(x=false_positive,y=true_positive,colour=arm))+
    geom_abline(intercept=0,slope=1,colour=dimc,linewidth=.174,linetype="33")+
    geom_path(alpha=.9,linewidth=.31,linejoin="mitre",lineend="butt")+
    scale_colour_manual(values=hues)+coord_fixed()+
    scale_x_continuous(limits=c(-.013,1.013),expand=c(0,0),breaks=ticks,labels=labs0)+
    scale_y_continuous(limits=c(-.013,1.013),expand=c(0,0),breaks=ticks,labels=labs0)+
    facet_grid(cols=vars(ep))+labs(x="False positive rate",y="True positive rate")+
    theme(panel.spacing.x=mm(4.3),plot.margin=margin(.5,1.4,.4,1.25,unit="mm"))
gain <- subset(u,arm!="Q")
gain$arm <- factor(gain$arm,levels=rev(arm[-1]))
gain$endpoint <- factor(gain$endpoint,levels=names2)
contrast <- ggplot(gain,aes(gain,arm,colour=arm))+
    geom_vline(xintercept=0,colour=dimc,linewidth=.17,linetype="32")+
    geom_errorbar(aes(xmin=gain_lo,xmax=gain_hi),width=.15,linewidth=.24,orientation="y")+
    geom_point(size=1.42,shape=16,stroke=.08)+scale_colour_manual(values=hues)+
    scale_x_continuous(limits=c(-.21,.21),breaks=seq(-.2,.2,.1),labels=function(s)formatn(s,1))+
    scale_y_discrete(labels=rev(c("Predicted","DeepICER","Measured")))+
    facet_wrap(~endpoint,ncol=1)+classic_x+
    labs(x="Change in AUROC over QSAR",y=NULL)+
    theme(panel.spacing.y=mm(2.93),plot.margin=margin(.68,1.05,.2,1.,unit="mm"))
# a, b and c keep the same source keys as their cohort, fidelity and ROC records.
draw <- function(){
  letter(.6,2.9,"a")
  areas(overview,.3,6.46,60.,69.)
  letter(63.5,2.9,"b")
  areas(st,63.6,4.65,110.34,71.6)
  letter(.6,81.8,"c")
  letter(116.,81.8,"d")
  areas(curves,.35,86.7,112.65,61.13)
  areas(contrast,115.77,86.7,57.98,60.78)
  for(i in 1:4){
    x <- c(5.92,20.29,52.26,79.66)[i]
    rule(x,81.7,x+4.16,81.7,hues[i],1.12)
    lt(x+5.11,81.7,desc[i],5.77)
  }
}
plotpaper(figid,149.64,draw)
