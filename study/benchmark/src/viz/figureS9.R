# Two readout procedures for the same activated representation. All endpoints are paired.
source("src/viz/common.R")
figid <- "FigS9"
a <- gettab("a");b <- gettab("b")
a$model <- factor(a$model,levels=gfit)
a$loss <- factor(a$loss,levels=c("Joint","Label"),labels=c("Joint loss","Labels only"))
stopifnot(nrow(a)==72,nrow(b)==36,max(c(a$refit_gain,a$trained_gain))<.045,min(c(a$refit_gain,a$trained_gain))>-.072)
ticks <- c(-.06,-.03,0,.03)
cmp <- ggplot(a,aes(refit_gain,trained_gain))+
  geom_hline(yintercept=0,colour="grey62",linewidth=.145,linetype="43")+
  geom_vline(xintercept=0,colour="grey62",linewidth=.145,linetype="43")+
  geom_abline(slope=1,intercept=0,linewidth=.2,colour=axiscol)+
  geom_point(aes(colour=cell,shape=cell),size=1.39,stroke=0,alpha=.83)+
  scale_colour_manual(values=c(HepaRG=H,MCF7=B))+
  scale_shape_manual(values=c(HepaRG=16,MCF7=15))+
  scale_x_continuous(limits=c(-.074,.047),expand=c(0,0),breaks=ticks,labels=fmt)+
  scale_y_continuous(limits=c(-.074,.047),expand=c(0,0),breaks=ticks,labels=fmt)+
  facet_grid(rows=vars(loss),cols=vars(model))+
  coord_fixed()+labs(x="Change in AUROC with a new logistic readout",y="Change in AUROC with the trained head")+
  theme(strip.text.y.right=element_text(angle=270),panel.spacing.x=mm(4.6),panel.spacing.y=mm(4.18),
        plot.margin=margin(.55,.4,.3,.39,unit="mm"))
stopifnot(min(b$mean_lo)>-.03,max(b$mean_hi)<.03)
b$control <- factor(b$control,levels=0:2,labels=c("New logistic readout","Head only","Fingerprint MLP"))
b$y <- 7-(2*(match(b$model,gfit)-1)+match(b$loss,c("Joint","Label")))+ifelse(b$base=="Q",.155,-.155)
labs1 <- rev(paste(rep(gfit,each=2),rep(c("joint loss","labels only"),3),sep=", "))
q <- ggplot(b,aes(mean,y,colour=base,shape=base))+
    geom_vline(xintercept=0,linewidth=.18,colour=dimc,linetype="32")+
    geom_errorbar(aes(xmin=mean_lo,xmax=mean_hi),width=.107,linewidth=.232,orientation="y")+
    geom_point(size=1.47,stroke=.032)+
    scale_x_continuous(limits=c(-.03,.03),breaks=c(-.02,0,.02),labels=fmt,expand=c(0,0))+
    scale_y_continuous(limits=c(.48,6.52),breaks=1:6,labels=labs1,expand=c(0,0))+
    scale_colour_manual(values=c(Q=Q,QS=QS))+scale_shape_manual(values=c(Q=16,QS=15))+
    labs(x="Mean difference in AUROC (trained head − control)",y=NULL)+
    facet_grid(cols=vars(control))+classic_x+theme(panel.spacing.x=mm(5.12),
    plot.margin=margin(.73,1.86,.27,1.9,unit="mm"))
draw <- function(){
 letter(.64,2.93,"a")
 key(68.3,2.93,"HepaRG",H,16)
 key(91.62,2.93,"MCF-7",B,15)
 areas(cmp,0,7.13,174,110.67)
 letter(.65,123.4,"b")
 key(65.,123.4,"QSAR",Q,16)
 key(87.12,123.4,"QSAR ensemble",QS,15)
 areas(q,.2,127.82,173.5,58.8)
}
plotpaper(figid,188.32,draw)
