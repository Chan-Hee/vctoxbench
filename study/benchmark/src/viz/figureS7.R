source("src/viz/common.R")
figid <- "FigS7"
a <- gettab("a")
z <- gettab("bc")
stopifnot(nrow(z)==36,nrow(a)==180)
hue <- c(Q=Q,V=V,M=M); fill <- hue; shape <- c(Q=15,V=16,M=18)
a$endpoint <- factor(a$endpoint,levels=ends,labels=en)
a$cohort <- factor(a$cohort,levels=settings,labels=cx)
a$method <- factor(a$method,levels=c("Q","V","M"))
stopifnot(max(a$predicted)<.75,max(a$observed)<.75)
labp <- function(v)paste0(round(v*100),"%")
ref <- ggplot(a,aes(predicted,observed,colour=method,fill=method,shape=method,group=method))+
 geom_abline(intercept=0,slope=1,colour=dimc,linetype="32",linewidth=.17)+
 geom_line(alpha=.85,linewidth=.227,lineend="round")+
 geom_point(size=.97,stroke=.045,alpha=.86)+
 facet_grid(rows=vars(cohort),cols=vars(endpoint))+
 scale_x_continuous(limits=c(-.026,.75),breaks=c(0,.3,.6),labels=c("0","0.3","0.6"),expand=c(0,0))+
 scale_y_continuous(limits=c(-.026,.75),breaks=c(0,.3,.6),labels=c("0","0.3","0.6"),expand=c(0,0))+
 scale_fill_manual(values=fill)+scale_colour_manual(values=hue)+scale_shape_manual(values=shape)+
 labs(x="Mean predicted probability",y="Observed fraction positive")+
 coord_fixed()+
 theme(panel.spacing.x=mm(3.18),panel.spacing.y=mm(4.0),strip.text.y.right=element_text(angle=270,size=6.51,face="plain"),
       axis.text=element_text(size=6.07),plot.margin=margin(.4,0,.1,.7,unit="mm"))
dt <- subset(z,method!="Q")
dt$cohort <- factor(dt$cohort,levels=settings,labels=cx)
dt$pos <- match(dt$endpoint,ends)+ifelse(dt$method=="V",-.13,.13)
make <- function(metric,lb,rg,ticks){
 dt$est <- dt[[metric]]
 dt$lo <- dt[[paste0(metric,"_lo")]]
 dt$hi <- dt[[paste0(metric,"_hi")]]
 stopifnot(min(dt$lo)>rg[1],max(dt$hi)<rg[2])
 ggplot(dt,aes(pos,est,colour=method,fill=method,shape=method))+
  geom_hline(yintercept=0,linewidth=.17,linetype="32",colour=dimc)+
  geom_errorbar(aes(ymin=lo,ymax=hi),width=.09,linewidth=.216)+
  geom_point(size=1.57,stroke=.032,alpha=.97)+
  facet_grid(cols=vars(cohort))+
  scale_x_continuous(limits=c(.51,6.49),breaks=1:6,labels=en,expand=c(0,0))+
  scale_y_continuous(limits=rg,breaks=ticks,labels=fmt,expand=c(0,0))+
  scale_fill_manual(values=fill)+scale_colour_manual(values=hue)+scale_shape_manual(values=shape)+
  labs(x=NULL,y=lb)+classic_y+
  theme(axis.ticks.x=element_blank(),axis.text.x=element_text(size=6.5,colour=ink),
       strip.text.x=element_text(size=6.48,margin=margin(0,0,3,0)),
       panel.spacing.x=mm(5.65),plot.margin=margin(.5,1.1,0,.8,unit="mm"))
}
b <- make("ap_diff","Change in average precision",c(-.063,.256),seq(-.05,.25,.05))
c0 <- make("brier_diff","Change in Brier score",c(-.042,.015),(-4:1)*.01)
draw <- function(){
  letter(.62,2.92,"a")
  key(33.,2.92,"QSAR",Q,15)
  key(51.24,2.92,"QSAR + predicted RNA",V,16)
  key(89.,2.92,"QSAR + measured RNA",M,18)
  rule(126.2,2.92,130.45,2.92,dimc,.61,"32")
  lt(132.,2.92,"Ideal calibration",5.97)
  areas(ref,0,7.64,174,65.7)
  letter(.62,78.7,"b")
  areas(b,0,78.8,174,44.47)
  letter(.62,130.86,"c")
  areas(c0,0,130.96,174,44.47)
}
plotpaper(figid,177.,draw)
