# Print dimensions and scales shared with journal.py. All legends use plot units or millimetres.
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(grid); library(scales)})
stopifnot(packageVersion("ggplot2") >= "4.0.1")
options(warn=1, scipen=8, stringsAsFactors=FALSE)
set.seed(9812L)
ff <- "Liberation Sans"
ink <- "#000000"; txt <- ink; dimc <- "#777777"; axiscol <- ink
white <- "#FFFFFF"
Q <- "#808080"; QS <- "#234E65"; V <- "#4EAFA6"; M <- "#495A9F"
H <- "#60B7AF"; B <- "#5B6BA9"; DIC <- "#E58050"
ends <- c("LDH","Ames","ARE","MMP","AhR","ERa")
en <- setNames(c("LDH","Ames","ARE","MMP","AhR","ERα"),ends)
settings <- c("HepaRG","MCF7")
cx <- setNames(c("HepaRG","MCF-7"),settings)
gfit <- c("PRnet","LDM","DeepICER")
mm <- function(x) unit(as.numeric(x),"mm")
tpos <- function(y) unit(1,"npc") - mm(y)
label <- function(x,y,text,z=6.25,co=ink,b=FALSE,just="centre",rot=0){
  stopifnot(all(z>=5.6))
  grid.text(text, x=mm(x), y=tpos(y), hjust=if(just=="left")0 else if(just=="right")1 else .5, vjust=.5,
            rot=rot,gp=gpar(fontfamily=ff,fontsize=z,col=co,fontface=if(b)"bold" else "plain",lineheight=1.02))
}
lt <- function(x,y,text,z=6.25,co=ink,b=FALSE) label(x,y,text,z,co,b,"left")
rt <- function(x,y,text,z=6.25,co=ink,b=FALSE) label(x,y,text,z,co,b,"right")
letter <- function(x,y,v)lt(x,y-.16,v,8.68,ink,TRUE)
rule <- function(x,y,x1,y1,co=ink,w=.37,linetype=1){
  grid.segments(mm(x),tpos(y),mm(x1),tpos(y1),gp=gpar(col=co,lwd=w,lty=linetype,lineend="round"))
}
key <- function(x,y,s,co,pch=16,z=5.98,size=1.87){
  grid.points(x=mm(x),y=tpos(y),pch=pch,size=mm(size),gp=gpar(col=co,fill=co,lwd=.27))
  lt(x+1.78,y,s,z,ink)
}
formatn <- function(x,n=2,sign=FALSE,zero=TRUE) {
  x <- round(x,n)
  s <- sprintf(paste0("%",if(sign)"+" else "",".",n,"f"),x)
  s[x==0] <- if(zero)"0" else sprintf(paste0("%.",n,"f"),0)
  gsub("-","−",s,fixed=TRUE)
}
fmt <- function(x) formatn(x)
readtab <- function(f) read.delim(f,quote="",comment.char="",check.names=FALSE)
gettab <- function(k)readtab(paste0("source/",figid,"/",k,".tsv"))
theme_set(theme_classic(base_size=6.52,base_family=ff,base_line_size=.13,base_rect_size=.13)+
  theme(text=element_text(colour=ink,family=ff,size=6.5),
  axis.text=element_text(size=6.06,colour=ink),
  axis.title=element_text(size=6.49,colour=ink),
  axis.text.x=element_text(margin=margin(t=1.64)),axis.text.y=element_text(margin=margin(r=1.68)),
  axis.title.x=element_text(margin=margin(t=2.73)),axis.title.y=element_text(margin=margin(r=3.02)),
  axis.line=element_line(linewidth=.119,colour=ink,lineend="round"),
  axis.ticks=element_line(linewidth=.119,colour=ink),
  axis.ticks.length=mm(.757), plot.margin=margin(1.1,1.1,1.1,1.1,unit="mm"),
  plot.title=element_text(size=6.51,colour=ink,face="plain",hjust=.5,margin=margin(b=3)),
  plot.subtitle=element_text(size=6.25,colour=ink),plot.title.position="panel",
  strip.background=element_blank(),strip.text=element_text(size=6.51,face="plain",color=ink,margin=margin(1,1,3,1)),
  panel.spacing=mm(2.83),legend.position="none",legend.title=element_text(size=6.16,colour=ink,face="plain"),
  legend.text=element_text(size=6.06,colour=ink),legend.key.size=mm(3),legend.key.spacing.x=mm(2.2),
  legend.box.margin=margin(0,0,0,0),legend.margin=margin(0,0,0,0),legend.spacing=mm(1.9),
  plot.background=element_rect(fill=NA,colour=NA),panel.background=element_rect(fill=NA,colour=NA)))
classic_x <- theme(axis.line.y=element_blank(),axis.ticks.y=element_blank())
classic_y <- theme(panel.grid=element_blank())

areas <- function(g,x,y,w,h){
  pushViewport(viewport(x=mm(x),y=tpos(y),width=mm(w),height=mm(h),just=c(0,1),clip="off"))
  if(inherits(g,"patchwork")) grid.draw(patchworkGrob(g)) else if(inherits(g,"ggplot"))grid.draw(ggplotGrob(g)) else grid.draw(g)
  popViewport()
}
plotpaper <- function(figid,height,draw,ww=174){
 stopifnot(ww<=174,height<=234)
 preview <- file.path("proofs",figid)
 dir.create("proofs",showWarnings=FALSE)
 dir.create("validation/art",showWarnings=FALSE,recursive=TRUE)
 page <- function(){
   grid.newpage()
   draw()
   dev.off()
 }
 pdfout <- function(out) cairo_pdf(paste0(out,".pdf"),width=ww/25.4,height=height/25.4,onefile=TRUE,family=ff,bg="white",fallback_resolution=600,antialias="default")
 pdfout(preview);page()
 ragg::agg_png(paste0(preview,".png"),width=ww,height=height,units="mm",res=194,background="white");page()
 if(Sys.getenv("VC_FINAL")=="1"){
   dst <- file.path(Sys.getenv("DM"),if(grepl("^FigS",figid))"Supplementary_Figures" else "Figures",figid)
   file.copy(paste0(preview,".pdf"),paste0(dst,".pdf"),overwrite=TRUE)
   svglite::svglite(paste0(dst,".svg"),width=ww/25.4,height=height/25.4,bg="white",fix_text_size=TRUE)
   page()
   cairo_ps(paste0(dst,".eps"),width=ww/25.4,height=height/25.4,onefile=FALSE,family=ff,bg="white",fallback_resolution=1200);page()
   ragg::agg_png(paste0(dst,".png"),width=ww,height=height,units="mm",res=360,background="white");page()
   ragg::agg_tiff(paste0(dst,".tif"),width=ww,height=height,units="mm",res=600,background="white",compression="lzw");page()
 }
 cat(figid,"ggplot2",as.character(packageVersion("ggplot2")),"patchwork",as.character(packageVersion("patchwork")),"\n")
}

