import fig4 as m
import numpy as np
p=m.Plate('Fig4',195.3)
m.adjacent(p)
m.publication_type(p.fig)
p.fig.canvas.draw()
a=p.fig.axes[1]
xy=a.transData.transform(m.rankdata('adjacent').query("design=='paired'")[['delta_eight','delta_measured']].values)
all_clear=True
for t in a.texts:
    b=t.get_window_extent(p.fig.canvas.get_renderer())
    dx=np.maximum(np.maximum(b.x0-xy[:,0],xy[:,0]-b.x1),0)
    dy=np.maximum(np.maximum(b.y0-xy[:,1],xy[:,1]-b.y1),0)
    d=np.hypot(dx,dy)*72/p.fig.dpi-np.sqrt(5.55)/2
    print(t.get_text(),float(d.min()).__round__(3),'pt minimum clear space')
    if d.min()<.2:all_clear=False
assert all_clear
print('PASS')
