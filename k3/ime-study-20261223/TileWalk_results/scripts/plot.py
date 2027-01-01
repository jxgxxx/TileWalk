from prepare import *
from html import escape
from statistics import median
from collections import defaultdict

def panel(name,title,xlabel,ylabel,points,diag=False):
    if not points:return
    width,height=760,395
    left,right,top,bottom=75,525,46,331
    xs=[p[0] for p in points];ys=[p[1] for p in points]
    if diag:xs=ys=xs+ys+[0]
    xmin,xmax=min(xs),max(xs);ymin,ymax=min(ys),max(ys)
    dx=(xmax-xmin)*.08 or 1;dy=(ymax-ymin)*.1 or 1
    xmin-=dx;xmax+=dx;ymin-=dy;ymax+=dy
    def x(v):return left+(v-xmin)/(xmax-xmin)*(right-left)
    def y(v):return bottom-(v-ymin)/(ymax-ymin)*(bottom-top)
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="395" viewBox="0 0 760 395">','<rect width="100%" height="100%" fill="white"/>','<g font-family="Arial, sans-serif" font-size="13" fill="#17253b">']
    def text(a,b,s,anchor='middle',extra=''):
        svg.append(f'<text x="{a}" y="{b}" text-anchor="{anchor}" {extra}>{escape(str(s))}</text>')
    def line(a,b,c,d,col):svg.append(f'<path d="M{a} {b} L{c} {d}" stroke="{col}" stroke-width="1.1"/>')
    text(left,24,title,'start','font-size="16" font-weight="bold"')
    for i in range(6):
        v=ymin+i*(ymax-ymin)/5
        line(left,y(v),right,y(v),'#e2e6eb');text(left-9,y(v)+4,f'{v:.1f}','end')
    line(left,bottom,right,bottom,'#667085');line(left,top,left,bottom,'#667085')
    ticks=sorted(set(xs)) if len(set(xs))<=7 else [xmin+i*(xmax-xmin)/5 for i in range(6)]
    for v in ticks:text(x(v),bottom+21,f'{v:.1f}' if diag else f'{v:g}')
    if diag:
        line(x(0),top,x(0),bottom,'#8493a6');line(left,y(0),right,y(0),'#8493a6')
        line(x(min(xs)),y(min(xs)),x(max(xs)),y(max(xs)),'#a0a3aa')
    groups=defaultdict(list)
    for a,b,k,label in points:groups[k].append((a,b,label))
    palette=['#155b91','#be5718','#13806b','#844990','#36536c','#c18c1d','#a34860','#4e6c34']
    for j,(k,items) in enumerate(groups.items()):
        col=palette[j%len(palette)]
        line(552,top+12+j*25,574,top+12+j*25,col);text(582,top+16+j*25,k,'start')
        for a,b,label in sorted(items):
            u,v=x(a),y(b)
            if j%2:svg.append(f'<rect x="{u-4}" y="{v-4}" width="8" height="8" fill="{col}"/>')
            else:svg.append(f'<circle cx="{u}" cy="{v}" r="4" fill="{col}"/>')
            if label:text(u+5,v-7,label,'start','font-size="10"')
    text((left+right)/2,height-11,xlabel);text(0,0,ylabel,extra='transform="translate(17,190) rotate(-90)"')
    svg.append('</g></svg>')
    Path('figures',name+'.svg').write_text('\n'.join(svg))

for ds in sets:
    for field,label in [('cal_coverage','Calibration coverage (%)'),('qps','Queries per second')]:
        pts=[]
        for r in records('tables/A.csv'):
            g,b=r['config_id'].rsplit('-',1)
            if g!=ds+'-16' or not r[field] or r['variant'] in ['W','V','Cplus','S']:continue
            pts.append((int(b),float(r[field])*(100 if field=='cal_coverage' else 1),r['variant'].replace('C','eligible'),''))
        panel('A-'+ds+'-'+field,ds+' / M=16','Total index budget (multiples of base size)',label,pts)
    if Path('tables/B2.csv').exists():
        items=[r for r in records('tables/B2.csv') if r['config_id']==ds+'-16-4' and r['variants']=='W/S/Cplus' and r['block_id']=='3200']
        if items:panel('B2-'+ds,ds+' / M=16 / 4B / queries 3200-3583','Paired process round','Time per query (µs)',[(int(r['pair_id'])+1,float(r[f]),k,'') for r in items for k,f in [('Whole','first_us'),('Same members','second_us'),('Reinvested','third_us')]])
    if Path('tables/B3.csv').exists():
        pts=[]
        for r in records('tables/B3.csv'):
            g,b=r['config_id'].rsplit('-',1)
            if g!=ds+'-16':continue
            pts.append((int(b) or 7,float(r['qps_gain_pct']),'C vs '+r['baseline'],''))
        panel('B3-'+ds,ds+' / M=16','Index budget (7 denotes full replication)','Throughput change (%)',pts)
if Path('validation.csv').exists():
    for method in ['target','transfer']:
        data=[r for r in records('validation.csv') if r['decision']==method and r['predicted_us']]
        worst=max(data,key=lambda r:float(r['loss_pct'])) if data else None
        panel('C-'+method,'Layout selection / '+method,'Predicted saving (µs)','Measured saving (µs)',[(float(r['predicted_us']),float(r['actual_us']),r['graph'].split('-')[0],r['config_id'] if r['hit']=='0' or r==worst else '') for r in data],True)
