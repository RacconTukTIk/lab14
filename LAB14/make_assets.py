"""Rebuild the Wavefront geometry and seamless material textures offline."""
from pathlib import Path
from math import sin, cos, pi, sqrt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent / "assets"
ROOT.mkdir(exist_ok=True)
rng = np.random.default_rng(14)
v, u = np.mgrid[0:512, 0:512] / 512
v = 1-v
tau = 2*pi


def texture(name, rgb, noise=3, pattern=0, bands=()):
    color = np.zeros((*u.shape, 3)) + rgb
    for a, b, tint in bands:
        color[(v >= a) & (v < b)] = tint
    color += (rng.normal(0, noise, u.shape) + pattern)[..., None]
    Image.fromarray(color.clip(0, 255).astype('uint8')).save(ROOT / (name+'.png'))


grain = v*28 + .34*np.sin(tau*u*2) + .14*np.sin(tau*(v*8+u*3))
texture('wood', (159,91,54), 4, 8*np.sin(tau*grain)+4*np.sin(tau*grain*5)+9*np.sin(tau*v*5))
gold = (232,174,79)
texture('jade', (24,137,140), 5, 9*np.cos(tau*u*32),
        [(.06,.08,gold), (.58,.6,gold), (.615,.626,gold), (.94,1,gold)])
texture('cream', (244,220,177), 3, 3*np.cos(tau*u*24),
        [(.08,.12,(45,90,98)),(.19,.21,gold),(.84,.88,(45,90,98)),(.95,1,gold)])
texture('coffee',(68,29,15),4, 8*np.sin(30*np.hypot(u-.5,v-.5)))
texture('orange',(246,115,13),12, 6*np.sin(tau*u*16))
texture('leaf',(60,131,55),3,14*np.cos(tau*u*5)+32*v)
texture('rose',(217,47,74),3, 48*v+10*np.cos(tau*u*18))
texture('peach',(255,113,69),3,60*v+7*np.cos(tau*u*15))
texture('paper',(222,188,133),3, 13*np.sin(tau*v*36))
for name,rgb in [('red',(151,44,34)),('blue',(26,65,89))]:
    texture(name,rgb,6,4*np.cos(tau*u*60),[(.16,.21,gold),(.79,.84,gold)])

lines = ['# LAB14 | positions, texture coordinates and normals in world space']
index = 1


def grid(mat, fn, nx, ny, flat_uv=False):
    global index
    lines.append('usemtl '+mat)
    for j in range(ny+1):
        for i in range(nx+1):
            s,t = i/nx,j/ny
            p = fn(s,t)
            h = .0001
            def delta(a,b):
                return np.subtract(fn(s+a,t+b),fn(s-a,t-b))
            n = np.cross(delta(h,0),delta(0,h))
            if np.linalg.norm(n) < 1e-14:
                t0 = t
                t = .001 if t < .5 else .999
                n = np.cross(delta(h,0),delta(0,h))
                t = t0
            n /= np.linalg.norm(n)
            if flat_uv:
                s,t = .5+.5*t*cos(tau*s), .5+.5*t*sin(tau*s)
            lines.extend(('v %.6f %.6f %.6f'%tuple(p),'vt %.6f %.6f'%(s,t),
                          'vn %.6f %.6f %.6f'%tuple(n)))
    for j in range(ny):
        for i in range(nx):
            k = index+j*(nx+1)+i
            lines.append('f '+' '.join(f'{a}/{a}/{a}' for a in (k,k+1,k+nx+2,k+nx+1)))
    index += (nx+1)*(ny+1)


def lathe(mat,x,y,z,profile,segments=64):
    # Profile runs from base to rim, then down the inside.
    for j, ((r,a),(R,b)) in enumerate(zip(profile,profile[1:])):
        def surface(s,t):
            radius = r+(R-r)*t
            return x+radius*cos(tau*s),y+a+(b-a)*t,z-radius*sin(tau*s)
        start = len(lines)
        grid(mat,surface,segments,1)
        for i in range(start+2,start+2+6*(segments+1),3):
            s,t = map(float,lines[i].split()[1:])
            k = j+int(t)
            if mat in ("jade","cream") and 0 < k < len(profile)-1:
                prev, nex = profile[k-1], profile[k+1]
                dr, dy = nex[0]-prev[0], nex[1]-prev[1]
                norm = sqrt(dr*dr+dy*dy)
                lines[i+1] = "vn %.6f %.6f %.6f"%(dy*cos(tau*s)/norm,-dr/norm,-dy*sin(tau*s)/norm)
            lines[i] = 'vt %.6f %.6f'%(s,(a+(b-a)*t)/max(abs(q[1]) for q in profile))


def disk(mat,x,y,z,r):
    grid(mat,lambda s,t:(x+r*(.0001+t)*cos(tau*s),y,z+r*(.0001+t)*sin(tau*s)),80,1,True)


def box(mat,x,y,z,w,h,d,angle):
    def transform(a,b,c):
        return x+a*cos(angle)-c*sin(angle),y+b,z+c*cos(angle)+a*sin(angle)
    for sign in (-1,1):
        grid(mat,lambda s,t:transform(sign*w*(s-.5),h*t,sign*d/2),1,1)
        grid(mat,lambda s,t:transform(sign*w/2,h*t,-sign*d*(s-.5)),1,1)
        grid(mat,lambda s,t:transform(w*(s-.5),h*(sign+1)/2,-sign*d*(t-.5)),1,1)


lines.append('o Table')
disk('wood',0,0,0,3.55)
lathe('wood',0,0,0,[(3.51,-.32),(3.59,-.26),(3.59,-.04),(3.55,0.0)],96)
lines.append('o Vase')
x,z = -1.18,-.64
lathe('jade',x,0,z,[(.48,0),(.55,.05),(.55,.12),(.74,.46),(.78,.73),(.75,1),
                    (.64,1.24),(.39,1.52),(.32,1.68),(.32,2),(.37,2.04),(.37,2.14),
                    (.29,2.14),(.27,1.6)])
lines.append('o Bouquet')
for dx,dz,H,mat in [(-.81,.1,3.35,'peach'),(-.26,-.1,4.02,'rose'),(.56,-.2,3.76,'peach'),
                    (.18,.38,3.18,'rose'),(.89,.26,3.03,'rose')]:
    def stem(s,t):
        return x+dx*t+.032*cos(tau*s),1.56+(H-1.56)*t,z+dz*t-.032*sin(tau*s)
    grid('leaf',stem,10,1)
    def flower(s,t):
        r = .035+.246*sin(2.37*t)**.5 if t>0 else .035+100*t
        return (x+dx*(1+.21*t)+r*cos(tau*s), H-.04+.62*t+.054*t**3*cos(6*tau*s),
                z+dz-r*sin(tau*s))
    grid(mat,flower,48,14)
    disk(mat,x+dx*1.19,H+.517,z+dz,.225)
for dx,dz,h in [(-1.21,0,.93),(1.28,-.1,.71),(-.52,.64,1.16),(.61,.52,.82),(-.1,-.4,1.42)]:
    def blade(s,t):
        a = (s-.5)*.47*sin(pi*t)
        return x+dx*t-dz*a,2.02+h*sin(1.9*t)-a*a*2,z+dz*t+dx*a
    grid('leaf',blade,6,16)

for name,mat,y,w,d,angle in [('Atlas','blue',0,2.35,1.69,-.11),('Diary','red',.31,2.08,1.48,.13)]:
    lines.append('o '+name)
    for dy in [0,.26]:
        box(mat,1.04,y+dy,-.68,w,.05,d,angle)
    box('paper',1.04,y+.05,-.68,w-.09,.21,d-.09,angle)
    box(mat,1.04-(w/2-.04)*cos(angle),y+.05,-.68-(w/2-.04)*sin(angle),.08,.21,d,angle)
lines.append('o Mug')
lathe('cream',.95,.62,-.62,[(.38,0),(.43,.042),(.48,.14),(.52,1),(.51,1.035),(.46,1.035),(.45,.83)])
disk('coffee',.95,1.54,-.62,.467)
def handle(s,t):
    a = (t-.5)*pi*1.14
    r = .326+.079*cos(tau*s)
    return 1.44+r*cos(a),1.16+r*sin(a),-.62-.079*sin(tau*s)
grid('cream',handle,16,36)

for name,x,z,r in [('Orange',-.36,1.05,.53),('Mandarin',.64,1.26,.427)]:
    lines.append('o '+name)
    def fruit(s,t):
        a = (t-.5)*3.139
        return x+r*cos(a)*cos(tau*s),r*.9*(1+sin(a)),z-r*cos(a)*sin(tau*s)
    grid('orange',fruit,48,28)
    lathe('leaf',x,1.79*r,z,[(.09,0),(.04,.03),(.027,.09)],12)
    grid('leaf',lambda s,t:(x-.48*t,1.8*r+.12*sin(pi*t),z+.29*(s-.5)*sin(pi*t)),4,12)
(ROOT/'scene.obj').write_text('\n'.join(lines)+'\n',encoding='ascii')


