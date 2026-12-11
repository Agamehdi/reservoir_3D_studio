import numpy as np
from core.simulator import Config,rock,faces,fractional,simulate

def test_faces():
 c=Config(nx=4,ny=3,nz=2)
 a,b,t=faces(c,rock(c))
 assert len(a)==(3*3*2+4*2*2+4*3)
 assert np.all(t>0)

def test_fractional():
 c=Config()
 fw,lt=fractional(np.array([c.swi,1-c.sor]),c)
 assert np.allclose(fw,[0,1])
 assert np.all(lt>0)

def test_small_waterflood():
 c=Config(nx=5,ny=5,nz=1,dx=100,dy=100,dz=10)
 wells=[dict(name='I',type='Injector',i=0,j=0,k=0,rate=20,active=True),dict(name='P',type='Producer',i=4,j=4,k=0,rate=20,active=True)]
 r=simulate(c,wells,days=12,report_days=4,dt_max=1)
 assert len(r['history'])>=2
 assert np.isfinite(r['snapshots'][-1]['pressure']).all()
 assert (r['snapshots'][-1]['sw']>=c.swi-1e-9).all()
 assert r['history'][-1]['Cumulative oil (m3)']>0
