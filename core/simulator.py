"""Educational 3D Cartesian incompressible oil-water IMPES finite-volume simulator.
SI units internally; rate inputs in reservoir m3/day. No gravity/capillarity.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

DAY = 86400.0
MD = 9.869233e-16

@dataclass
class Config:
    nx: int = 20
    ny: int = 20
    nz: int = 3
    dx: float = 100.0
    dy: float = 100.0
    dz: float = 10.0
    phi: float = 0.22
    perm_md: float = 150.0
    kvkh: float = 0.1
    swi: float = 0.2
    sor: float = 0.2
    mu_o: float = 3.0
    mu_w: float = 1.0
    p_init: float = 250.0
    heterogeneity: float = 0.4
    seed: int = 42


def idx(i,j,k,c):
    return (k*c.ny+j)*c.nx+i


def rock(c):
    rng = np.random.default_rng(c.seed)
    # Mild, reproducible heterogeneous permeability; all cells active.
    base = rng.normal(0, c.heterogeneity, (c.nz,c.ny,c.nx))
    for _ in range(3):
        base = (base + np.roll(base,1,1)+np.roll(base,-1,1)+np.roll(base,1,2)+np.roll(base,-1,2))/5
    km = c.perm_md*np.exp(base)
    return km


def faces(c, km):
    a=[];b=[];t=[]
    for k in range(c.nz):
        for j in range(c.ny):
            for i in range(c.nx):
                u=idx(i,j,k,c)
                for di,dj,dk,area,dist,ratio in ((1,0,0,c.dy*c.dz,c.dx,1),(0,1,0,c.dx*c.dz,c.dy,1),(0,0,1,c.dx*c.dy,c.dz,c.kvkh)):
                    ii,jj,kk=i+di,j+dj,k+dk
                    if ii>=c.nx or jj>=c.ny or kk>=c.nz:continue
                    v=idx(ii,jj,kk,c)
                    ka=km[k,j,i]*ratio*MD;kb=km[kk,jj,ii]*ratio*MD
                    trans=2*ka*kb/(ka+kb)*area/dist
                    a.append(u);b.append(v);t.append(trans)
    return np.asarray(a,dtype=int),np.asarray(b,dtype=int),np.asarray(t)


def fractional(sw,c):
    den=max(1-c.swi-c.sor,1e-10)
    s=np.clip((sw-c.swi)/den,0,1)
    lw=s*s/(c.mu_w*1e-3)
    lo=(1-s)**2/(c.mu_o*1e-3)
    lt=np.maximum(lw+lo,1e-20)
    return lw/lt,lt


def simulate(c,wells,days=365,report_days=30,dt_max=3.0, progress=None):
    """Wells have fixed total reservoir-volume rates; producers remove local mixture.
    Balanced injection/production recommended for incompressible closed domain.
    A small compressible storage term stabilizes pressure with unbalanced rates.
    """
    n=c.nx*c.ny*c.nz
    if n>25000:raise ValueError('Limit model to 25,000 cells in this educational version.')
    km=rock(c); a,b,t=faces(c,km)
    sw=np.full(n,c.swi,dtype=float)
    p=np.full(n,c.p_init,dtype=float)
    pv=c.phi*c.dx*c.dy*c.dz
    # Slight total compressibility; units Pa^-1.
    ct=1.0e-9
    pstore=pv*ct
    rates=np.zeros(n)
    inj=np.zeros(n)
    well_cells={}
    for w in wells:
        if not w.get('active',True):continue
        i,j,k=(int(w[q]) for q in ('i','j','k'))
        if not (0<=i<c.nx and 0<=j<c.ny and 0<=k<c.nz):raise ValueError('Well outside grid')
        cell=idx(i,j,k,c)
        rate=float(w['rate'])*1.0/DAY
        if rate<0:raise ValueError('Rates must be nonnegative')
        if w['type']=='Injector':inj[cell]+=rate;rates[cell]+=rate
        else:rates[cell]-=rate
        well_cells[w['name']]=cell
    if not np.any(inj) or not np.any(rates<0):raise ValueError('Add at least one injector and one producer.')
    if days<=0 or report_days<=0:raise ValueError('Duration must be positive')
    snapshots=[]; history=[]; well_history=[]
    elapsed=0.; next_report=0.; cum_o=0.;cum_w=0.;cum_inj=0.
    total_days=float(days)
    while elapsed<total_days-1e-8:
        fw,lt=fractional(sw,c)
        # Harmonic-like upstream total mobility determined by pressure from last step.
        upstream=np.where(p[a]>=p[b],a,b)
        conduct=t*lt[upstream]
        # Pressure equation: C dp/dt - div(lambda T grad p) = sources
        dt_days=min(dt_max,total_days-elapsed)
        # Saturation CFL based on outgoing advective flux from previous pressure.
        flow=conduct*(p[a]-p[b])*1e5
        outgoing=np.bincount(np.where(flow>=0,a,b),weights=np.abs(flow),minlength=n)+np.maximum(-rates,0)
        active=outgoing>1e-15
        if np.any(active):
            cfl=np.min(0.22*pv/outgoing[active]/DAY)
            dt_days=min(dt_days,max(0.005,cfl))
        dt=dt_days*DAY
        storage=pstore/dt
        entries_i=np.concatenate([a,b,a,b,np.arange(n)])
        entries_j=np.concatenate([a,b,b,a,np.arange(n)])
        values=np.concatenate([conduct,conduct,-conduct,-conduct,np.full(n,storage)])
        A=coo_matrix((values,(entries_i,entries_j)),shape=(n,n)).tocsr()
        rhs=rates+storage*p*1e5
        pnew=spsolve(A,rhs)/1e5
        if not np.all(np.isfinite(pnew)):raise RuntimeError('Pressure solve failed')
        # recompute upwind flux at new pressure
        u=np.where(pnew[a]>=pnew[b],a,b)
        cond=t*lt[u]
        q=cond*(pnew[a]-pnew[b])*1e5
        water_flux=q*fw[u]
        dw=np.bincount(a,weights=-water_flux,minlength=n)+np.bincount(b,weights=water_flux,minlength=n)
        production=np.maximum(-rates,0)
        dw+=inj-production*fw
        swnew=sw+dt*dw/pv
        # Explicit transport stability check: reduce timestep and retry if needed
        if np.any(swnew<c.swi-0.025) or np.any(swnew>1-c.sor+0.025):
            if dt_days>0.0051:
                dt_max=max(0.005,dt_days/2)
                continue
            raise RuntimeError('Saturation instability. Reduce well rates or increase grid cell volume.')
        sw=np.clip(swnew,c.swi,1-c.sor)
        p=pnew
        fw_new,_=fractional(sw,c)
        oil_rate=float(np.sum(production*(1-fw_new))*DAY)
        water_rate=float(np.sum(production*fw_new)*DAY)
        injection_rate=float(np.sum(inj)*DAY)
        cum_o+=oil_rate*dt_days;cum_w+=water_rate*dt_days;cum_inj+=injection_rate*dt_days
        elapsed+=dt_days
        if elapsed+1e-7>=next_report or elapsed>=total_days-1e-7:
            snapshots.append({'day':round(elapsed,4),'pressure':p.reshape(c.nz,c.ny,c.nx).copy(), 'sw':sw.reshape(c.nz,c.ny,c.nx).copy()})
            history.append({'Day':elapsed,'Oil rate (m3/d)':oil_rate,'Water rate (m3/d)':water_rate,'Water injection (m3/d)':injection_rate,'Cumulative oil (m3)':cum_o,'Cumulative water (m3)':cum_w,'Cumulative injection (m3)':cum_inj,'Average pressure (bar)':float(p.mean()),'Water cut (%)':100*water_rate/max(oil_rate+water_rate,1e-12)})
            for w in wells:
                if not w.get('active',True):continue
                cell=well_cells[w['name']]
                is_inj=w['type']=='Injector'; qday=float(w['rate'])
                well_history.append({'Day':elapsed,'Well':w['name'],'Type':w['type'],'Oil rate (m3/d)':0 if is_inj else qday*(1-fw_new[cell]),'Water rate (m3/d)':0 if is_inj else qday*fw_new[cell],'Injection rate (m3/d)':qday if is_inj else 0,'Cell pressure (bar)':p[cell]})
            next_report=elapsed+report_days
            if progress:progress(min(elapsed/total_days,1.0))
    return {'snapshots':snapshots,'history':history,'well_history':well_history,'permeability':km,'initial_oil_pore_volume':n*pv*(1-c.swi)}
