import io
import json
import zipfile
from dataclasses import asdict
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from core.simulator import Config, rock, simulate

st.set_page_config(page_title='Reservoir 3D Studio',page_icon='🛢️',layout='wide')
st.markdown('''<style>.block-container{padding-top:1.2rem}div[data-testid="stMetric"]{background:#14283d12;border:1px solid #72839a44;border-radius:12px;padding:12px}</style>''',unsafe_allow_html=True)
st.title('🛢️ RESERVOIR 3D STUDIO')
st.caption('Interactive 3D grid • well placement • finite-volume oil-water waterflood simulation • scenario comparison')
st.warning('ENGINEERING SCOPE: This is an educational 3D, **two-phase incompressible oil-water** IMPES simulator. It is NOT a validated black-oil or compositional field simulator. No free gas, dissolved gas, gravity, capillary pressure, faults, EOS flow, or BHP constraints. All well rates are fixed reservoir m³/day. Do not use for reserves or operational decisions.',icon='⚠️')

if 'cfg' not in st.session_state:st.session_state.cfg=Config()
if 'wells' not in st.session_state:st.session_state.wells=[{'name':'P-01','type':'Producer','i':4,'j':4,'k':1,'rate':80.0,'active':True},{'name':'P-02','type':'Producer','i':15,'j':15,'k':1,'rate':80.0,'active':True},{'name':'I-01','type':'Injector','i':4,'j':15,'k':1,'rate':80.0,'active':True},{'name':'I-02','type':'Injector','i':15,'j':4,'k':1,'rate':80.0,'active':True}]
if 'scenarios' not in st.session_state:st.session_state.scenarios={}
if 'result' not in st.session_state:st.session_state.result=None
if 'result_cfg' not in st.session_state:st.session_state.result_cfg=None

with st.sidebar:
    st.header('Navigation')
    page=st.radio('Workspace',['Reservoir Builder','Well Designer','Run Simulation','3D Results','Forecast & Wells','Scenario Comparison','PVT / Compositional Lab','Import / Export'],label_visibility='collapsed')
    st.divider()
    st.caption('All model coordinates are cell indices, starting from zero. The model uses SI units internally.')

c=st.session_state.cfg

def invalidate():st.session_state.result=None;st.session_state.result_cfg=None

def well_overlay(fig,c,three=True):
    for w in st.session_state.wells:
        if not w['active']:continue
        x=(w['i']+.5)*c.dx;y=(w['j']+.5)*c.dy;z=(w['k']+.5)*c.dz
        color='#19bd79' if w['type']=='Producer' else '#2899ff'
        if three:
            fig.add_trace(go.Scatter3d(x=[x],y=[y],z=[z],mode='markers+text',text=[w['name']],textposition='top center',marker=dict(size=7,color=color,symbol='diamond'),name=w['name']))
        else:
            fig.add_trace(go.Scatter(x=[x],y=[y],mode='markers+text',text=[w['name']],textposition='top center',marker=dict(size=13,color=color,symbol='diamond'),name=w['name']))
    return fig

def cube_view(c,field,label,layer=None):
    # Scatter3D cell centers is intentionally used for browser-friendly rendering.
    nz,ny,nx=field.shape
    if layer is None:kk,jj,ii=np.indices(field.shape)
    else:
        jj,ii=np.indices((ny,nx));kk=np.full_like(ii,layer)
    x=(ii.ravel()+.5)*c.dx;y=(jj.ravel()+.5)*c.dy;z=(kk.ravel()+.5)*c.dz
    val=field[kk,jj,ii].ravel()
    fig=go.Figure(go.Scatter3d(x=x,y=y,z=z,mode='markers',marker=dict(size=5 if len(x)<4000 else 3,color=val,colorscale='Viridis',opacity=.77,colorbar=dict(title=label)),customdata=np.column_stack([ii.ravel(),jj.ravel(),kk.ravel()]),hovertemplate='i=%{customdata[0]} j=%{customdata[1]} k=%{customdata[2]}<br>Value=%{marker.color:.3f}<extra></extra>',name=label))
    well_overlay(fig,c)
    fig.update_layout(height=610,margin=dict(l=0,r=0,t=20,b=0),scene=dict(xaxis_title='X (m)',yaxis_title='Y (m)',zaxis_title='Depth from top (m)',zaxis=dict(autorange='reversed'),aspectmode='data'),legend=dict(orientation='h'))
    return fig

if page=='Reservoir Builder':
    st.subheader('1. Build your reservoir')
    col1,col2,col3=st.columns(3)
    with col1:
        nx=st.slider('NX',5,60,c.nx);dx=st.number_input('DX (m)',10.,1000.,float(c.dx));phi=st.slider('Porosity',0.05,0.40,c.phi,0.01)
        swi=st.slider('Initial water saturation',0.05,0.60,c.swi,0.01)
    with col2:
        ny=st.slider('NY',5,60,c.ny);dy=st.number_input('DY (m)',10.,1000.,float(c.dy));perm=st.number_input('Mean horizontal permeability (mD)',1.,10000.,float(c.perm_md));sor=st.slider('Residual oil saturation',0.05,0.35,c.sor,0.01)
    with col3:
        nz=st.slider('NZ',1,12,c.nz);dz=st.number_input('DZ (m)',1.,100.,float(c.dz));kvkh=st.slider('Kv/Kh',0.001,1.0,c.kvkh);het=st.slider('Heterogeneity intensity',0.,2.,c.heterogeneity,0.05)
    a,b,d=st.columns(3)
    with a:po=st.number_input('Oil viscosity (cP)',0.1,100.,c.mu_o)
    with b:pw=st.number_input('Water viscosity (cP)',0.1,10.,c.mu_w)
    with d:p0=st.number_input('Initial pressure (bar)',1.,1000.,c.p_init)
    if st.button('Apply reservoir properties',type='primary'):
        if swi+sor>=1:st.error('Swi + Sor must be less than 1.')
        elif nx*ny*nz>25000:st.error('Educational solver limit: 25,000 cells.')
        else:
            st.session_state.cfg=Config(nx,ny,nz,dx,dy,dz,phi,perm,kvkh,swi,sor,po,pw,p0,het,c.seed)
            st.session_state.wells=[w for w in st.session_state.wells if w['i']<nx and w['j']<ny and w['k']<nz]
            invalidate();st.success('Reservoir model updated.')
    c=st.session_state.cfg
    k=rock(c)
    m1,m2,m3=st.columns(3)
    m1.metric('Grid cells',f'{c.nx*c.ny*c.nz:,}');m2.metric('Bulk volume',f'{c.nx*c.ny*c.nz*c.dx*c.dy*c.dz/1e6:,.2f} million m³');m3.metric('Initial oil-filled pore volume',f'{c.nx*c.ny*c.nz*c.dx*c.dy*c.dz*c.phi*(1-c.swi)/1e6:,.2f} million rm³')
    st.plotly_chart(cube_view(c,k,'Permeability (mD)'),use_container_width=True)

elif page=='Well Designer':
    st.subheader('2. Interactive well placement')
    st.info('Click a cell center in the map to populate the X/Y well location. You can also enter exact cell indices below.')
    k=rock(c);layer=st.slider('Placement layer k',0,c.nz-1,min(1,c.nz-1))
    fig=px.imshow(k[layer],origin='lower',labels={'x':'Cell i','y':'Cell j','color':'Permeability (mD)'},aspect='equal',color_continuous_scale='Viridis')
    for w in st.session_state.wells:
        fig.add_trace(go.Scatter(x=[w['i']],y=[w['j']],mode='markers+text',text=[w['name']],textposition='top center',marker=dict(size=14,color='#17b979' if w['type']=='Producer' else '#308aff',symbol='diamond'),name=w['name']))
    fig.update_layout(height=510)
    event=st.plotly_chart(fig,use_container_width=True,on_select='rerun',selection_mode='points',key='wellmap')
    sel=event.selection.points if event and event.selection else []
    if sel and 'x' in sel[0] and 'y' in sel[0]:
        st.session_state['selected_i']=int(round(sel[0]['x']));st.session_state['selected_j']=int(round(sel[0]['y']))
    with st.form('addwell'):
        col=st.columns(5)
        name=col[0].text_input('Well name',f'W-{len(st.session_state.wells)+1:02d}')
        typ=col[1].selectbox('Type',['Producer','Injector'])
        i=col[2].number_input('i',0,c.nx-1,min(max(st.session_state.get('selected_i',c.nx//2),0),c.nx-1),step=1)
        j=col[3].number_input('j',0,c.ny-1,min(max(st.session_state.get('selected_j',c.ny//2),0),c.ny-1),step=1)
        kk=col[4].number_input('k',0,c.nz-1,layer,step=1)
        rate=st.number_input('Fixed total rate (reservoir m³/day)',1.,10000.,80.)
        add=st.form_submit_button('Add well',type='primary')
    if add:
        if not name.strip() or any(w['name']==name for w in st.session_state.wells):st.error('Well name must be unique and nonempty.')
        else:
            st.session_state.wells.append({'name':name.strip(),'type':typ,'i':int(i),'j':int(j),'k':int(kk),'rate':float(rate),'active':True});invalidate();st.rerun()
    st.markdown('#### Edit or delete wells')
    edited=st.data_editor(pd.DataFrame(st.session_state.wells),num_rows='dynamic',hide_index=True,use_container_width=True,key='well_editor')
    if st.button('Apply well table changes'):
        try:
            ww=edited.to_dict('records');names=[str(w['name']) for w in ww]
            assert len(names)==len(set(names)) and all(names)
            for w in ww:
                assert w['type'] in ('Producer','Injector')
                for key,maximum in [('i',c.nx),('j',c.ny),('k',c.nz)]:
                    assert int(w[key])==float(w[key]) and 0<=int(w[key])<maximum;w[key]=int(w[key])
                assert float(w['rate'])>=0;w['rate']=float(w['rate']);w['active']=bool(w['active'])
            st.session_state.wells=ww;invalidate();st.success('Wells updated.')
        except (AssertionError,ValueError,TypeError,KeyError):st.error('Invalid well names, types, coordinates or rates.')
    if st.button('Generate 5-spot pattern (4 producers + center injector)'):
        pts=[(max(0,c.nx//5),max(0,c.ny//5)),(min(c.nx-1,4*c.nx//5),max(0,c.ny//5)),(max(0,c.nx//5),min(c.ny-1,4*c.ny//5)),(min(c.nx-1,4*c.nx//5),min(c.ny-1,4*c.ny//5))]
        st.session_state.wells=[{'name':f'P-{n+1:02d}','type':'Producer','i':x,'j':y,'k':c.nz//2,'rate':60.,'active':True} for n,(x,y) in enumerate(pts)]+[{'name':'I-01','type':'Injector','i':c.nx//2,'j':c.ny//2,'k':c.nz//2,'rate':240.,'active':True}]
        invalidate();st.rerun()

elif page=='Run Simulation':
    st.subheader('3. Run finite-volume waterflood simulation')
    prod=sum(w['rate'] for w in st.session_state.wells if w['type']=='Producer' and w['active'])
    inj=sum(w['rate'] for w in st.session_state.wells if w['type']=='Injector' and w['active'])
    aa,bb,cc=st.columns(3);aa.metric('Producer target',f'{prod:,.1f} rm³/d');bb.metric('Injection target',f'{inj:,.1f} rm³/d');cc.metric('Rate VRR',f'{inj/prod:.2f}' if prod else 'N/A')
    st.caption('Closed-boundary model. Keep injection and production approximately balanced to avoid unrealistic pressure drift. Pressure-dependent fluid volume, well index and BHP are not modeled.')
    d1,d2,d3=st.columns(3)
    days=d1.number_input('Simulation duration (days)',30,10950,365,30)
    report=d2.number_input('Reporting interval (days)',1,365,30)
    timestep=d3.number_input('Maximum internal time step (days)',0.1,10.,2.,0.1)
    scenario=st.text_input('Scenario name','Base waterflood')
    if st.button('▶ Run simulation',type='primary'):
        bar=st.progress(0)
        try:
            result=simulate(c,st.session_state.wells,days,report,timestep,lambda f:bar.progress(min(1.,max(0.,f))))
            st.session_state.result=result;st.session_state.result_cfg=asdict(c)
            st.session_state.scenarios[scenario]={'history':result['history'],'wells':[dict(w) for w in st.session_state.wells],'config':asdict(c)}
            st.success(f'Simulation completed. {len(result["snapshots"])} reporting snapshots saved. Scenario "{scenario}" stored.')
        except Exception as e:st.error(f'Simulation did not converge: {e}')
    if st.session_state.result:
        h=pd.DataFrame(st.session_state.result['history'])
        st.line_chart(h.set_index('Day')[['Oil rate (m3/d)','Water rate (m3/d)','Water injection (m3/d)']])

elif page=='3D Results':
    st.subheader('4. Dynamic 3D reservoir viewer')
    r=st.session_state.result
    if r is None:st.info('Run a simulation first.')
    else:
        rc=Config(**st.session_state.result_cfg)
        snap_idx=st.slider('Simulation snapshot',0,len(r['snapshots'])-1,len(r['snapshots'])-1)
        snap=r['snapshots'][snap_idx];st.write(f'**Day {snap["day"]:,.1f}**')
        prop=st.selectbox('3D property',['Water saturation','Oil saturation','Pressure (bar)','Permeability (mD)'])
        fields={'Water saturation':snap['sw'],'Oil saturation':1-snap['sw'],'Pressure (bar)':snap['pressure'],'Permeability (mD)':r['permeability']}
        layer_only=st.checkbox('Show one layer only',False)
        layer=st.slider('Layer',0,rc.nz-1,0) if layer_only else None
        st.plotly_chart(cube_view(rc,fields[prop],prop,layer),use_container_width=True)
        st.plotly_chart(px.imshow(fields[prop][layer if layer is not None else rc.nz//2],origin='lower',title='Selected property, horizontal section',aspect='equal'),use_container_width=True)

elif page=='Forecast & Wells':
    st.subheader('5. Production forecasting and well performance')
    r=st.session_state.result
    if r is None:st.info('Run a simulation first.')
    else:
        h=pd.DataFrame(r['history']);w=pd.DataFrame(r['well_history']);last=h.iloc[-1]
        a,b,d,e=st.columns(4)
        a.metric('Cumulative oil',f'{last["Cumulative oil (m3)"]:,.0f} rm³')
        b.metric('Oil-filled PV recovered',f'{100*last["Cumulative oil (m3)"]/r["initial_oil_pore_volume"]:.2f}%')
        d.metric('Water cut',f'{last["Water cut (%)"]:.1f}%')
        e.metric('Average pressure',f'{last["Average pressure (bar)"]:.1f} bar')
        for cols in [['Oil rate (m3/d)','Water rate (m3/d)','Water injection (m3/d)'],['Cumulative oil (m3)','Cumulative water (m3)','Cumulative injection (m3)'],['Average pressure (bar)','Water cut (%)']]:
            st.plotly_chart(px.line(h,x='Day',y=cols,title=' / '.join(cols)),use_container_width=True)
        well=st.selectbox('Inspect well',w['Well'].unique())
        st.plotly_chart(px.line(w[w.Well==well],x='Day',y=['Oil rate (m3/d)','Water rate (m3/d)','Injection rate (m3/d)'],title=well),use_container_width=True)
        st.download_button('Download field forecast CSV',h.to_csv(index=False).encode(),'field_forecast.csv','text/csv')
        st.download_button('Download well forecast CSV',w.to_csv(index=False).encode(),'well_forecast.csv','text/csv')

elif page=='Scenario Comparison':
    st.subheader('6. Compare development scenarios')
    scenarios=st.session_state.scenarios
    if not scenarios:st.info('Run and name at least one scenario.')
    else:
        selected=st.multiselect('Scenarios',list(scenarios),default=list(scenarios))
        metric=st.selectbox('Compare metric',['Cumulative oil (m3)','Oil rate (m3/d)','Water cut (%)','Average pressure (bar)','Cumulative injection (m3)'])
        fig=go.Figure();rows=[]
        for name in selected:
            h=pd.DataFrame(scenarios[name]['history']);fig.add_trace(go.Scatter(x=h['Day'],y=h[metric],mode='lines',name=name))
            last=h.iloc[-1];rows.append({'Scenario':name,'Cumulative oil (m3)':last['Cumulative oil (m3)'],'Water cut (%)':last['Water cut (%)'],'Average pressure (bar)':last['Average pressure (bar)'],'Cumulative injection (m3)':last['Cumulative injection (m3)']})
        st.plotly_chart(fig,use_container_width=True)
        if rows:st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
        if st.button('Clear saved scenarios'):st.session_state.scenarios={};st.rerun()

elif page=='PVT / Compositional Lab':
    st.subheader('7. Fluid property laboratory')
    st.warning('Compositional reservoir flow and black-oil gas liberation are NOT implemented. This page demonstrates a standalone approximate Wilson K-value / Rachford-Rice flash calculation, NOT a Peng-Robinson EOS.')
    from scipy.optimize import brentq
    props=pd.DataFrame({'Component':['CO2','N2','C1','C2','C3','nC4','nC5','nC6'],'Tc (K)':[304.2,126.2,190.6,305.3,369.8,425.1,469.7,507.6],'Pc (bar)':[73.8,33.98,45.99,48.72,42.48,37.96,33.7,30.25],'Acentric': [.225,.037,.011,.099,.152,.200,.251,.301],'Mole fraction':[.02,.01,.55,.17,.12,.07,.04,.02]})
    data=st.data_editor(props,num_rows='fixed',hide_index=True,use_container_width=True)
    p=st.number_input('Pressure (bar)',1.,1000.,80.)
    temp=st.number_input('Temperature (K)',150.,700.,350.)
    if st.button('Calculate approximate flash'):
        try:
            z=np.asarray(data['Mole fraction'],float);z=z/z.sum()
            tc=np.asarray(data['Tc (K)'],float);pc=np.asarray(data['Pc (bar)'],float);omega=np.asarray(data['Acentric'],float)
            K=pc/p*np.exp(5.373*(1+omega)*(1-tc/temp))
            f=lambda v:np.sum(z*(K-1)/(1+v*(K-1)))
            v=0. if f(0)<=0 else 1. if f(1)>=0 else brentq(f,0,1)
            x=z/(1+v*(K-1));y=K*x
            x=x/x.sum();y=y/y.sum()
            st.metric('Estimated vapor mole fraction',f'{v:.3f}')
            st.dataframe(pd.DataFrame({'Component':data['Component'],'Feed z':z,'Wilson K':K,'Liquid x':x,'Vapor y':y}),hide_index=True)
        except Exception as exc:st.error(f'Invalid flash input: {exc}')

elif page=='Import / Export':
    st.subheader('8. Model input and export')
    model={'config':asdict(c),'wells':st.session_state.wells}
    st.download_button('Download model JSON',json.dumps(model,indent=2).encode(),'reservoir_model.json','application/json')
    upload=st.file_uploader('Import model JSON',type=['json'])
    if upload and st.button('Load uploaded model'):
        try:
            incoming=json.load(upload);newc=Config(**incoming['config']);neww=incoming['wells']
            assert newc.nx*newc.ny*newc.nz<=25000 and newc.nx>=1 and newc.ny>=1 and newc.nz>=1
            assert newc.swi+newc.sor<1 and newc.phi>0 and newc.dx>0 and newc.dy>0 and newc.dz>0 and newc.perm_md>0
            for w in neww:
                assert w['type'] in ('Producer','Injector') and w['rate']>=0
                assert 0<=w['i']<newc.nx and 0<=w['j']<newc.ny and 0<=w['k']<newc.nz
            st.session_state.cfg=newc;st.session_state.wells=neww;invalidate();st.success('Model loaded.');st.rerun()
        except Exception as exc:st.error(f'Invalid model: {exc}')
    st.markdown('### Modeling assumptions')
    st.markdown('''- Cartesian finite-volume grid, all cells active, no-flow outer boundaries.
- Two-phase incompressible oil and water, Corey relative permeability (exponent 2).
- Pressure: implicit sparse solve with small fixed rock/fluid storage; saturation: explicit upstream transport.
- Fixed total reservoir-volume rates at one cell per well; no Peaceman well index or BHP control.
- No PVT shrinkage, solution gas, free gas, compositional transport, aquifer, gravity or capillary pressure.
- Oil-filled pore volume is **not** stock-tank STOIIP. Production is reservoir-volume oil, not stock-tank oil.
- The flash lab uses Wilson K-values, not an EOS. Use an established simulator for validated field studies.''')
