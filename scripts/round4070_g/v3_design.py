"""New physical families and a separate passage reference arm. No formal allocations."""
from recovery_launcher import BASE,read,write
from recovery_prepare import SOURCES, design, digest

PROXIES={'S7':'BI_E_PVC_INDEPENDENT_PROXY','S8':'BI_E_OPEN_MESH_PROXY','S9':'BI_F_TOP_RAIL'}
# width, damping, static friction, pleat amplitude, ordinary and heavy areal mass.
# Fixed before outcome collection. All variants within a block stay on one side of the split.
FAMILIES={'a':('train',1.36,.049,.47,.0015,.232,.335),
          'b':('train',1.44,.057,.51,.0030,.247,.357),
          'c':('train',1.51,.053,.45,.0023,.268,.378),
          'd':('validation',1.40,.055,.49,.0027,.254,.349)}

def jobs():
    rows={}
    for s in PROXIES:
        rows[s]=dict(scene=s,template='S1',passage=True,split='engineering',family='proxy_'+s)
    for f,(split,w,d,mu,pleat,light,heavy) in FAMILIES.items():
        for s,gap in [('S1',None),('S2',None),('S4',.02),('S5',.04),('S6',.06),('H5',.04)]:
            r=dict(scene=s,template='S1' if gap is None else 'S4',family='v3dev_'+f,split=split,
                   passage=False,width=w,damping=d,mu=mu,pleat=pleat,gap_m=gap,
                   mass=heavy if s in ('H5','S2') else light)
            if s=='S2':r['template']='S2'
            if s in ('S5','H5'):r['template']='S5'
            if s=='S6':r['template']='S6'
            rows[f+'_'+s]=r
            if gap is None:rows[f+'_'+s+'_ref']=dict(r,passage=True)
    for s in PROXIES:
        r=dict(scene=s,template='S1',passage=False,split='train',family='v3dev_proxy_'+s,
               damping=.052,mu=.48,pleat=.0025)
        rows['p_'+s]=r
        rows['p_'+s+'_ref']=dict(r,passage=True)
    return rows

def proxy(scene):
    a=read(SOURCES/(PROXIES[scene]+'.json'));s=a['scene_config']
    s.pop('bimanual_metadata',None);s['core_protocol_asset']=True
    o,_,v,_heavy,_dr=design();g=s['geometry'];p=s['physics']
    g.update(width_m=o['width_m'],bottom_z_m=v['ankle_hem_m'],height_m=2.02-v['ankle_hem_m'],
             pleat_amplitude_m=v['pleat_amplitude_m'],center_x_m=.72,columns=49,rows=65)
    if scene=='S7':
        span=max(i['center_y_m']+i['width_m']/2 for i in s['sheets'])-min(i['center_y_m']-i['width_m']/2 for i in s['sheets'])
        for i in s['sheets']:
            i['width_m']*=o['width_m']/span;i['center_y_m']*=o['width_m']/span
    if scene=='S9':
        s['topology'].update(rail_jamb_height_m=2.,rail_viscous_damping_ns_m=2.,rail_resistance_force_limit_n=1.,rail_limit_m=.28)
    mass=.26 if scene=='S9' else p['thickness_m']*p['density_kg_m3']*.9
    p['thickness_m']*=v['thickness_scale'];p['density_kg_m3']=mass/p['thickness_m']
    p['stretch_stiffness']*=v['stretch_scale'];p['bend_stiffness']*=v['bend_scale']
    rest=p['thickness_m']/2 if scene=='S7' else .0010270995
    p.update(damping=o['damping'],static_friction=o['static_friction'],dynamic_friction=.8*o['static_friction'],
             surface_rest_offset_m=rest,surface_contact_offset_m=rest+.005,attachment_overlap_offset_m=.01,
             physx_solver_position_iterations=16)
    a.update(r5_material_proxy=True,core_material=dict(source_physics_preserved=False,surrogate=True,
        source_base_then_bounded_R5_physical_DR=True,material_calibrated=False))
    return a

def physical(row):
    if row['scene'] in PROXIES:
        a=proxy(row['scene'])
        if row['split']!='engineering':
            a['scene_config']['geometry']['pleat_amplitude_m']=row['pleat']
            a['scene_config']['physics'].update(damping=row['damping'],static_friction=row['mu'],dynamic_friction=.8*row['mu'])
    else:
        a=read(BASE/'inputs'/(row['template']+'.json'));s=a['scene_config'];p=s['physics']
        s['geometry'].update(width_m=row['width'],pleat_amplitude_m=row['pleat'])
        p.update(density_kg_m3=row['mass']/p['thickness_m'],damping=row['damping'],static_friction=row['mu'],dynamic_friction=.8*row['mu'])
        if row['gap_m'] is not None:
            gap=float(row['gap_m'])
            if not .02<=gap<=.06:raise ValueError('outside continuous rear-wall domain')
            s['wall'].update(initial_gap_m=gap,width_m=row['width'])
            s['name']='matched curtain with rear rigid wall'
            a.pop('static_geometry_check',None)
    s=a['scene_config'];s.pop('physical_config_id',None)
    a['physical_config_id']=s['physical_config_id']=digest(s)[:16]
    return a

def configure(row,files):
    p=read(files['standing_protocol']);a=physical(row)
    if row['scene'] in PROXIES:
        p.update(engineering_material_smoke=True,core_visible_plane_adapter='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1',
                 core_initialization_revision='ONBOARD_MASK_DEPTH_FRONTAL_CONSENSUS_V1')
    if row['passage'] and row['split']!='engineering':
        from v3_passage import REV
        p['passage_odometry']=REV
    if a['scene_config']['wall']:
        # Legacy offline audit only. Never consumed by the command or inference path.
        p['recovery_wall_front_m']=.72+row['gap_m']
    write(files['scene_config'],a);write(files['standing_protocol'],p)

if __name__=='__main__':
    rows=jobs()
    for key,r in rows.items():
        s=physical(r)['scene_config']
        if r['scene'] in PROXIES:print(key,s['geometry']['kind'],s['physics']['thickness_m'],s['wall'])
        if r.get('gap_m'):
            outer=physical(rows[key[0]+('_S2' if r['scene']=='H5' else '_S1')])['scene_config']
            for k in ['geometry','physics','topology','sheets']:assert s[k]==outer[k],(key,k)
    print('configurations',len(set(physical(r)['physical_config_id'] for r in rows.values())))
