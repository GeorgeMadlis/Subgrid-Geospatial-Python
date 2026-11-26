"""Reproducible Pärnu corridor acquisition, analysis and evaluation."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import requests
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from pyproj import Transformer
from shapely.geometry import shape, mapping, box, LineString, Point
from shapely.ops import transform, unary_union
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / 'tasks/parnu-corridor.json'
ATTR = '© OpenStreetMap contributors; Open Database License: https://www.openstreetmap.org/copyright'
CLASSES = {'power': ('power',), 'railway': ('railway', 'electrified', 'traction'), 'road': ('highway',)}
S = requests.Session()
S.headers.update({'User-Agent': 'Subgrid-Geospatial-Python/1.0 (research)'})


def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, value):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
def load(p): return json.loads(Path(p).read_text())
def request(method, url, **kw):
    error = None
    for i in range(3):
        try:
            r = S.request(method, url, timeout=20, **kw); r.raise_for_status(); return r
        except requests.RequestException as e:
            error = e
            if i < 2: time.sleep(2 ** i)
    raise RuntimeError(str(error))

def setup(run):
    run = Path(run); run.mkdir(parents=True, exist_ok=True)
    cfg = load(CONFIG); src = ROOT / cfg['centreline']['path']
    if sha(src) != cfg['centreline']['sha256']: raise ValueError('Centreline checksum mismatch')
    if sha(ROOT / cfg['aoi']['source']) != cfg['aoi']['sha256']: raise ValueError('AOI source checksum mismatch')
    to_m = Transformer.from_crs('OGC:CRS84', 'EPSG:3301', always_xy=True).transform
    to_ll = Transformer.from_crs('EPSG:3301', 'OGC:CRS84', always_xy=True).transform
    aoi = box(*cfg['aoi']['bounds']); original = transform(to_m, shape(load(src)['features'][0]['geometry']))
    axis = original.intersection(aoi)
    if axis.geom_type != 'LineString': raise ValueError('Clipped axis is not a single line')
    return run, cfg, aoi, axis, to_m, to_ll

def featurecollection(features): return {'type':'FeatureCollection','attribution':ATTR,'features':features}
def feat(g, p): return {'type':'Feature','geometry':mapping(g),'properties':p}
def record_files(run, manifest):
    manifest['files'] = {str(p.relative_to(run)): {'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(run.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    save(run/'manifest.json', manifest)

def acquire(args):
    run,cfg,aoi,axis,to_m,to_ll = setup(args.run)
    m = load(run/'manifest.json') if (run/'manifest.json').exists() else {}
    m.update({'acquire_command': 'python3 -m subgrid.parnu ' + ' '.join(sys.argv[1:]), 'python_source_commit': subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip(), 'created_or_updated_utc':now(),'aoi':cfg['aoi'],'centreline':cfg['centreline'],'research_commit': 'fb3c7e54a34b3b4e6af4b189eea5743fa1caf0ae','research_uncommitted_changes':True,'crs':'EPSG:3301','viewer_links':cfg['viewer_links'],'software':{'python':platform.python_version(),'numpy':np.__version__,'rasterio':rasterio.__version__},'failures':{},'layers':m.get('layers',{})})
    save(run/'axis.geojson', featurecollection([feat(transform(to_ll,axis),{'status':'provisional manually interpreted; clipped to adopted AOI'})]))
    save(run/'aoi.geojson', featurecollection([feat(transform(to_ll,aoi),{'version':'previously defined rectangle EPSG:3301'})]))
    b=transform(to_ll,aoi).bounds; bbox=f'{b[1]},{b[0]},{b[3]},{b[2]}'
    filters=['["power"~"^(line|minor_line|cable|tower|pole|substation|portal|traction)$"]','["railway"]','["electrified"]','["traction"]','["highway"]','[~"^(abandoned|disused|construction|proposed|dismantled|razed):"~"(power|railway|highway)"]']
    query='[out:json][timeout:180];(' + ''.join(f'nwr{f}({bbox});' for f in filters) + ');out meta geom;'
    (run/'overpass.ql').write_text(query+'\n')
    try:
        path=run/'overpass.json'
        if not path.exists():
            response=request('GET', args.overpass, params={'data':query}).json()
            if 'elements' not in response or 'osm3s' not in response or response.get('remark'): raise ValueError('Incomplete Overpass response')
            save(path,response)
        data=load(path); out={k:[] for k in CLASSES}
        for e in data['elements']:
            tags=e.get('tags',{}); geom=e.get('geometry',[])
            if e['type']=='node': g=Point(e['lon'],e['lat'])
            elif e['type']=='way' and len(geom)>1: g=LineString([(x['lon'],x['lat']) for x in geom if 'lon' in x])
            elif e['type']=='relation':
                lines=[LineString([(x['lon'],x['lat']) for x in mem.get('geometry',[]) if 'lon' in x]) for mem in e.get('members',[]) if len(mem.get('geometry',[]))>1]
                if not lines: continue
                g=unary_union(lines)
            else: continue
            clipped=transform(to_m,g).intersection(aoi)
            if clipped.is_empty: continue
            properties={'osm_type':e['type'],'osm_id':e['id'],'timestamp':e.get('timestamp'),'version':e.get('version'),'tags':tags}
            for cls,keys in CLASSES.items():
                if any(any(k == key or key.endswith(':'+k) for k in keys) for key in tags): out[cls].append(feat(transform(to_ll,clipped),properties))
        for cls,items in out.items(): save(run/f'osm_{cls}.geojson',featurecollection(items))
        m['layers']['osm']={'status':'success','provider':args.overpass,'timestamp_osm_base':data['osm3s'].get('timestamp_osm_base'),'query':'overpass.ql','raw':'overpass.json','counts':{k:len(v) for k,v in out.items()},'attribution':ATTR,'retrieved_utc':now()}
        m['failures'].pop('osm',None)
    except Exception as e: m['failures']['osm']=str(e); m['layers']['osm']={'status':'failed'}
    try:
        search=run/'sentinel_candidates.json'
        if not search.exists():
            url='https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items'
            result=request('GET',url,params={'bbox':','.join(map(str,b)),'datetime':args.date_range,'limit':100}).json()
            if 'features' not in result: raise ValueError('Invalid STAC search')
            save(search,result)
        candidates=load(search)['features']
        if args.item:
            candidates=[x for x in candidates if x['id']==args.item]
            if not candidates:
                from urllib.parse import quote
                candidates=[request('GET','https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-2-l2a/items/'+quote(args.item,safe='')).json()]
        if not candidates: raise ValueError('No matching Sentinel-2 L2A items')
        # Evaluate clear coverage at the same AOI grid; keep failures visible.
        grid=from_origin(aoi.bounds[0],aoi.bounds[3],10,10); w=math.ceil((aoi.bounds[2]-aoi.bounds[0])/10); h=math.ceil((aoi.bounds[3]-aoi.bounds[1])/10)
        def window(item,key,resampling):
            href=item['assets'][key]['href']; signed=request('GET','https://planetarycomputer.microsoft.com/api/sas/v1/sign',params={'href':href}).json()['href']
            with rasterio.open(signed) as src:
                dest=np.zeros((h,w),dtype=src.dtypes[0]); reproject(source=rasterio.band(src,1),destination=dest,src_transform=src.transform,src_crs=src.crs,src_nodata=src.nodata,dst_transform=grid,dst_crs='EPSG:3301',dst_nodata=0,resampling=resampling,num_threads=2)
                return dest, {'asset_id':key,'href':href,'native_resolution':list(src.res),'native_crs':str(src.crs),'native_nodata':src.nodata,'resampling':resampling.name}
        scores=[]
        for item in sorted(candidates,key=lambda x:x['properties'].get('eo:cloud_cover',100))[:args.candidates]:
            try:
                arr,meta=window(item,'SCL',Resampling.nearest); clear=np.isin(arr,[4,5,6,7]); score=float(clear.mean())
                scores.append({'id':item['id'],'datetime':item['properties']['datetime'],'scene_cloud_percent':item['properties'].get('eo:cloud_cover'),'aoi_clear_fraction':score,'scl_metadata':meta})
            except Exception as e: scores.append({'id':item['id'],'error':str(e)})
        save(run/'sentinel_candidate_scores.json',scores)
        valid=[x for x in scores if 'aoi_clear_fraction' in x]
        if not valid: raise ValueError('Could not read SCL windows for any candidate')
        selected=max(valid,key=lambda x:x['aoi_clear_fraction']); item=next(x for x in candidates if x['id']==selected['id']); assets={}
        for key in ['B04','B03','B02','B08','SCL']:
            arr,meta=window(item,key,Resampling.nearest if key=='SCL' else Resampling.bilinear); assets[key]=meta
            with rasterio.open(run/f'{key}.tif','w',driver='GTiff',height=h,width=w,count=1,dtype=arr.dtype,crs='EPSG:3301',transform=grid,nodata=0,compress='deflate') as dst: dst.write(arr,1)
        rgb=np.stack([rasterio.open(run/f'{k}.tif').read(1) for k in ['B04','B03','B02']],axis=-1); plt.imsave(run/'true_colour.png',np.clip(rgb/3000,0,1))
        nir=rasterio.open(run/'B08.tif').read(1); plt.imsave(run/'nir.png',np.clip(nir/5000,0,1),cmap='gray')
        scl=rasterio.open(run/'SCL.tif').read(1); plt.imsave(run/'quality_mask.png',np.isin(scl,[4,5,6,7]),cmap='gray',vmin=0,vmax=1)
        m['layers']['sentinel2']={'status':'success','item_id':item['id'],'acquisition_datetime':selected['datetime'],'retrieved_utc':now(),'catalogue':'https://planetarycomputer.microsoft.com/api/stac/v1','assets':assets,'grid':{'crs':'EPSG:3301','transform':list(grid),'width':w,'height':h,'pixel_size_m':10,'nodata':0},'radiometric_scaling':'source L2A integer values retained; display RGB / 3000, NIR / 5000; no reflectance conversion applied','clear_scl_classes':[4,5,6,7],'selection':'maximum clear fraction among evaluated candidates; no dated orthophoto available','candidate_scores':'sentinel_candidate_scores.json'}
        m['failures'].pop('sentinel2',None)
    except Exception as e: m['failures']['sentinel2']=str(e); m['layers']['sentinel2']={'status':'failed'}
    m['layers']['reference']={'status':'not acquired','links':['https://xgis.maaamet.ee/xgis2/page/app/ajalooline','https://xgis.maaamet.ee/xgis2/page/app/kitsendused','https://rbestonia.ee/en/corridor/'],'limitations':'Viewer links and contextual plans do not establish a dated AOI crop or an independently matched official feature. Import a georeferenced orthophoto and dated independently digitised edges.'}
    if args.orthophoto:
        import shutil
        source = Path(args.orthophoto)
        with rasterio.open(source) as image:
            if image.crs is None: raise ValueError('Orthophoto requires a CRS')
            details = {'crs':str(image.crs),'resolution':list(image.res),'bounds':list(image.bounds),'nodata':image.nodata}
        target = run / 'reference_orthophoto.tif'; shutil.copyfile(source,target)
        m['layers']['reference']={'status':'user supplied','source':source.name,'sha256':sha(target),'acquisition_date':args.orthophoto_date,'retrieved_utc':now(),'metadata':details,'limitations':'User-supplied; verify independence, coverage, georegistration and reuse permissions.'}
    record_files(run,m); print(run/'manifest.json')

def fit_side(x,y,blur,threshold):
    valid=np.isfinite(y); flags=[]
    if valid.sum()<5: return None,None,['masked_samples','insufficient_samples']
    if not valid.all(): flags.append('masked_samples')
    xx=x[valid]; yy=y[valid]
    gradients=np.abs(np.diff(yy)/np.diff(xx)); grad=float((xx[np.argmax(gradients)]+xx[np.argmax(gradients)+1])/2)
    contrast=float(np.percentile(yy,90)-np.percentile(yy,10))
    if contrast<threshold: flags.append('low_contrast')
    if sum(gradients > gradients.max()*0.7)>2: flags.append('multiple_transitions')
    # Profile likelihood: optimise linear levels for each candidate step location.
    candidates=np.linspace(xx.min(),xx.max(),max(100,len(xx)*4)); best=None
    for edge in candidates:
        step=np.array([0.5*(1+math.erf((v-edge)/(math.sqrt(2)*blur))) for v in xx]); A=np.column_stack([np.ones(len(xx)),step]); coef=np.linalg.lstsq(A,yy,rcond=None)[0]; loss=float(np.sum((A@coef-yy)**2))
        if best is None or loss<best[0]: best=(loss,float(edge))
    if abs(best[1]-xx.min())<1 or abs(best[1]-xx.max())<1: flags.append('fit_at_search_limit')
    return best[1],grad,flags

def analyse(args):
    run,cfg,aoi,axis,to_m,to_ll=setup(args.run); m=load(run/'manifest.json'); m['analysis_parameters']=vars(args).copy(); m['analysis_parameters'].pop('func',None)
    results={}; step=args.axis_step; stations=np.arange(step/2,axis.length,step)
    for cls in CLASSES:
        path=run/f'osm_{cls}.geojson'
        if not path.exists(): results[cls]={'status':'acquisition failed or unavailable'}; continue
        features=load(path)['features']; geometries=[(transform(to_m,shape(f['geometry'])),f['properties']) for f in features]
        rows=[]
        for distance in stations:
            p=axis.interpolate(distance); before=axis.interpolate(max(0,distance-step/2)); after=axis.interpolate(min(axis.length,distance+step/2)); tangent=np.array([after.x-before.x,after.y-before.y]); tangent/=np.linalg.norm(tangent)
            for g,props in geometries:
                d=p.distance(g)
                if d>max(args.tolerances): continue
                aligned=None
                if g.geom_type in ('LineString','MultiLineString'):
                    from shapely.ops import nearest_points
                    nearest=nearest_points(g,p)[0]; line=min(list(g.geoms),key=lambda z:z.distance(nearest)) if g.geom_type=='MultiLineString' else g
                    pos=line.project(nearest); x=line.interpolate(max(0,pos-10)); y=line.interpolate(min(line.length,pos+10)); v=np.array([y.x-x.x,y.y-x.y]); norm=np.linalg.norm(v)
                    if norm: aligned=float(abs(np.dot(tangent,v/norm)))
                rows.append({'station_m':float(distance),'distance_m':d,'alignment_abs_cosine':aligned,'osm_type':props['osm_type'],'osm_id':props['osm_id'],'tags':props['tags']})
        coverage={str(t):{'near_fraction':sum(any(r['station_m']==s and r['distance_m']<=t for r in rows) for s in stations)/len(stations),'following_fraction':sum(any(r['station_m']==s and r['distance_m']<=t and r['alignment_abs_cosine'] is not None and r['alignment_abs_cosine']>=math.cos(math.radians(args.alignment_degrees)) for r in rows) for s in stations)/len(stations),'denominator_stations':len(stations)} for t in args.tolerances}
        results[cls]={'feature_count':len(features),'status':'success' if features else 'no matching object returned in this snapshot','coverage':coverage,'nearby_observations':rows}
    save(run/'purpose.json',{'axis_length_m':axis.length,'station_spacing_m':step,'alignment_max_angle_degrees':args.alignment_degrees,'layers':results,'interpretation':'Nearby features and crossings do not establish original cause; assess power, railway, roads, forestry and shared or successive use against independent records.'})
    with (run/'annotations_template.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['transect_id','side','signed_cross_track_m','reference_date','reference_source','digitising_uncertainty_m'])
        for i,_ in enumerate(np.arange(args.spacing/2,axis.length,args.spacing)):
            for side in ['left','right']: writer.writerow([f'T{i:04d}',side,'','','',''])
    if not (run/'B08.tif').exists() or not (run/'SCL.tif').exists():
        m['analysis_status']='purpose completed where OSM available; edge analysis pending imagery'; record_files(run,m); return
    rows=[]; points=[]; samples=[]; diagnostic=None
    with rasterio.open(run/'B08.tif') as src, rasterio.open(run/'SCL.tif') as mask:
        raster=src.read(1); scl=mask.read(1); inv=~src.transform
        for i,d in enumerate(np.arange(args.spacing/2,axis.length,args.spacing)):
            p=axis.interpolate(d); a=axis.interpolate(max(0,d-5)); b=axis.interpolate(min(axis.length,d+5)); v=np.array([b.x-a.x,b.y-a.y]); v/=np.linalg.norm(v); normal=np.array([-v[1],v[0]]); tid=f'T{i:04d}'
            for side,sign in [('left',1),('right',-1)]:
                signed=np.arange(0,args.search_distance+0.001,args.sample_step)*sign; values=[]; clipped=False
                for x in signed:
                    xy=np.array([p.x,p.y])+normal*x; col,row=inv*tuple(xy); col=int(math.floor(col)); row=int(math.floor(row))
                    ok=0<=row<src.height and 0<=col<src.width
                    if not ok: clipped=True
                    value=float(raster[row,col]) if ok and scl[row,col] in [4,5,6,7] and raster[row,col]!=0 else float('nan'); values.append(value)
                    samples.append([tid,side,float(x),None if not np.isfinite(value) else value])
                x=np.abs(signed); y=np.array(values); fitted,gradient,flags=fit_side(x,y,args.blur,args.contrast)
                if clipped: flags.append('clipped_profile')
                for method,pos in [('blurred_step',fitted),('gradient',gradient)]:
                    signed_pos=pos*sign if pos is not None else None
                    row={'transect_id':tid,'side':side,'method':method,'signed_cross_track_m':signed_pos,'station_m':float(d),'flags':flags}; rows.append(row)
                    if signed_pos is not None:
                        xy=np.array([p.x,p.y])+normal*signed_pos; points.append(feat(transform(to_ll,Point(*xy)),row))
                if diagnostic is None and fitted is not None and not flags: diagnostic=(x,y,fitted,gradient,tid,side)
    with (run/'profile_samples.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['transect_id','side','signed_cross_track_m','b08_raw']); w.writerows(samples)
    save(run/'edge_predictions.json',rows); save(run/'edge_points.geojson',featurecollection(points))
    if diagnostic:
        x,y,f,g,tid,side=diagnostic; plt.figure(); plt.plot(x,y,'o-'); plt.axvline(f,label='blurred step'); plt.axvline(g,label='gradient',color='red'); plt.xlabel('Distance from axis (m)'); plt.ylabel('B08 raw value'); plt.title(f'{tid} {side}'); plt.legend(); plt.savefig(run/'diagnostic_profile.png'); plt.close()
    m['analysis_status']={'transects':len(set(r['transect_id'] for r in rows)),'side_profiles':len(rows)//2,'predictions':len(points),'diagnostic_plot':bool(diagnostic)}; record_files(run,m)

def evaluate(args):
    run=Path(args.run); m=load(run/'manifest.json'); labels={}
    if args.labels:
        with open(args.labels,newline='') as f:
            for r in csv.DictReader(f):
                if r['signed_cross_track_m'].strip():
                    key=(r['transect_id'],r['side'])
                    if key in labels: raise ValueError(f'Duplicate label {key}')
                    labels[key]=float(r['signed_cross_track_m'])
        m['reference_labels']={'path':str(args.labels),'sha256':sha(args.labels),'retrieved_utc':now()}
    predictions=load(run/'edge_predictions.json') if (run/'edge_predictions.json').exists() else []
    metrics={}
    for method in ['blurred_step','gradient']:
        matched={ (r['transect_id'],r['side']):r['signed_cross_track_m'] for r in predictions if r['method']==method and r['signed_cross_track_m'] is not None and (r['transect_id'],r['side']) in labels}
        errors=np.array([v-labels[k] for k,v in matched.items()]); ae=np.abs(errors); widths=[]
        for tid in {k[0] for k in matched}:
            l=(tid,'left'); r=(tid,'right')
            if l in matched and r in matched: widths.append(abs((matched[l]-matched[r])-(labels[l]-labels[r])))
        metrics[method]={'paired_count':len(errors),'label_denominator':len(labels),'coverage':len(errors)/len(labels) if labels else None,'mae_m':float(ae.mean()) if len(ae) else None,'median_absolute_error_m':float(np.median(ae)) if len(ae) else None,'bias_m':float(errors.mean()) if len(errors) else None,'p90_absolute_error_m':float(np.percentile(ae,90)) if len(ae) else None,'fraction_within_5m':float(np.mean(ae<=5)) if len(ae) else None,'fraction_within_10m':float(np.mean(ae<=10)) if len(ae) else None,'width_mae_m':float(np.mean(widths)) if widths else None,'width_pairs':len(widths)}
    pairs={}
    for r in predictions:
        k=(r['transect_id'],r['side'])
        if k in labels and r['signed_cross_track_m'] is not None: pairs.setdefault(k,{})[r['method']]=r['signed_cross_track_m']
    improvement=[abs(p['gradient']-labels[k])-abs(p['blurred_step']-labels[k]) for k,p in pairs.items() if 'gradient' in p and 'blurred_step' in p]
    save(run/'evaluation.json',{'status':'evaluated' if improvement else 'accuracy pending independent labels and paired predictions','metrics':metrics,'paired_improvement_mae_m':float(np.mean(improvement)) if improvement else None,'paired_improvement_denominator':len(improvement),'limitations':'One development AOI cannot support geographic generalisation; hold out other corridors. Reference acquisition date and georegistration uncertainty matter.'}); record_files(run,m)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('acquire'); a.add_argument('--run',required=True); a.add_argument('--overpass',default='https://overpass-api.de/api/interpreter'); a.add_argument('--date-range',default='2025-05-01T00:00:00Z/2025-09-30T23:59:59Z'); a.add_argument('--candidates',type=int,default=5); a.add_argument('--item'); a.add_argument('--orthophoto'); a.add_argument('--orthophoto-date', help='Actual acquisition date, if known'); a.set_defaults(func=acquire)
    a=sub.add_parser('analyse'); a.add_argument('--run',required=True); a.add_argument('--axis-step',type=float,default=20); a.add_argument('--tolerances',type=float,nargs='+',default=[20,50,100]); a.add_argument('--alignment-degrees',type=float,default=30); a.add_argument('--spacing',type=float,default=50); a.add_argument('--search-distance',type=float,default=100); a.add_argument('--sample-step',type=float,default=5); a.add_argument('--blur',type=float,default=10); a.add_argument('--contrast',type=float,default=300); a.set_defaults(func=analyse)
    a=sub.add_parser('evaluate'); a.add_argument('--run',required=True); a.add_argument('--labels'); a.set_defaults(func=evaluate)
    args=p.parse_args(argv); args.func(args)
if __name__=='__main__': main()
