"""Build an offline Leaflet inspection bundle from a recorded Pärnu run."""
import argparse, csv, hashlib, json, math, shutil, zipfile
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.transform import from_bounds
from pyproj import Transformer
from shapely.geometry import shape, mapping, Point, LineString, Polygon
from shapely.ops import transform
from PIL import Image

ASSETS = Path(__file__).parent / 'map_assets'
def read(p): return json.loads(p.read_text())
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--run',required=True); ap.add_argument('--output',required=True); ap.add_argument('--power',help='Directory written by subgrid.osm_power (OSM towers and poles inside the AOI)'); ap.add_argument('--s1',help='Composite directory written by subgrid.sentinel1 composite (Sentinel-1 corridor-contrast layer)'); args=ap.parse_args()
    run=Path(args.run); out=Path(args.output); m=read(run/'manifest.json')
    if m['layers']['osm']['status'] != 'failed' or m['layers']['reference']['status'] != 'not acquired' or m['layers']['sentinel2']['status'] != 'success':
        raise SystemExit('This builder currently supports the recorded run with failed OSM, no reference and successful Sentinel only; update it for different source availability.')
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose a new output path')
    for name, meta in m['files'].items():
        p=run/name
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()!=meta['sha256']: raise ValueError(f'Checksum mismatch: {name}')
    power=None
    if args.power:
        pdir=Path(args.power); pm=read(pdir/'manifest.json')
        for name, meta in pm['files'].items():
            if hashlib.sha256((pdir/name).read_bytes()).hexdigest()!=meta['sha256']: raise ValueError(f'Checksum mismatch: {pdir/name}')
        if pm['aoi_sha256']!=hashlib.sha256((run/'aoi.geojson').read_bytes()).hexdigest(): raise SystemExit('Power layer was clipped to a different AOI file than this run.')
        power={'features':read(pdir/'power_points.geojson'),'osm_base':pm['timestamp_osm_base'],'retrieved':pm['retrieved_utc'],'provider':pm['provider'],'counts':pm['counts'],'source':pdir.name}
    s1=None
    if args.s1:
        sdir=Path(args.s1); sm=read(sdir/'manifest.json')
        for name, meta in sm['files'].items():
            if hashlib.sha256((sdir/name).read_bytes()).hexdigest()!=meta['sha256']: raise ValueError(f'Checksum mismatch: {sdir/name}')
        if sm['aoi_sha256']!=hashlib.sha256((run/'aoi.geojson').read_bytes()).hexdigest(): raise SystemExit('Sentinel-1 composite was built for a different AOI file than this run.')
        with rasterio.open(run/'B08.tif') as b08, rasterio.open(sdir/'products.tif') as sp:
            if sp.crs!=b08.crs or sp.transform!=b08.transform or sp.shape!=b08.shape: raise SystemExit('Sentinel-1 composite is not on this run\'s Sentinel-2 grid.')
        disp=sm['display']; contrast=read(sdir/'contrast.json')
        s1={'product':disp['product'],'stretch':disp['stretch'],'scores':disp['scores'],'baselines':disp['baselines'],'scenes':len(sm['scenes']),'tracks':sm['tracks'],'date_first':sm['date_first'][:10],'date_last':sm['date_last'][:10],'effective_height_m':sm['geocoding']['effective_height_m'],'offset_check':sm['geocoding']['uncorrected_asc_desc_offset'],'sigma_m':sm['local_contrast_sigma_px']*abs(sm['grid']['transform'][0]),'corridor_class':contrast['corridor_class'],'source':str(sdir)}
    out.mkdir(parents=True); shutil.copytree(ASSETS/'leaflet',out/'leaflet'); shutil.copy(ASSETS/'app.js',out/'app.js'); shutil.copy(ASSETS/'style.css',out/'style.css')
    aoi=read(run/'aoi.geojson'); axis=read(run/'axis.geojson'); points=read(run/'edge_points.geojson')
    to_m=Transformer.from_crs(4326,3301,always_xy=True).transform; to_ll=Transformer.from_crs(3301,4326,always_xy=True).transform
    line=transform(to_m,shape(axis['features'][0]['geometry'])); params=m['analysis_parameters']; preds=read(run/'edge_predictions.json')
    samples={}
    with (run/'profile_samples.csv').open() as f:
        for r in csv.DictReader(f): samples.setdefault(r['transect_id'],[]).append([float(r['signed_cross_track_m']),float(r['b08_raw']) if r['b08_raw'] else None])
    transects=[]
    for tid in sorted(samples):
        rows=[p for p in preds if p['transect_id']==tid]; d=rows[0]['station_m']; p=line.interpolate(d); a=line.interpolate(max(0,d-5)); b=line.interpolate(min(line.length,d+5)); dx=b.x-a.x; dy=b.y-a.y; norm=math.hypot(dx,dy); nx,ny=-dy/norm,dx/norm; distance=params['search_distance']
        geom=transform(to_ll,LineString([(p.x-nx*distance,p.y-ny*distance),(p.x+nx*distance,p.y+ny*distance)]))
        transects.append({'type':'Feature','geometry':mapping(geom),'properties':{'id':tid,'samples':sorted(samples[tid]),'predictions':rows,'flags':sorted({flag for row in rows for flag in row['flags']})}})
    # Warp all display rasters to the same north-up Web Mercator grid.
    with rasterio.open(run/'B08.tif') as src:
        bounds=transform_bounds(src.crs,'EPSG:3857',*src.bounds,densify_pts=21); width=src.width; height=src.height; dst_transform=from_bounds(*bounds,width,height)
    bands={}
    for name in ['B02','B03','B04','B08','SCL']:
        with rasterio.open(run/(name+'.tif')) as src:
            dest=np.zeros((height,width),dtype='float32'); reproject(source=rasterio.band(src,1),destination=dest,src_transform=src.transform,src_crs=src.crs,src_nodata=0,dst_transform=dst_transform,dst_crs='EPSG:3857',dst_nodata=0,resampling=Resampling.nearest if name=='SCL' else Resampling.bilinear); bands[name]=dest
    rgb=np.stack([np.clip(bands[x]/3000*255,0,255) for x in ['B04','B03','B02']],axis=2).astype('uint8'); alpha=np.where(bands['B04']>0,255,0).astype('uint8'); Image.fromarray(np.dstack((rgb,alpha)),'RGBA').save(out/'true_colour.png')
    nir=np.clip(bands['B08']/5000*255,0,255).astype('uint8'); Image.fromarray(np.dstack((nir,nir,nir,np.where(bands['B08']>0,255,0).astype('uint8'))),'RGBA').save(out/'nir.png')
    palette={1:(255,0,0),2:(90,90,90),3:(70,40,100),4:(40,170,60),5:(230,190,80),6:(40,110,240),7:(255,160,0),8:(220,220,220),9:(255,255,255),10:(80,230,255),11:(245,140,245)}
    scl=np.zeros((height,width,4),dtype='uint8')
    for k,col in palette.items(): scl[bands['SCL']==k]=(*col,200)
    Image.fromarray(scl,'RGBA').save(out/'quality_mask.png')
    if s1:
        # Continuous product: bilinear onto the same display grid, then the composite's recorded stretch (corridors dark).
        with rasterio.open(Path(args.s1)/'products.tif') as src:
            dest=np.full((height,width),np.nan,dtype='float32'); reproject(source=rasterio.band(src,read(Path(args.s1)/'manifest.json')['products'][s1['product']]['band']),destination=dest,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,dst_transform=dst_transform,dst_crs='EPSG:3857',dst_nodata=np.nan,resampling=Resampling.bilinear)
        lo,hi=s1['stretch']; g=np.clip((np.nan_to_num(dest,nan=lo)-lo)/(hi-lo)*255,0,255).astype('uint8'); Image.fromarray(np.dstack((g,g,g,np.where(np.isfinite(dest),255,0).astype('uint8'))),'RGBA').save(out/'sentinel1.png')
    ll=Transformer.from_crs(3857,4326,always_xy=True); west,south=ll.transform(bounds[0],bounds[1]); east,north=ll.transform(bounds[2],bounds[3])
    # Numerical registration check: source pixel centre and its mapped display pixel.
    with rasterio.open(run/'B08.tif') as src:
        row,col=src.height//2,src.width//2; x,y=src.xy(row,col); tx,ty=Transformer.from_crs(src.crs,3857,always_xy=True).transform(x,y); dc,dr=(~dst_transform)*(tx,ty); assert 0<=dc<width and 0<=dr<height
        inverse=Transformer.from_crs(3857,src.crs,always_xy=True); xx,yy=inverse.transform(tx,ty); error=math.hypot(xx-x,yy-y); assert error<0.01
    data={'aoi':aoi,'axis':axis,'points':points,'transects':{'type':'FeatureCollection','features':transects},'bounds':[[south,west],[north,east]],'date':m['layers']['sentinel2']['acquisition_datetime'],'item':m['layers']['sentinel2']['item_id'],'links':m['viewer_links'],'run':run.name,'centre':[(south+north)/2,(west+east)/2], 'alignment':{'source_pixel_row_col':[row,col],'source_xy_3301':[x,y],'display_pixel_row_col':[dr,dc],'roundtrip_m':error},'power':power,'s1':s1,'missing':[('Run OSM snapshot: acquisition timed out; railway and road overlays unavailable. Power towers and poles come from a separate, later OSM query (see inventory).' if power else 'OSM snapshot: acquisition timed out; power, railway and road overlays unavailable.'),'Orthophoto: not acquired or cleared for distribution.','Independent edge labels: not acquired; reference errors unavailable.']}
    # Do not invent alternatives from a separate configuration: only manifest files are exported.
    (out/'data.js').write_text('window.RUN_DATA = '+json.dumps(data,allow_nan=False,separators=(',',':'))+';\n')
    shutil.copy(ASSETS/'index.html',out/'index.html')
    if power: shutil.copy(Path(args.power)/'power_points.geojson',out/'power_points.geojson'); shutil.copy(Path(args.power)/'manifest.json',out/'power_points_manifest.json')
    if s1:
        for a,b in [('products.tif','sentinel1_products.tif'),('manifest.json','sentinel1_manifest.json'),('contrast.json','sentinel1_contrast.json')]: shutil.copy(Path(args.s1)/a,out/b)
    (out/'README.txt').write_text('Pärnu offline inspection map — run '+run.name+'\n\nOpen index.html directly. Alternatively, in this directory run:\npython3 -m http.server 8000 --bind 127.0.0.1\nThen visit http://127.0.0.1:8000/\n\nThe map uses no network for inspection. External source links require internet. '+('The run OSM snapshot timed out; OSM power towers and poles inside the AOI were added from a separate query (OSM base '+power['osm_base']+'). ' if power else 'The OSM snapshot was not acquired. ')+('A Sentinel-1 layer shows the '+s1['product']+' composite of '+str(s1['scenes'])+' GRD scenes ('+s1['date_first']+' to '+s1['date_last']+') on the Sentinel-2 grid; its GeoTIFF and manifests are included as sentinel1_*. ' if s1 else '')+'The orthophoto and independent labels were not acquired. Profile positions are exploratory, not validated accuracy. See the map inventory and LICENCES.txt.\n')
    osm_lic=('OSM power towers and poles (data.js, power): © OpenStreetMap contributors, Open Database License 1.0, https://www.openstreetmap.org/copyright. OSM base '+power['osm_base']+'. Redistributed or derived databases must remain under ODbL.\n') if power else 'OSM: no OSM snapshot is included in this run. OSM-derived external viewers require attribution and share upstream data: © OpenStreetMap contributors, https://www.openstreetmap.org/copyright (ODbL).\n'
    s1_lic=('Sentinel-1 (sentinel1.png, sentinel1_products.tif): Contains modified Copernicus Sentinel data 2025, processed by ESA; GRD accessed via Microsoft Planetary Computer and processed in this repository. Sentinel data legal notice: https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice\n') if s1 else ''
    (out/'LICENCES.txt').write_text('Leaflet 1.9.4: BSD 2-Clause; full licence in leaflet/LICENSE.\nSentinel imagery: Contains modified Copernicus Sentinel data 2025, processed by ESA; derived display previews. Copernicus data policy: https://dataspace.copernicus.eu/terms-and-conditions\n'+s1_lic+osm_lic)
    (out/'alignment.json').write_text(json.dumps(data['alignment'],indent=2)+'\n')
    z=out.with_suffix('.zip')
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(out.rglob('*')):
            if p.is_file(): archive.write(p,Path(out.name)/p.relative_to(out))
    print(f'{out.resolve()}\n{z.resolve()}\n{z.stat().st_size} bytes\nregistration roundtrip {error:.9f} m')
if __name__=='__main__': main()
