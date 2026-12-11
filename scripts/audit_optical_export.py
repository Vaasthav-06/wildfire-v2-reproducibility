"""Export auditable optical masks and geometries from retained Kukrail assets.

These outputs describe the exported legacy rasters. They cannot recover the
original GEE scene masks, screening AOI, or a matched May-August time series.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom
import shapefile
from shapely.geometry import shape, mapping, Point
from shapely.ops import unary_union

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'Kukrail_Case_Study/drive-download-20261209T135942Z-1-001'
OUT=ROOT/'Research Paper Draft/manuscript/supplementary/optical'
OUT.mkdir(parents=True,exist_ok=True)

def write_mask(name, src, arr):
    profile=src.profile.copy()
    profile.update(count=1,dtype='uint8',nodata=0,compress='deflate')
    with rasterio.open(OUT/name,'w',**profile) as dst:
        dst.write(arr.astype('uint8'),1)

with rasterio.open(SRC/'Kukrail_NDVI_Change_2021_2026.tif') as src:
    change=src.read(1)
    observed=np.isfinite(change)&(change!=0)
    decline=observed&(change<-.10)
    strong=observed&(change<-.20)
    write_mask('observed_footprint_mask_legacy.tif',src,observed)
    write_mask('ndvi_decline_lt_minus_0p10_legacy.tif',src,decline)
    write_mask('ndvi_decline_lt_minus_0p20_legacy.tif',src,strong)
    polys=[shape(g) for g,v in shapes(observed.astype('uint8'),mask=observed,transform=src.transform) if v==1]
    footprint=unary_union(polys)
    footprint_wgs=transform_geom(src.crs,'EPSG:4326',mapping(footprint))
    (OUT/'observed_footprint_derived.geojson').write_text(json.dumps({'type':'FeatureCollection','features':[{'type':'Feature','geometry':footprint_wgs,'properties':{'source':'legacy NDVI change raster nonzero pixels','is_original_aoi':False}}]},indent=2))
    pixel_area_ha=abs(src.transform.a*src.transform.e)/10000

with rasterio.open(SRC/'Kukrail_First_Detected_Change_Year.tif') as src:
    year=src.read(1)
    dated=np.isin(year,[2022,2023,2024,2025,2026])
    write_mask('dated_candidate_mask_legacy.tif',src,dated)
    year_counts={str(k):int((year==k).sum()) for k in [2022,2023,2024,2025,2026]}

def export_shp(source,name):
    reader=shapefile.Reader(str(source))
    fields=[x[0] for x in reader.fields[1:]]
    features=[]
    for sr in reader.iterShapeRecords():
        props=dict(zip(fields,list(sr.record)))
        geom=sr.shape.__geo_interface__
        if source.name.startswith('Kukrail_400m'):
            geom=transform_geom('EPSG:32644','EPSG:4326',geom)
        features.append({'type':'Feature','geometry':geom,'properties':props})
    (OUT/name).write_text(json.dumps({'type':'FeatureCollection','features':features},indent=2,default=str))
    return features

grids=export_shp(SRC/'Kukrail_400m_Monitoring_Grid.shp','monitoring_grids_legacy.geojson')
patches=export_shp(SRC/'Kukrail_HIGH_VERYHIGH_Encroachment.shp','retained_candidate_patches_legacy.geojson')
boundary=json.loads((ROOT/'WILDFIRE_WEB/frontend/public/gis/boundaries/kukrail_boundary.geojson').read_text())
boundary_geoms=[shape(f['geometry']) for f in boundary.get('features',[])] if boundary['type']=='FeatureCollection' else [shape(boundary['geometry'] if boundary['type']=='Feature' else boundary)]
b=unary_union(boundary_geoms)
grid_inside=sum(b.covers(shape(g['geometry']).centroid) for g in grids)
patch_area=sum(float(p['properties']['area_ha']) for p in patches)
grid_area=sum(float(g['properties']['enc_ha']) for g in grids)
top10=sum(sorted((float(g['properties']['enc_ha']) for g in grids),reverse=True)[:10])
summary={'scope':'legacy exported rasters and polygons only; not matched-season validation','pixel_area_ha':pixel_area_ha,'observed_pixels':int(observed.sum()),'observed_area_ha':float(observed.sum()*pixel_area_ha),'ndvi_decline_pixels':int(decline.sum()),'ndvi_decline_area_ha':float(decline.sum()*pixel_area_ha),'strong_decline_pixels':int(strong.sum()),'dated_pixels':int(dated.sum()),'dated_by_year':year_counts,'monitoring_grids':len(grids),'grid_centres_inside_regional_boundary':int(grid_inside),'grid_flagged_area_ha':grid_area,'top10_grid_flagged_area_ha':top10,'retained_patches':len(patches),'retained_patch_area_ha':patch_area,'original_aoi_recovered':False,'matched_may_august_composites_available':False}
(OUT/'optical_area_audit.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
