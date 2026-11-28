"""Convert STL visual meshes and decompose contact meshes; originals untouched."""
from pathlib import Path
import sys, shutil, xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import eai
import pybullet as p
import trimesh
import numpy as np

root=Path(__file__).resolve().parents[1]
src=root/'assets/official/track1_details/track1_reference_scripts/assets/SO101'
out=root/'assets/so101'
out.mkdir(parents=True,exist_ok=True)
tree=ET.parse(src/'so101.urdf')
for mesh in tree.findall('.//mesh'):
    file=src/mesh.get('filename')
    stem=file.stem
    scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
    target=out/(stem+'.obj')
    if not target.exists():
        tri=trimesh.load(file,force='mesh')
        tri.apply_scale(scale)
        tri.export(target)
    mesh.set('filename',target.name)
    mesh.attrib.pop('scale',None)
for link in tree.findall('link'):
    for visual in link.findall('visual'):
        mesh=visual.find('geometry/mesh')
        if mesh is None:continue
        full=out/mesh.get('filename')
        target=full.with_stem(full.stem+'_visual')
        if not target.exists():
            tri=trimesh.load(full,force='mesh')
            if len(tri.faces)>1200:
                tri=tri.simplify_quadric_decimation(face_count=1200)
            tri.export(target)
        mesh.set('filename',target.name)
    for collision in list(link.findall('collision')):
        mesh=collision.find('geometry/mesh')
        if mesh is None:continue
        name=mesh.get('filename')
        if 'Wrist_Cam_Mount' in name or 'moving_jaw' in name:
            convex=out/(Path(name).stem+'_vhacd.obj')
            if not convex.exists():
                p.vhacd(str(out/name),str(convex),str(root/'work/vhacd.log'),
                        resolution=200000,concavity=.001,maxNumVerticesPerCH=64,minVolumePerCH=.00000001)
            # One convex collision element per VHACD output group, preserving
            # concave openings instead of filling the entire jaw with one hull.
            hulls=trimesh.load(convex,force='mesh',process=False).split(only_watertight=False)
            link.remove(collision)
            for i,part in enumerate(hulls):
                partfile=out/(Path(name).stem+f'_hull{i}.obj')
                part.export(partfile)
                node=ET.SubElement(link,'collision')
                origin=collision.find('origin')
                if origin is not None:
                    import copy
                    node.append(copy.deepcopy(origin))
                geo=ET.SubElement(node,'geometry')
                ET.SubElement(geo,'mesh',filename=partfile.name)
tree.write(out/'so101.urdf',encoding='utf-8',xml_declaration=True)
print('Prepared',out/'so101.urdf')
