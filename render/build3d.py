#!/usr/bin/env python3
"""Construit un modèle 3D texturé (GLB) d'une zone + les points d'intérêt, pour la vue 3D.
Usage : python3 build3d.py <zone> <dossier de sortie>
Réutilise la configuration et le placement des objets de render_zone.py."""
import os as _os
ROOT = _os.environ.get('QD_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # dossier du dépôt
import sys, os, io, re, json, struct
import numpy as np
from PIL import Image

zid, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
# on exécute la première partie de render_zone.py (index des modèles, textures, placement des objets)
src = open(ROOT + '/render/render_zone.py', encoding='utf-8').read()
src = src[:src.index('# cadre de la zone')]
sys.argv = ['render_zone.py', zid]
G = {'__name__': 'r3d', '__file__': ROOT + '/render/render_zone.py'}
exec(compile(src, 'render_zone.py', 'exec'), G)
Z, pl, prims, texture, TECH, exclude, WATERMAT = G['Z'], G['pl'], G['prims'], G['texture'], G['TECH'], G['exclude'], G['WATERMAT']
TECHMAT = G['TECHMAT']

# morceaux qui flottent sans rien autour : (zone, matériau) -> hauteur (m) au-dessus de laquelle on les retire.
# Île : un bloc de BeaconBricks seul à 115 m, au-dessus du phare (qui s'arrête vers 78 m)
DROP = {('ile', 'BeaconBricks'): 90}
# modèles posés par un blueprint (absent de l'export) : le niveau ne donne que la place de l'acteur ; on y pose le modèle
# du jeu correspondant. Téléporteurs : Teleporter_Preview_SM est le même modèle (le jeu s'en sert, réduit, comme objet
# de la boutique). Statues des dieux sans forme (Sanctuaire primordial, autels de Sipeha des zones secrètes).
# Bâtiments des téléporteurs du Monde antique : la salle et son couloir (sans la porte ni le volet, qui les fermeraient).
BP_MESH = {'Teleporter_C': 'Teleporter_Preview_SM', 'FS_Jigeki_Statue_BP_C': 'Jigeki_Statue_SM', 'FS_Puwema_Statue_BP_C': 'Puwema_Statue_SM',
           'FS_SipehaStatue_BP_C': 'Sipeha_Statue_SM', 'FS_Wodaso_Statue_BP_C': 'Wodaso_Statue_SM',
           'OW_TP_Building_00_BP_C': ['OW_TP_Chamber_00_SM', 'OW_TP_Chamber_Hall_00_SM']}
for lv in Z['levels']:
    objs = json.load(open(G['MAPS'] + lv + '.json', encoding='utf-8-sig'))
    roots = {o['Name']: (o['Type'], (o.get('Properties') or {}).get('RootComponent')) for o in objs if o['Type'] in BP_MESH}
    for o in objs:
        outer = (o.get('Outer') or {}).get('ObjectName', '')
        for a, (cls, rc) in roots.items():
            if rc and outer.endswith('PersistentLevel.' + a + "'") and rc['ObjectName'].endswith('.' + o['Name'] + "'"):
                p = o.get('Properties') or {}; place = G['place']
                for mesh in ([BP_MESH[cls]] if isinstance(BP_MESH[cls], str) else BP_MESH[cls]):
                    pl.append((mesh, place._rot(p.get('RelativeRotation')) * place._vec(p.get('RelativeScale3D'), 1.0),
                               place._vec(p.get('RelativeLocation')), 'c'))

# cadre : points d'intérêt de la zone + marge
dd = json.load(open(ROOT + '/map/data.json', encoding='utf-8'))
# une zone sans objets dans data.json (le jeu entier) : son cadre vient de sa boîte
zone = next((z for z in dd['zones'] if z['id'] == Z.get('zone_pois', zid)), None)   # zone_pois : cadre d'une autre zone
if zone:
    P = np.array([p[1:4] for p in zone['pois']], float)
    lo = np.percentile(P, 1, axis=0) - 6000; hi = np.percentile(P, 99, axis=0) + 6000
    lo[2] -= 4000; hi[2] += 6000
if 'box' in Z: lo, hi = np.array(Z['box'][0], float), np.array(Z['box'][1], float)

# modèles exportés déjà en coordonnées du monde (bibliothèque de la Tour) : ajoutés une seule fois, sans transformation
placed = {n for n, *_ in pl}
if Z.get('world_meshes'):
    for n, f in G['mesh_file'].items():
        if not f.startswith(Z['world_meshes']) or n in placed: continue
        pr = prims(n)
        if not pr: continue
        Pp = np.vstack([q['pos'] for q in pr]); c = (Pp.min(0) + Pp.max(0)) / 2; e = Pp.max(0) - Pp.min(0)
        if c[0] > 15000 and max(e[0], e[1]) > 300: pl.append((n, np.eye(3), np.zeros(3), 'c'))
groups = {}       # matériau -> listes de (V, F, UV)
# jeu entier : les pièces des mondes dont le liquide est de la lave (lava_zones), reconnues à leur nom et leur place ;
# seuls leur eau et leurs surfaces lava_mats deviennent de la lave (pas les mondes voisins dessous ou dessus)
LAVA_KEYS = set()
for lz in Z.get('lava_zones', []):
    LZ = G['ZONES'][lz]
    for lv in LZ['levels']:
        rx = re.compile(LZ.get('level_filter', {}).get(lv, '.'))
        js = G['MAPS'] + lv + '.json'
        found = list(G['place'].placements(js)) + list(G['place'].actor_placements(js, set(G['mesh_file']))[0])
        LAVA_KEYS |= {(n, tuple(np.round(T).astype(int))) for n, M, T in found if rx.search(n)}
lava_piece = lambda n, T: (n, tuple(np.round(T).astype(int))) in LAVA_KEYS
# jeu entier : des niveaux déplacés (shift_levels, cm) parce qu'ils occupent la même place qu'un autre monde, avec qui le jeu
# ne les charge jamais (la Zone finale et le Château de Siraatsu) ; reconnus à leur nom et leur place, comme pour la lave
SHIFT = {}
EXTEND = {}
for n, b0, b1, drop in Z.get('extend', []): EXTEND.setdefault(n, []).append((np.array(b0, float), np.array(b1, float), drop))
for lv, off in Z.get('shift_levels', {}).items():
    js = G['MAPS'] + lv + '.json'
    found = list(G['place'].placements(js)) + list(G['place'].actor_placements(js, set(G['mesh_file']))[0])
    SHIFT.update({(n, tuple(np.round(T).astype(int))): np.array(off, float) for n, M, T in found})
water_z = []
ONLY = re.compile(Z['only']) if Z.get('only') else None
# pièces précises à retirer (nom, position en cm, rayon en cm) : un décor posé par un blueprint qui sort du monde
DROP_AT = [(re.compile(rn), np.array(pos, float), r) for rn, pos, r in Z.get('drop_at', [])]
# jeu entier : la Zone finale a autour d'elle une falaise et deux nappes d'eau de plus de 1 km, posées sur le Monde antique,
# le Registre du péché et le Château (en jeu, elle est seule chargée). Ces pièces sont coupées net (en x, y) à son pourtour.
CLIP = [(re.compile(rn), re.compile(rm), np.array(b0, float), np.array(b1, float)) for rn, rm, b0, b1 in Z.get('clip', [])]

def clip_xy(V, F, UV, b0, b1):
    """Triangles coupés aux bords d'un rectangle (x, y) : de nouveaux sommets là où un bord coupe un triangle."""
    nv, nuv, nf = [], [], []
    for tri in F:
        poly = [(V[i], UV[i]) for i in tri]
        for ax, lim, side in ((0, b0[0], 1), (0, b1[0], -1), (1, b0[1], 1), (1, b1[1], -1)):
            out = []
            for j in range(len(poly)):
                (p, u), (q, w) = poly[j], poly[(j + 1) % len(poly)]
                pin, qin = side * (p[ax] - lim) >= 0, side * (q[ax] - lim) >= 0
                if pin: out.append((p, u))
                if pin != qin:
                    t = (lim - p[ax]) / (q[ax] - p[ax]); out.append((p + t * (q - p), u + t * (w - u)))
            poly = out
            if not poly: break
        if len(poly) < 3: continue
        k = len(nv); nv += [a for a, _ in poly]; nuv += [b for _, b in poly]
        nf += [(k, k + j, k + j + 1) for j in range(1, len(poly) - 1)]
    if not nf: return None
    return np.array(nv), np.array(nf, dtype=F.dtype), np.array(nuv, dtype=float)
CLUTTER = re.compile(r'(gd_plant|gd_pots|gd_grass|gd_moss|gd_vine|Rubble|Lib_Book_|^Book|Necro_Deco|Chain|^Pot_|or_pot|Candle|^Web_|Bug_|Deco_Stalag|Deco_Rock|Crate_Remnant|Barrel_Remnant|KE_Bag|Scroll|Paper|OW_MK_Tank|OW_MK_Generator|MachineBarrel|PipeSet|DS_Bottle|BigCrate|ElecLink|ElecNodeConnector)', re.I)
for n, M, T, kind in pl:
    # état d'un monde (only) : seulement ses pièces, décors compris (la nécrose de la Tour est faite de « Necro_Deco »)
    if ONLY and not ONLY.search(n): continue
    if any(rn.search(n) and np.linalg.norm(T - pos) < r for rn, pos, r in DROP_AT): continue
    if TECH.search(n) or (exclude and exclude.search(n)) or (CLUTTER.search(n) and not ONLY): continue
    for pr in prims(n):
        if TECHMAT.search(pr['mat']): continue      # surfaces de blocage invisibles en jeu
        V, F, UV = pr['pos'] @ M.T + T + SHIFT.get((n, tuple(np.round(T).astype(int))), 0), pr['idx'], pr['uv']
        mn, mx = V.min(0), V.max(0)
        if (mx < lo).any() or (mn > hi).any(): continue
        cut = next(((b0, b1) for rn, rm, b0, b1 in CLIP if rn.search(n) and rm.search(pr['mat'])), None)
        if cut:
            r = clip_xy(V, F, UV, *cut)
            if r is None: continue
            V, F, UV = r
        # jeu entier : un puits prolongé vers le bas jusqu'au monde déplacé où il mène (extend) : sa partie dans la boîte
        # est copiée en dessous, bout à bout, sur toute la descente ; la dernière copie finit pile à la place décalée
        for b0, b1, drop in EXTEND.get(n, []):
            c = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3
            sel = F[((c >= b0) & (c <= b1)).all(1)]
            if not len(sel): continue
            zs = V[np.unique(sel)][:, 2]; L = zs.max() - zs.min()
            # un rebord bas (quelques mètres) n'est posé qu'une fois, au nouveau fond ; les parois se répètent
            offs = ([-L * k for k in range(1, int(drop // L) + 1) if L * k < drop] if L > 1000 else []) + [-drop]
            for off in offs: groups.setdefault(pr['mat'], []).append((V + np.array([0, 0, off]), sel, UV))
        if WATERMAT.search(pr['mat']):
            # eau : gardée comme vraie surface (un plan infini cacherait les étages souterrains)
            a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
            tmn = np.minimum(np.minimum(a, b), c); tmx = np.maximum(np.maximum(a, b), c)
            keep = ((tmx >= lo) & (tmn <= hi)).all(1)
            if keep.any():
                # jeu entier : l'eau des mondes où c'est de la lave (lava_zones) va dans une surface à part
                if LAVA_KEYS and lava_piece(n, T):
                    groups.setdefault('__lava__', []).append((V, F[keep], UV)); keep = keep & False
                if keep.any(): groups.setdefault('__water__', []).append((V, F[keep], UV))
            continue
        if kind == 'a' and texture(pr['mat']) is None: continue
        # jeu entier : les surfaces « marais » (lava_mats) ne sont de la lave que dans les mondes de lava_zones (la Zone finale a la même)
        if LAVA_KEYS and Z.get('lava_mats') and re.search(Z['lava_mats'], pr['mat']) and lava_piece(n, T):
            groups.setdefault('__lava__', []).append((V, F, UV)); continue
        # on ne garde que les triangles dont le centre est dans le cadre
        c = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3
        keep = ((c >= lo) & (c <= hi)).all(1)
        if not keep.any(): continue
        groups.setdefault(pr['mat'], []).append((V, F[keep], UV))

# --- écriture du GLB (glTF 2.0 binaire) ---
bin_parts, views, accessors, meshes_prims, images, textures, materials = [], [], [], [], [], [], []
def add_view(data, target=None):
    off = sum(len(b) for b in bin_parts)
    pad = (-off) % 4
    if pad: bin_parts.append(b'\0' * pad); off += pad
    bin_parts.append(data)
    v = {'buffer': 0, 'byteOffset': off, 'byteLength': len(data)}
    if target: v['target'] = target
    views.append(v); return len(views) - 1
def add_acc(arr, typ, comp, target, minmax=False):
    vi = add_view(arr.tobytes(), target)
    a = {'bufferView': vi, 'componentType': comp, 'count': int(arr.shape[0]), 'type': typ}
    if minmax: a['min'] = arr.min(0).tolist(); a['max'] = arr.max(0).tolist()
    accessors.append(a); return len(accessors) - 1

ntri = 0
for mat, parts in groups.items():
    Vs, Fs, UVs, base = [], [], [], 0
    for V, F, UV in parts:
        used = np.unique(F); remap = -np.ones(len(V), np.int64); remap[used] = np.arange(len(used)) + base
        Vs.append(V[used]); UVs.append(UV[used]); Fs.append(remap[F]); base += len(used)
    V = np.vstack(Vs); UV = np.vstack(UVs).astype(np.float32); F = np.vstack(Fs)
    # repère Unreal (cm, Z en haut) -> repère three.js (m, Y en haut) : (x, z, y) / 100 ; la symétrie inverse le sens des triangles
    pos = (np.stack([V[:, 0], V[:, 2], V[:, 1]], 1) / 100.0).astype(np.float32)
    F = F[:, [0, 2, 1]].astype(np.uint32)
    if (zid, mat) in DROP:
        F = F[pos[F][:, :, 1].mean(1) <= DROP[(zid, mat)]]
    # normales lissées par sommet
    n = np.cross(pos[F[:, 1]] - pos[F[:, 0]], pos[F[:, 2]] - pos[F[:, 0]])
    nrm = np.zeros_like(pos); np.add.at(nrm, F[:, 0], n); np.add.at(nrm, F[:, 1], n); np.add.at(nrm, F[:, 2], n)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9); nrm = nrm.astype(np.float32)
    tex = None if mat in ('__water__', '__lava__') else texture(mat)
    if mat == '__lava__':   # la vue 3D la peint en lave (matériau « lave »)
        materials.append({'name': 'lave', 'pbrMetallicRoughness': {'baseColorFactor': [0.42, 0.08, 0.02, 1],
                          'metallicFactor': 0.0, 'roughnessFactor': 0.85}, 'doubleSided': True})
    elif mat == '__water__':
        materials.append({'name': 'eau', 'pbrMetallicRoughness': {'baseColorFactor': [0.06, 0.13, 0.17, 0.86],
                          'metallicFactor': 0.1, 'roughnessFactor': 0.35}, 'alphaMode': 'BLEND', 'doubleSided': True})
    elif tex is not None:
        im = Image.fromarray(tex)
        TP = Z.get('tex_px', 512)   # le jeu entier : textures plus petites
        if max(im.size) > TP: im.thumbnail((TP, TP))
        b = io.BytesIO(); im.convert('RGB').save(b, 'JPEG', quality=82)
        images.append({'bufferView': add_view(b.getvalue()), 'mimeType': 'image/jpeg'})
        textures.append({'source': len(images) - 1, 'sampler': 0})
        materials.append({'name': mat, 'pbrMetallicRoughness': {'baseColorTexture': {'index': len(textures) - 1},
                          'metallicFactor': 0.0, 'roughnessFactor': 0.95}, 'doubleSided': True})
    else:   # sans texture : la couleur unie du jeu si le matériau en a une (décor du boss), sinon un gris pierre
        c = G['cols'].get(mat, {}).get('Color') if 'FakeSky' not in mat else None
        rgb = [round(c['R'], 4), round(c['G'], 4), round(c['B'], 4)] if c else [0.55, 0.55, 0.53]
        materials.append({'name': mat, 'pbrMetallicRoughness': {'baseColorFactor': rgb + [1],
                          'metallicFactor': 0.0, 'roughnessFactor': 1.0}, 'doubleSided': True})
    attrs = {'POSITION': add_acc(pos, 'VEC3', 5126, 34962, True), 'TEXCOORD_0': add_acc(UV, 'VEC2', 5126, 34962)}
    ind = add_acc(F.reshape(-1).astype(np.uint16), 'SCALAR', 5123, 34963) if len(pos) < 65535 else add_acc(F.reshape(-1), 'SCALAR', 5125, 34963)
    meshes_prims.append({'attributes': attrs, 'indices': ind, 'material': len(materials) - 1})
    ntri += len(F)

gltf = {'asset': {'version': '2.0', 'generator': 'Carte de Neasied'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0, 'name': zid}], 'meshes': [{'primitives': meshes_prims}],
        'materials': materials, 'textures': textures, 'images': images,
        'samplers': [{'magFilter': 9729, 'minFilter': 9987, 'wrapS': 10497, 'wrapT': 10497}],
        'accessors': accessors, 'bufferViews': views}
binb = b''.join(bin_parts); binb += b'\0' * ((-len(binb)) % 4)
gltf['buffers'] = [{'byteLength': len(binb)}]
js = json.dumps(gltf, separators=(',', ':')).encode(); js += b' ' * ((-len(js)) % 4)
glb = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(binb)) + struct.pack('<II', len(js), 0x4E4F534A) + js \
      + struct.pack('<II', len(binb), 0x004E4942) + binb
open(os.path.join(OUT, 'scene.glb'), 'wb').write(glb)
# compression de la géométrie (gltfpack, meshoptimizer) : environ 3 fois plus léger, même rendu ; la vue 3D a le décodeur.
# -km / -kn gardent matériaux et nœuds tels quels (la vue 3D reconnaît l'eau, les murs invisibles... à leur nom)
if not os.environ.get('QD_NO_MESHOPT'):
    import subprocess
    tmp = os.path.join(OUT, 'scene-cc.glb')
    subprocess.run('npx --yes gltfpack@0.22.0 -i "%s" -o "%s" -cc -km -kn%s' % (os.path.join(OUT, 'scene.glb'), tmp, (' -si %s -slb' % Z['simplify']) if Z.get('simplify') else ''), shell=True, check=True, capture_output=True)
    os.replace(tmp, os.path.join(OUT, 'scene.glb'))

# points d'intérêt (même repère) + hauteur d'eau
cats = {c['id']: c for c in dd['cats']}
pois = [{'c': p[0], 'x': p[1] / 100, 'y': p[3] / 100, 'z': p[2] / 100, 'n': p[4], 'k': p[7] if len(p) > 7 else []} for p in zone['pois']] if zone else []
if not zone:   # cadre réel du modèle (la boîte du jeu entier est immense)
    allp = np.vstack([np.vstack([V for V, _, _ in parts]) for parts in groups.values()])
    lo, hi = allp.min(0), allp.max(0)
meta = {'zone': zone['label'] if zone else Z.get('label', zid), 'cats': dd['cats'], 'pois': pois,
        'water': None,
        'box': {'lo': [lo[0] / 100, lo[2] / 100, lo[1] / 100], 'hi': [hi[0] / 100, hi[2] / 100, hi[1] / 100]}}
json.dump(meta, open(os.path.join(OUT, 'zone.json'), 'w', encoding='utf-8'), ensure_ascii=False)
print('GLB', round(len(glb) / 1e6, 2), 'Mo |', len(materials), 'matériaux |', ntri, 'triangles |', len(pois), 'points | eau', meta['water'])
