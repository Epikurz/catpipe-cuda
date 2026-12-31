from . import ADS
import os
import numpy as np
from .vasptools import struct
import json
from ..geometry import overlaps
class ads_generator(object):
    def __init__(self,slabfile="slab.vasp",adsname="CO",dbmane=ADS,workpath="./",filt = True, mask="auto", overlap_factor=0.7,
                 geometry_device="auto", symprec=1e-3, fixed_indices=(), active_indices=None):
        self.slabname = slabfile
        self.slab = struct(slabfile)
        with open(dbmane,"r") as f:
            self.db = json.load(f)
        self.ads_name = adsname
        self.overlap_factor = overlap_factor
        from .vacancy import find_site
        local_site = find_site(workpath)
        anchors = {rows[0][3] for key,rows in self.db.items()
                   if key == adsname or key.startswith(adsname+"__conf")
                   or (adsname == "CO" and key == "CO_tilt")}
        if isinstance(mask, str):
            from ase.io import read
            from .surface_periodicity import search_region

            atoms = read(slabfile, format="vasp")
            region = search_region(atoms, mask, symprec, local_site, fixed_indices, active_indices)
            self.region = region
            sites = self.slab.delaunaysites(filt=True, periodic_fallback=True, anchors=anchors)
            # A vacancy task is anchored at a specific location in the full cell.
            self.sites = sites if local_site is not None else region.fold_sites(sites, atoms.cell.array)
            rectangle = region.rectangular_mask
            details = f", rectangular mask {rectangle}" if rectangle is not None else ""
            locality = " (using full-cell sites for vacancy locality)" if local_site else ""
            print(f"  [is_region={mask}] {slabfile}: {region.repeats} repeats, "
                  f"fractional a,b basis {region.basis.tolist()}{details}, "
                  f"sites {len(sites)} -> {len(self.sites)}{locality}")
        else:
            self.sites = self.slab.delaunaysites(filt=filt, mask=mask, periodic_fallback=True, anchors=anchors)
        selection = self.slab.surface_selection
        params = (f"radii={selection.probes}" if selection.method == "probe" else
                  f"alpha={selection.alpha} interval={selection.interval}")
        print(f"  [surface] {selection.method} {params} indices_0based={list(selection.indices)}")
        if local_site is not None:
            self.sites = local_site.sites(self.slab, self.sites, add_center=True)
        #self.save_path = os.path.join(workpath,"initial_structures")
        self.save_path = workpath
        if adsname == "CO":
            self.ads_stru = addads(self.slabname,self.sites, self.db, self.ads_name,self.save_path,rotate_180,rotate_90) \
                             + addads(self.slabname,self.sites, self.db, self.ads_name+"_tilt",self.save_path,rotate_180,rotate_90)
        else:
            self.ads_stru = addads(self.slabname,self.sites, self.db, self.ads_name,self.save_path,rotate_180,rotate_90)
        prefix = adsname + "__conf"
        for key in self.db:
            if key.startswith(prefix) and key[len(prefix):].isdigit():
                self.ads_stru.extend(addads(self.slabname, self.sites, {adsname: self.db[key]},
                                           adsname, self.save_path, rotate_180, rotate_90))
        if local_site is not None:
            self.ads_stru = [s for s in self.ads_stru if local_site.accepts(s)]
        # Drop any generated structure with overlapping atoms (PBC-aware).
        if self.overlap_factor is not None:
            bad = overlaps(self.ads_stru, self.overlap_factor, device=geometry_device)
            n_drop = int(bad.sum())
            self.ads_stru = [s for s, reject in zip(self.ads_stru, bad) if not reject]
            if n_drop:
                print(f"  [overlap-filter] IS generation ({adsname}): dropped {n_drop} structure(s) with atom overlaps")

def rotate_z(slab,atomlist,theta):   #rotate ads by z-axis perpendict to the first atom
    rotated = [atomlist[0]]
    for i in range(1,len(atomlist)):
        atom = atomlist[i]
        temp = slab.cal_vect(atomlist[0],atomlist[i])    #direct
        temp = slab.tran2c(temp)             #cartesian
        temp = slab.rotate(temp,theta)
        temp = slab.tran2d(temp)          #direct
        temp = slab.cal_sumvect(atomlist[0],temp)
        rotated.append(temp)
    return rotated

def addads(slabname,sites,ads_data,ads,prefix,rotate_180, rotate_90):
    if not os.path.isdir(prefix):
        os.mkdir(prefix)
    slab = struct(slabname)
    ads_atoms = [slab.tran2d(atom) for atom in ads_data[ads]]
    height = np.array([0, 0, 1.5 / slab.c_norm])
    angles = []
    if ads in rotate_180:
        angles.append(np.pi)
    if ads in rotate_90:
        angles.extend((np.pi / 2, np.pi * 3 / 2))

    structures = []
    for site in sites:
        site = np.asarray(site)
        atoms_to_add = [
            (np.asarray(atom[:3]) + site + height).tolist() + atom[3:]
            for atom in ads_atoms
        ]
        if slab.istooclose(atoms_to_add, slab.all, 0.5):
            continue
        structures.append(slab.add_atoms(atoms_to_add))
        for angle in angles:
            rotated = rotate_z(slab, atoms_to_add, angle)
            structures.append(slab.add_atoms([atom.copy() for atom in rotated]))
    return structures

rotate_180 =  ["CHO","CH","CH2","CH3","CH2O","CH3O", "CH3OH","COH","COOH","HCOO","CHOH","CH3CH2OH","C2H4","CHC","CHCO","CH2CO","CHCOH","CHCH","CH2CH","CH2C","CH3C","CH3CH","CH3CHO","CH2CHO","CH2CH2O","CH3CH2","C2H6","CCHO","CCOH","CH2CO","CH3CH2O","CCO","CCH2O"]
rotate_90 =  ["H2O","CO2","CHO","CH2","CH3","CH2O","CH3O", "CH3OH","COH","COOH","HCOO","CHOH","CH3CH2OH","C2H4","CHC","CHCO","CH2CO","CHCOH","CHCH","CH2CH","CH2C","CH3C","CH3CH","CH3CHO","CH2CHO","CH2CH2O","CH3CH2","C2H6","CCHO","CCOH","CH2CO","CH3CH2O","CCO","CCH2O","CO_tilt"]
