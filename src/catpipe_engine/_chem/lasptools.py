import os
import sys
import numpy as np
from .vasptools import struct
import json
from ase.data import covalent_radii, atomic_numbers
class ALLSTR(object):
    def __init__(self, allstrfile): #self.allstr[struct,ene,index]
        self.allstrfile = allstrfile
        if isinstance(allstrfile,str):
            self.allstrfile = allstrfile
            self.blocked = readstr(allstrfile)
        elif isinstance(allstrfile,list):
            self.blocked = []
            for i in range(len(allstrfile)):
                self.blocked = self.blocked + readstr(allstrfile[i])

        else:
            raise TypeError("ALLSTR object should be initiated from all.arc file or a list of all.arc file")


        self.allstr = carblocklist2strulist(self.blocked)

    def delsame(self, dist_dif=0.1, ene_diff=0.1, *, device="auto"):
        from .vacancy import find_site
        self.representatives = {}
        source = getattr(self, 'allstrfile', [])
        sources = source if isinstance(source, list) else [source]
        site = find_site(os.path.dirname(sources[0])) if sources else None
        if site is not None and any(len(s[0].all) > len(site.reference) for s in self.allstr):
            # Locality precedes deduplication and energy truncation.
            self.allstr = [s for s in self.allstr if site.accepts(s[0])]
        if not self.allstr:
            self.cleanstr = []
            return

        self.allstr.sort(key=lambda row: row[1])
        if device != "reference":
            from ..geometry import deduplicate
            ids, mapping = deduplicate(
                [r[0] for r in self.allstr], [r[1] for r in self.allstr],
                dist_dif=dist_dif, ene_diff=ene_diff, device=device, return_mapping=True)
            self.representatives = {row[2]: self.allstr[rep][2]
                                    for row, rep in zip(self.allstr, mapping, strict=True)}
            self.cleanstr = [self.allstr[i] for i in ids]
            return
        # v0.9.5 scalar decision loop retained for regression comparisons.
        for entry in self.allstr:
            fingerprint = np.array(entry[0].vect_dist())
            if len(entry) == 3:
                entry.append(fingerprint)
            else:
                entry[3] = fingerprint

        # Bound rounding from the cell transform and the sums of pair distances.
        max_atoms = max(len(entry[3]) for entry in self.allstr)
        cell_scale = max(np.abs(entry[0].D2C).max() for entry in self.allstr)
        tolerance = 128 * np.finfo(float).eps * max(1.0, cell_scale) * max_atoms**1.5
        exact_vectors = {}
        self.cleanstr = [self.allstr[0]]
        for entry in self.allstr:
            for saved in self.cleanstr:
                if not abs(entry[1] - saved[1]) < ene_diff:
                    continue
                distance = np.linalg.norm(entry[3] - saved[3])
                if abs(distance - dist_dif) <= tolerance:
                    for candidate in (entry, saved):
                        if candidate[2] not in exact_vectors:
                            exact_vectors[candidate[2]] = np.array(candidate[0]._vect_dist_scalar())
                    distance = np.linalg.norm(exact_vectors[entry[2]] - exact_vectors[saved[2]])
                if distance < dist_dif:
                    break
            else:
                self.cleanstr.append(entry)

    def recog(self,database ="ads_graph.json",bmin = 0.78,bmax = 1.15, overlap_factor=0.7, *, device="auto"):
        if isinstance(database, dict):
            data = database
        else:
            with open(database) as f:
                data = json.load(f)
        from .arc_geometry import overlap_records, iter_arc_frames
        from io import StringIO
        self.geometry_rejections = []
        recog_list = []
        from ..geometry import overlaps
        originals = [next(iter_arc_frames(StringIO("".join(self.blocked[row[2]])), errors="yield"))
                     for row in self.allstr]
        check = [o.atoms for o in originals if not o.error]
        flags = iter(overlaps(check, overlap_factor, device=device)) if overlap_factor is not None else None
        for i, original in enumerate(originals):
            temp = self.allstr[i][0]
            bad = []
            if not original.error and flags is not None and next(flags):
                bad = overlap_records(original.atoms, overlap_factor)
            if bad or original.error:
                self.geometry_rejections.append({"frame": self.allstr[i][2] + 1,
                    "energy_eV": original.energy, "overlaps": bad,
                    "status": "parse_error" if original.error else "overlap", "error": original.error})
                self.allstr[i].append([])
                recog_list.append([])
                continue
            recog_result = temp.recognition(data,bmin,bmax)
            recog_result.sort()
            self.allstr[i].append(recog_result)
            recog_list.append(recog_result)
        return(recog_list)

    def _is_adsorbed_c(self, temp, bmin=0.78, bmax=1.15):
        """True if the last C atom bonds only to metals (isolated adsorbed C)."""
        all_atoms = temp.getall()
        c_atoms = [(i, a) for i, a in enumerate(all_atoms) if a[3] == "C"]
        if not c_atoms:
            return False
        _, last_c = c_atoms[-1]
        r_c = covalent_radii[atomic_numbers["C"]]
        for other in all_atoms:
            if other is last_c or other[3] not in ("C", "H", "O"):
                continue
            dist = temp.dist3d(last_c, other)
            r_o = covalent_radii[atomic_numbers[other[3]]]
            if bmin * (r_c + r_o) <= dist <= bmax * (r_c + r_o):
                return False
        return True

def readstr(arc:str):
    #start = re.compile("!.*")
    fin = open(arc,"r").readlines()
    blocked =[]
    for i in range(len(fin)):
        #print(blocked)
        f = fin[i].strip().split()
        #print(f)
        if f != []:
            if f[0] == "!BIOSYM" or f[0] == "PBC=ON" or f[0] == "!Converted":
                continue
            elif f[0] == "Energy" or f[0] == "Generated":
                blocked.append([fin[i]])
                #print(f)
            else:
                blocked[-1].append(fin[i])
        else:
            blocked[-1].append(fin[i])
        #print(blocked)
    return(blocked)

def readfor(arc:str):
    txt = open(arc,"r").readlines()
    blocked = []
    for i in range(len(txt)):
        #print(blocked)
        f = txt[i].strip().split()
        #print(f)
        if f != []:
            if f[0] == "For":
                blocked.append([txt[i]])
            else:
                blocked[-1].append(txt[i])
        else:
            blocked[-1].append(txt[i])
    return(blocked)

def stru2poslist(stru:list):   #do not write POSCAR, put each lines in a list to form "POS" to  construct stuct object
    lattice = stru[2].strip().split()
    a = float(lattice[1])
    b = float(lattice[2])
    c = float(lattice[3])
    alpha = float(lattice[4])
    beta = float(lattice[5])
    gamma = float(lattice[6])
    #print([a,b,c,alpha,beta,gamma])
    a_car = [a, 0, 0]
    bx = b*np.cos(gamma*np.pi/180)
    by = np.sqrt(b*b-bx*bx)
    b_car = [bx,by,0]
    cx = c*np.cos(beta*np.pi/180)
    cy = c*np.cos(alpha*np.pi/180)
    cz = np.sqrt(c*c- cx*cx - cy*cy)
    c_car = [cx,cy,cz]
    #print(a_car,b_car,c_car)
    pos = {}
    ele_order = []   # 元素按首次出现顺序动态确定 (取代写死的 ["Fe","C","O","H",...])
    for line in range(3,len(stru)-2):
        atom = stru[line].strip().split()
        coord = [float(x) for x in atom[1:4]]
        if atom[0] not in pos:
            pos[atom[0]] = []
            ele_order.append(atom[0])
        pos[atom[0]].append(coord)
    #print(pos)

    # print(np.cos(90*np.pi/180))
    new = []
    new.append("temp\n")
    new.append("1" + "\n")
    new.append("%20.10f  %20.10f  %20.10f \n" %(a_car[0], a_car[1], a_car[2]))
    new.append("%20.10f  %20.10f  %20.10f \n" %(b_car[0], b_car[1], b_car[2]))
    new.append("%20.10f  %20.10f  %20.10f \n" %(c_car[0], c_car[1], c_car[2]))

    ele = []
    ele_num = []
    all = []
    for k in ele_order:   # ele_order: 元素首次出现顺序 (上面构建 pos 时记录)
        ele.append(k)
        ele_num.append(len(pos[k]))
    tempele = ""
    for elenum in range(len(ele)):
        tempele = tempele + ("%5s" %(ele[elenum]))
    new.append(tempele + "\n")

    tempnum = ""
    for numnum in range(len(ele_num)):
        tempnum = tempnum + ("%5s" %(str(ele_num[numnum])))
    new.append(tempnum + "\n")
    new.append("Cartesian \n")

    for atomnum in range(len(ele)):
        to_write= pos[ele[atomnum]]
        for n in to_write:
            new.append("%20.10f %20.10f %20.10f \n" %(n[0], n[1], n[2]))
    return new

def carblocklist2strulist(carblocklist):
    strulist = []
    import sys
    for i in range(len(carblocklist)):
        carblock = carblocklist[i]
        if len(carblock) < 3:
            print(f"Warning: skipping malformed structure block {i} (only {len(carblock)} lines)", file=sys.stderr)
            continue
        try:
            tempstru = struct(stru2poslist(carblock))
        except (IndexError, ValueError) as e:
            print(f"Warning: skipping structure block {i} ({e})", file=sys.stderr)
            continue
        ene_info = carblock[0].strip().split()
        try:
            energy = float(ene_info[3])
        except (ValueError, IndexError):
            energy = 0

        strulist.append([tempstru,energy,i]) #keep index
    return strulist

def all2struct(filename):
    allblocks = readstr(filename)
    allstruct = carblocklist2strulist(allblocks)
    return allstruct
