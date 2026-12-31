import numpy as np
import copy
import re
from ase.data import atomic_names, atomic_numbers, covalent_radii
from networkx.algorithms import isomorphism
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
from .nx_compat import node_link_graph
from .bond_window import HH_LIMIT, in_window
import itertools
from collections import Counter, OrderedDict
from dataclasses import dataclass
from scipy.spatial import Delaunay, QhullError
FINLINE = re.compile(r".*F\s+F\s+F.*")
TINLINE = re.compile(r".*T\s+T\s+T.*")
ADS_ELEMENTS = ("C", "H", "O", "N")
def components_match(ref_component, component) -> bool:
    """Compare an ads_graph component dict with a site component dict.

    The comparison is done over the union of the keys and missing keys count
    as 0, so graph files written before ``N`` was added (component dicts with
    only C/H/O) keep working with the extended element set.
    """
    keys = set(ref_component) | set(component)
    return all(ref_component.get(k, 0) == component.get(k, 0) for k in keys)

class _AdsorbateGraphMatcher(GraphMatcher):
    def semantic_feasibility(self, reference_node, observed_node):
        return reference_node[3] == observed_node[3]

def _match_adsorbate(graph, candidates, ads_graph):
    matches = {}
    for species in candidates:
        reference = node_link_graph(ads_graph[species]["graph"])
        matcher = _AdsorbateGraphMatcher(reference, graph)
        for mapping in matcher.subgraph_isomorphisms_iter():
            matches.setdefault(frozenset(mapping), species)
            # With equal graph sizes every mapping uses the same reference nodes.
            if len(reference) == len(graph):
                break
    return next(iter(matches.values())) if len(matches) == 1 else "not_found"

def read_file(filename):                           # acquired structure information
    f = open(filename,"r")                         # open POSCAR or CONTCAR
    POS = f.readlines()                            # convert into list
    f.close()
    a = [float(x) for x in POS[2].strip().split()] # vector [ax, ay, az]
    b = [float(x) for x in POS[3].strip().split()] # vector [bx, by, bz]
    c = [float(x) for x in POS[4].strip().split()] # vector [cx, cy, cz]
    vector = np.array([a,b,c])                     # converted into a matrix
    a_norm = np.linalg.norm(a)                     # cell parameter a
    b_norm = np.linalg.norm(b)                     # cell parameter b
    c_norm = np.linalg.norm(c)                     # cell parameter c
    D2C = vector                                           # Direct coordinates transforming into Cartessian coordinates
    C2D = np.linalg.inv(D2C)                               # Cartessian coordinates transforming into Direct coordinates
    element_type = [x for x in POS[5].strip().split()]     # string ["Fe","C","O"]
    element_num = [int(x) for x in POS[6].strip().split()] # number of elements
    if POS[7][0] == "S" or POS[7][0] == "s":               # selective dynamics or not
        start_num = 9                                      # coordintes data for POS[9] for selective dynamics
    else:
        start_num = 8                                      # coordintes data for POS[9] for selective dynamics
    if start_num == 8:
        if POS[7][0] == "D" or POS[7][0] == "d":           # direct or cartessian
            isdirect = True
        elif POS[7][0] == "C" or POS[7][0] == "c":
            isdirect = False
        else:
            print("wrong structure file")
            quit()
    elif start_num == 9:
        if POS[8][0] == "D" or POS[8][0] == "d":
            isdirect = True
        elif POS[8][0] == "C" or POS[8][0] == "c":
            isdirect = False
        else:
            print("wrong structure file")
            quit()
    isvasp = True
    if len(element_num) == len(element_type):
        sum_ele = sum(element_num)
        if len(POS) < sum_ele + start_num:
            print("wrong structure! \n")
            isvasp = False
        else:
            for i in range(start_num,(start_num + sum_ele)):
                try:
                    for x in POS[i].strip().split()[0:3]:
                        float(x)
                # except TypeError:
                #     return False
                # except ValueError:
                #     return False
                except Exception as e:
                    print(e)
                    isvasp = False
    else:
        isvasp = False
    return POS, vector, D2C, C2D, a_norm, b_norm, c_norm, element_type, element_num, start_num, isdirect, isvasp

def read_list(POS):                           # acquired structure information
    a = [float(x) for x in POS[2].strip().split()] # vector [ax, ay, az]
    b = [float(x) for x in POS[3].strip().split()] # vector [bx, by, bz]
    c = [float(x) for x in POS[4].strip().split()] # vector [cx, cy, cz]
    vector = np.array([a,b,c])                     # converted into a matrix
    a_norm = np.linalg.norm(a)                     # cell parameter a
    b_norm = np.linalg.norm(b)                     # cell parameter b
    c_norm = np.linalg.norm(c)                     # cell parameter c
    D2C = vector                                           # Direct coordinates transforming into Cartessian coordinates
    C2D = np.linalg.inv(D2C)                               # Cartessian coordinates transforming into Direct coordinates
    element_type = [x for x in POS[5].strip().split()]     # string ["Fe","C","O"]
    #print(element_type)
    #print(POS[6])
    element_num = [int(x) for x in POS[6].strip().split()] # number of elements
    if POS[7][0] == "S" or POS[7][0] == "s":               # selective dynamics or not
        start_num = 9                                      # coordintes data for POS[9] for selective dynamics
    else:
        start_num = 8                                      # coordintes data for POS[9] for selective dynamics
    if start_num == 8:
        if POS[7][0] == "D" or POS[7][0] == "d":           # direct or cartessian
            isdirect = True
        elif POS[7][0] == "C" or POS[7][0] == "c":
            isdirect = False
        else:
            print("wrong structure file")
            quit()
    elif start_num == 9:
        if POS[8][0] == "D" or POS[8][0] == "d":
            isdirect = True
        elif POS[8][0] == "C" or POS[8][0] == "c":
            isdirect = False
        else:
            print("wrong structure file")
            quit()
    isvasp = True
    if len(element_num) == len(element_type):
        sum_ele = sum(element_num)
        if len(POS) < sum_ele + start_num:
            print("wrong structure! \n")
            isvasp = False
        else:
            for i in range(start_num,(start_num + sum_ele)):
                try:
                    for x in POS[i].strip().split()[0:3]:
                        float(x)
                # except TypeError:
                #     return False
                # except ValueError:
                #     return False
                except Exception as e:
                    print(e)
                    isvasp = False
    else:
        isvasp = False
    return POS, vector, D2C, C2D, a_norm, b_norm, c_norm, element_type, element_num, start_num, isdirect, isvasp

def get_radi(atom):  # atom [x,y,z,"element_type"]
    num =atomic_numbers[atom[3]]
    rad = covalent_radii[num]
    return rad

@dataclass(frozen=True)
class TargetBondLimit:
    """Override one ARC atom pair, including in reordered adsorption subgraphs."""
    atoms: frozenset
    factor: float
    default: float


class struct(object):
    def __init__(self,init_data):                  #init_data is the filename of POSCAR or CONTCAR or *.vasp(str) or dict containing structure information
        if isinstance(init_data,str):
            self.vaspfilename = init_data
            self._init_from_file()
        elif isinstance(init_data,dict):
            self.vaspfilename = init_data["filename"]
            self._init_from_dict(init_data)
        elif isinstance(init_data,list):
            self.vaspfilename = init_data[0].strip()
            self._init_from_list(init_data)

        try:
            #self.POS, self.vector, self.D2C, self.C2D, self.a_norm, self.b_norm, self.c_norm, self.element_type, \
            #self.element_num, self.start_num, self.isdirect, self.is_vasp= read_file(self.vaspfilename)
            self.classed = self.class_struct()
            self.thickness, self.above_floor, self.all_sort = self.get_thickness()
            self.compostion = dict(zip(self.element_type,self.element_num))
            self.positions = dict(zip(self.element_type,self.classed))
            self.all = self.getall()
        except Exception as e:
            print("vasp structure file not exist")
            pass

    def _init_from_file(self):
        try:
            self.POS, self.vector, self.D2C, self.C2D, self.a_norm, self.b_norm, self.c_norm, self.element_type, \
            self.element_num, self.start_num, self.isdirect, self.is_vasp= read_file(self.vaspfilename)
            self.energy = 0

        except Exception as e:
            print("vasp structure file not exist")
            pass

    def _init_from_list(self,data):
        try:
            self.POS, self.vector, self.D2C, self.C2D, self.a_norm, self.b_norm, self.c_norm, self.element_type, \
            self.element_num, self.start_num, self.isdirect, self.is_vasp= read_list(data)
            self.energy = 0

        except Exception as e:
            print("vasp structure file not exist")
            pass

    def _init_from_dict(self,data):
        required_keys = ['POS', 'vector', 'D2C', 'C2D', 'a_norm', 'b_norm', 'c_norm', 'element_type', 'element_num', 'start_num', 'isdirect']
        for key in required_keys:
            if key not in data:
                raise KeyError(f"结构字典缺少必要键: {key}")

        # 直接赋值基础属性
        self.POS = data['POS']
        self.vector = np.array(data['vector'], dtype=float)
        self.D2C = np.array(data['D2C'], dtype=float)
        self.C2D = np.array(data['C2D'], dtype=float)
        self.a_norm = float(data['a_norm'])
        self.b_norm = float(data['b_norm'])
        self.c_norm = float(data['c_norm'])
        self.element_type = data['element_type']
        self.element_num = [int(x) for x in data['element_num']]
        self.start_num = int(data['start_num'])
        self.isdirect = bool(data['isdirect'])
        self.energy   = data["energy"]
        # 标记是否为VASP文件来源（字典构建默认为False）
        self.is_vasp = True

        # 校验数据合法性
        if len(self.element_type) != len(self.element_num):
            raise ValueError("element_type与element_num长度不匹配")
        if self.vector.shape != (3, 3):
            raise ValueError("vector必须是3x3矩阵")

    def class_struct(self):
        if self.is_vasp == True:
            start = self.start_num
            struct_classed = []
            for i in range(0, len(self.element_type), 1):
                POS_list = []
                ele_typ = self.element_type[i]
                for j in range(start, (start + self.element_num[i])):
                    POS_j = [x for x in self.POS[j].strip().split()]
                    POS_float = []
                    for k in range(0, 3):
                        POS_float.append((float(POS_j[k])))
                    POS_float.append(ele_typ)
                    if FINLINE.match(self.POS[j]):
                        POS_float.append("F")
                    elif TINLINE.match(self.POS[j]):
                        POS_float.append("T")
                    else:
                        POS_float.append("\t")
                    POS_list.append(POS_float)
                struct_classed.append(POS_list)
                start = start + self.element_num[i]
            if self.isdirect == False:
                for i in range(0, len(struct_classed), 1):
                    for j in range(0, len(struct_classed[i]), 1):
                        a = np.dot(struct_classed[i][j][0:3], self.C2D)
                        b = a.tolist()
                        #if b[2] > 0.90:
                        #    b[2] = b[2] - 1
                        struct_classed[i][j][0:3] = b
            if self.isdirect == True:
                for i in range(0, len(struct_classed), 1):
                    for j in range(0, len(struct_classed[i]), 1):
                        if struct_classed[i][j][2] > 0.9:
                            struct_classed[i][j][2] = struct_classed[i][j][2] - 1
            return struct_classed

    def getall(self):
        allatoms = []
        for i in range(len(self.classed)):
            for j in range(len(self.classed[i])):
                allatoms.append(self.classed[i][j])
        return allatoms

    def get_thickness(self):
        all = []
        for i in self.classed:
            for j in i:
                all.append(j)
        all.sort(key = lambda x : x[2])
        thickness =self.tran2c(all[-1])[2] - self.tran2c(all[0])[2]
        above_floor = self.tran2c(all[0])[2]
        return thickness, above_floor, all

    def get_element(self,a):
        if a in self.element_type:
            return self.element_type.index(a)
        else:
            print("%s is not in %s !" %(a, self.vaspfilename))

    def remove(self, to_remove):
        cp = copy.deepcopy(self)
        inserted = {id(cp.all[i]) for i in getattr(cp, "ads_indices", ())}
        ele_index = self.get_element(to_remove[3])
        if to_remove in self.classed[ele_index]:
            if cp.element_num[ele_index] > 1:
                cp.element_num[ele_index] = cp.element_num[ele_index] -1
                cp.classed[ele_index].remove(to_remove)
            else:
                cp.element_num.pop(ele_index)
                cp.element_type.pop(ele_index)
                cp.classed.pop(ele_index)

        else:
            print("there is no %s \n" %(to_remove))

        cp.all = cp.getall()
        if hasattr(cp, "ads_indices"):
            cp.ads_indices = [i for i, atom in enumerate(cp.all) if id(atom) in inserted]
            if not cp.ads_indices:
                del cp.ads_indices
        return cp

    def add(self, to_add):
        return self.add_atoms((to_add,))

    def add_atoms(self, atoms):
        """Return a copy with new atoms appended in the existing species order."""
        result = copy.deepcopy(self)
        inserted = {id(result.all[i]) for i in getattr(result, "ads_indices", ())}
        for atom in atoms:
            inserted.add(id(atom))
            symbol = atom[3]
            if symbol in result.element_type:
                index = result.get_element(symbol)
                result.element_num[index] += 1
                result.classed[index].append(atom)
            else:
                result.element_type.append(symbol)
                result.element_num.append(1)
                result.classed.append([atom])
        result.all = result.getall()
        result.ads_indices = [i for i,a in enumerate(result.all) if id(a) in inserted]
        return result

    def dist(self,a,b):
        x = np.array([float(x) for x in a[0:3]])
        y = np.array([float(x) for x in b[0:3]])
        x = x%1   # for x, y >1 or < -1
        y = y%1
        if ((x[0] - y[0]) > 0.5):
            x_r0 = x[0] - 1
        elif ((x[0] - y[0]) < -0.5):
            x_r0 = x[0] + 1
        else:
            x_r0 = x[0]
        if ((x[1] - y[1]) > 0.5):
            x_r1 = x[1] - 1
        elif ((x[1] - y[1]) < -0.5):
            x_r1 = x[1] + 1
        else:
            x_r1 = x[1]
        x_r = [x_r0, x_r1, x[2]]
        x_r = np.array(x_r)
        x_c = np.dot(x_r, self.D2C)
        y_c = np.dot(y, self.D2C)
        dist = np.linalg.norm(x_c - y_c)
        return dist

    def dist3d(self,a,b):
        x = np.array([float(x) for x in a[0:3]])
        y = np.array([float(x) for x in b[0:3]])
        x = x%1
        y = y%1
        if ((x[0] - y[0]) > 0.5):
            x_r0 = x[0] - 1
        elif ((x[0] - y[0]) < -0.5):
            x_r0 = x[0] + 1
        else:
            x_r0 = x[0]
        if ((x[1] - y[1]) > 0.5):
            x_r1 = x[1] - 1
        elif ((x[1] - y[1]) < -0.5):
            x_r1 = x[1] + 1
        else:
            x_r1 = x[1]
        if ((x[2] - y[2]) > 0.5):
            x_r2 = x[2] - 1
        elif ((x[2] - y[2]) < -0.5):
            x_r2 = x[2] + 1
        else:
            x_r2 = x[2]
        x_r = [x_r0, x_r1, x_r2]
        x_r = np.array(x_r)
        x_c = np.dot(x_r, self.D2C)
        y_c = np.dot(y, self.D2C)
        dist = np.linalg.norm(x_c - y_c)
        return dist

    def _dist3d_batch(self, left, right):
        """Vectorized dist3d for fractional coordinates already wrapped into [0, 1)."""
        delta = left - right
        shifts = (delta < -0.5).astype(int) - (delta > 0.5)
        return np.linalg.norm((left + shifts) @ self.D2C - right @ self.D2C, axis=-1)

    def tran2c(self,atom):
        x = atom[0]
        y = atom[1]
        z = atom[2]
        car = np.array([x,y,z])
        car = np.dot(car, self.D2C)
        car = car.tolist()
        for i in atom[3:]:
            car.append(i)
        return car

    def dif_vect_car(self,atomlist1,atomlist2): #calculate the differentiate  vector between two lists of atom in direct coordinates under pbc
        a = np.array([x[:3] for x in atomlist1])
        b = np.array([x[:3] for x in atomlist2])
        c = (a - b) - np.round(a-b)
        c_car = np.dot(c,self.D2C)
        return c_car

    def tran2d(self,atom):
        x = atom[0]
        y = atom[1]
        z = atom[2]
        car = np.array([x,y,z])
        car = np.dot(car, self.C2D)
        car = car.tolist()
        for i in atom[3:]:
            car.append(i)
        return car

    def cal_vect(self,a,b):
        a_ar = np.array(a[0:3])
        b_ar = np.array(b[0:3])
        vect = b_ar -a_ar
        vect = vect.tolist()
        for i in b[3:]:
            vect.append(i)
        return vect

    def cal_sumvect(selfs,a,b):
        a_ar = np.array(a[0:3])
        b_ar = np.array(b[0:3])
        vect = b_ar + a_ar
        vect = vect.tolist()
        for i in b[3:]:
            vect.append(i)                 #keep element type of b
        return vect

    def rotate(self,dir_cor, theta):
        a = np.cos(np.array([(theta), (np.pi / 2 + theta), (np.pi / 2)]))
        b = np.cos(np.array([(np.pi / 2 - theta), theta, (np.pi / 2)]))
        c = np.array([0,0,1])
        matrix = np.vstack((a, b, c))
        matrix = matrix.T
        coord = np.array(dir_cor[0:3])
        new = np.dot(coord,matrix)
        new = new.tolist()
        for i in dir_cor[3:]:
            new.append(i)
        return new

    H_1 = [[0.19446647200000028, -0.014138221999999924, 1.0987401010000006, 'H', 'T']]
    H_2 = [[-0.08963441799999994, -0.817165375, 0.7682170860000005, 'H','T'],
           [0.3323345190000001, 0.8348226549999999, 0.6960830680000007, 'H','T']]
    H_3 = [[-0.7268000840000001, 0.4037265779999988, 0.7377066620000008, 'H','T'],
           [0.9764328010000001, 0.5092935559999994, 0.22347402600000077, 'H','T'],
           [0.21751070000000006, -1.0526399610000006, 0.32147121499999987, 'H','T']]
    def vect_dist(self):
        """Return the mean distance of each atom to all atoms, sorted by species."""
        if not self.all:
            return []
        right = np.asarray([atom[:3] for atom in self.all], dtype=float) % 1.0
        vector = []
        for group in self.classed:
            left = np.asarray([atom[:3] for atom in group], dtype=float) % 1.0
            means = []
            for start in range(0, len(left), 32):
                distances = self._dist3d_batch(left[start:start + 32, None], right)
                means.extend(distances.mean(axis=1))
            vector.extend(sorted(means))
        return vector

    def _vect_dist_scalar(self):
        """Evaluate the fingerprint using scalar distances and summation order."""
        n = len(self.all)
        vect = []
        for i in range(len(self.classed)):
            temp = []
            for j in range(len(self.classed[i])):
                dist = 0
                for k in range(len(self.all)):
                    dist = self.dist3d(self.classed[i][j],self.all[k]) + dist
                dist = dist/n
                temp.append(dist)
            temp.sort()
            vect = vect + temp
        return(vect)

    def locate_atom(self, atom):
        if atom[3] in self.element_type:
            eleseq = self.element_type.index(atom[3])
            if atom in self.classed[eleseq]:
                atomseq = self.classed[eleseq].index(atom)
                return([eleseq,atomseq])
            else:
                return([])
        else:
            return([])

    def replace(self,atom_to_remove, new_atom):  ## replace atom and keep the sequence
        if self.locate_atom(atom_to_remove) != [] and atom_to_remove[3] == new_atom[3]:
            newstructure = copy.deepcopy(self)
            newstructure.classed[self.locate_atom(atom_to_remove)[0]][self.locate_atom(atom_to_remove)[1]] = new_atom
            newstructure.all = newstructure.getall()
            return(newstructure)
        else:
            #print(self.locate_atom(atom_to_remove))
            #print(new_atom)
            return None

    def matrixofdist(self,atomlist):
        matr = []
        disttree = {}
        fartree = {}
        cn       = {}
        for i in range(len(atomlist)):
            row_i = []
            disttree[i] = {}
            fartree[i] = {}
            atom_i = self.all[i]
            ri = covalent_radii[atomic_numbers[atom_i[3]]]
            for j in range(len(atomlist)):
                atom_j = self.all[j]
                rj = covalent_radii[atomic_numbers[atom_j[3]]]
                dist = self.dist3d(atom_i,atom_j)
                row_i.append(dist)
                if in_window(dist, ri+rj, atom_i[3] == atom_j[3] == "H"):
                    disttree[i][j] = dist
                if 0.78*(ri + rj) <= dist <= 1.6*(ri + rj):
                    fartree[i][j] = dist
            cn[i] = len(disttree[i])
            matr.append(row_i)
        distmat = np.array(matr)
        return distmat, disttree, fartree, cn

    def extent_surface(self,atomlist):
        mat, tree, fartree, cn = self.matrixofdist(atomlist)
        extentlist = []
        for i in range(len(atomlist)):
            temp = []
            for j in tree[i]:
                a = atomlist[i][0] - atomlist[j][0]
                b = atomlist[i][1] - atomlist[j][1]
                if a > 0.5 and abs(b) <= 0.5:
                    temp = [atomlist[j][0] + 1, atomlist[j][1],atomlist[j][2]]
                if a < -0.5 and abs(b) <= 0.5:
                    temp = [atomlist[j][0] -1, atomlist[j][1],atomlist[j][2]]
                if abs(a) <= 0.5 and b > 0.5:
                    temp = [atomlist[j][0], atomlist[j][1]+1, atomlist[j][2]]
                if abs(a) <=0.5 and b < -0.5:
                    temp = [atomlist[j][0],atomlist[j][1] -1, atomlist[j][2]]
                if a > 0.5 and b > 0.5:
                    temp = [atomlist[j][0]+1,atomlist[j][1]+1,atomlist[j][2]]
                if a < -0.5 and b < -0.5:
                    temp = [atomlist[j][0]-1,atomlist[j][1]-1,atomlist[j][2]]
                if a >0.5 and b <-0.5:
                    temp = [atomlist[j][0] +1,atomlist[j][1] -1,atomlist[j][2]]
                if a < -0.5 and b > 0.5:
                    temp = [atomlist[j][0] - 1,atomlist[j][1]+1,atomlist[j][2]]
                if len(temp) == 3:
                    new = self.tran2c(temp)
                    if new not in extentlist:
                        extentlist.append(new)
        return(extentlist)

    def searchbond(self, atomlist, bond_min=0.78, bond_max=1.15):
        bonds = {}
        graph = nx.Graph()
        if len(atomlist) < 2:
            graph.add_nodes_from(map(tuple, atomlist))
            return bonds, graph

        coordinates = np.asarray([atom[:3] for atom in atomlist], dtype=float) % 1.0
        radii = np.asarray([covalent_radii[atomic_numbers[atom[3]]] for atom in atomlist])
        tolerance = 64 * np.finfo(float).eps * max(1.0, np.abs(self.D2C).max())
        for i, atom in enumerate(atomlist[:-1]):
            distances = self._dist3d_batch(coordinates[i], coordinates[i + 1:])
            radius_sums = radii[i] + radii[i + 1:]
            limit = bond_max.default if isinstance(bond_max, TargetBondLimit) else bond_max
            lower, upper = bond_min * radius_sums, limit * radius_sums
            if limit == 1.15 and atom[3] == "H":
                for offset, other in enumerate(atomlist[i + 1:]):
                    if other[3] == "H":
                        upper[offset] = HH_LIMIT
            if isinstance(bond_max, TargetBondLimit) and tuple(atom) in bond_max.atoms:
                for offset, other in enumerate(atomlist[i + 1:]):
                    if tuple(other) in bond_max.atoms:
                        upper[offset] = bond_max.factor * radius_sums[offset]
            # Use the scalar distance at either boundary to preserve inclusive
            # bond decisions when vectorized arithmetic rounds differently.
            at_boundary = (np.abs(distances - lower) <= tolerance) | (np.abs(distances - upper) <= tolerance)
            for offset in np.flatnonzero(at_boundary):
                distances[offset] = self.dist3d(atom, atomlist[i + 1 + offset])
            for offset in np.flatnonzero((lower <= distances) & (distances <= upper)):
                other = atomlist[i + 1 + offset]
                pair = tuple(sorted((atom[3], other[3])))
                bonds.setdefault(pair, []).append((atom, other))
                graph.add_edge(tuple(atom), tuple(other))
        return bonds, graph

    def getads(self,ads_b, ads_a,bmin=0.78,bmax=1.15, *, first_only=False): #find is ads_a a subgraph in ads_b
        bonds_a, g1 = self.searchbond(ads_a,bmin,bmax)
        bonds_b, g2 = self.searchbond(ads_b,bmin,bmax)
        #print(bonds_a)
        #print(bonds_b)
        theads = []
        is_ads = False
        tocont = True
        for i in bonds_a:
            if i not in bonds_b:
                print("there is no %s %s bond" %(i[0],i[1]))
                tocont = False
                break
            elif len(bonds_b[i]) < len(bonds_a[i]):
                print("there is no %s %s bond" %(i[0],i[1]))
                tocont = False
                break
        if tocont == True:
            subgraph_isomorphism = nx.isomorphism.GraphMatcher(g2,g1)
            for mapping in subgraph_isomorphism.subgraph_isomorphisms_iter():
                if all(atom[3] == ref[3] for atom, ref in mapping.items()):
                    temp = sorted(mapping)
                    if temp not in theads:
                        theads.append(temp)
                    if first_only:
                        break
        if len(theads) > 0:
            is_ads = True
        return is_ads, theads

    def splitads(self,ads,subads1,subads2,bmin=0.78, bmax=1.15):  #split a group of atoms into two subgroup, eg. split CH2CHO into CH2 and CHO
        adsbonds, g = self.searchbond(ads,bmin,bmax)
        subads1bonds, g1 = self.searchbond(subads1,bmin,bmax)
        subads2bonds, g2 = self.searchbond(subads2,bmin,bmax)
        edges = list(g.edges())
        all_mappings = []
        all_bonds    = []
        split_result = []
        for edge in edges:
            g_copy = g.copy()
            g_copy.remove_edge(*edge) #edit
            components = [g_copy.subgraph(c).copy() for c in nx.connected_components(g_copy)]
            if len(components) == 2:
                gm1 = isomorphism.GraphMatcher(components[0],g1)
                gm2 = isomorphism.GraphMatcher(components[1],g2)
                for mapping1 in gm1.isomorphisms_iter():
                    g1_ok = True
                    for keys in mapping1:
                        #print("splitted")
                        #print(keys)
                        #print("pattern")
                        #print(mapping1[keys])
                        if keys[3] != mapping1[keys][3]:
                            g1_ok = False
                            break
                    if g1_ok == True:
                        for mapping2 in gm2.isomorphisms_iter():
                            g2_ok = True
                            for keys in mapping2:
                                #print("splitted")
                                #print(keys)
                                #print("pattern")
                                #print(mapping2[keys])
                                if keys[3] != mapping2[keys][3]:
                                    g2_ok = False
                                    break
                            #print(g2_ok)
                            if g2_ok == True:
                                temp1 = []
                                temp2 = []
                                for keys in mapping1:
                                    #print("keys")
                                    #print(keys)
                                    #print("value")
                                    #print(mapping1[keys])
                                    atom = list(keys)
                                    temp1.append(atom)
                                   # print(atom)
                                for keys in mapping2:
                                    atom = list(keys)
                                    temp2.append(atom)
                                    #print(atom)
                                temp1.sort()
                                temp2.sort()
                                if (len(temp1)>0) and (len(temp2)>0) and (temp1,temp2) not in all_mappings:
                                    all_mappings.append((temp1,temp2))
                                    all_bonds.append(edge)
                                    if list(edge[0]) in temp1 and list(edge[1]) in temp2:
                                        split_1 = [temp1,list(edge[0])]
                                        split_2 = [temp2,list(edge[1])]
                                        #print(1)
                                    elif list(edge[1]) in temp1 and list(edge[0]) in temp2:
                                        split_1 = [temp1,list(edge[1])]
                                        split_2 = [temp2,list(edge[0])]
                                        #print(2)
                                    else:
                                        raise ValueError("bad recognization")
                                    split_result.append([split_1,split_2])
                gm1 = isomorphism.GraphMatcher(components[0],g2)
                gm2 = isomorphism.GraphMatcher(components[1],g1)
                for mapping1 in gm1.isomorphisms_iter():
                    g1_ok = True
                    for keys in mapping1:
                        #print(keys)
                        #print(mapping1[keys])
                        if keys[3] != mapping1[keys][3]:
                            g1_ok = False
                            break
                    if g1_ok == True:
                        for mapping2 in gm2.isomorphisms_iter():
                            g2_ok = True
                            for keys in mapping2:
                                #print("splitted")
                                #print(keys)
                                #print("pattern")
                                #print(mapping2[keys])
                                if keys[3] != mapping2[keys][3]:
                                    g2_ok = False
                                    break
                            if g2_ok == True:
                                temp1 = []
                                temp2 = []
                                for keys in mapping1:
                                    atom = list(keys)
                                    temp2.append(atom)
                                for keys in mapping2:
                                    atom = list(keys)
                                    temp1.append(atom)
                                temp1.sort()
                                temp2.sort()
                                if (len(temp1)>0) and (len(temp2)>0) and (temp1,temp2) not in all_mappings:
                                    all_mappings.append((temp1,temp2))
                                    all_bonds.append(edge)
                                    #print(edge[0])
                                    #print(edge[1])
                                    if list(edge[0]) in temp1 and list(edge[1]) in temp2:
                                        split_1 = [temp1,list(edge[0])]
                                        split_2 = [temp2,list(edge[1])]
                                        #print(1)
                                    elif list(edge[1]) in temp1 and list(edge[0]) in temp2:
                                        split_1 = [temp1,list(edge[1])]
                                        split_2 = [temp2,list(edge[0])]
                                        #print(2)
                                    else:
                                        raise ValueError("bad recognization")
                                    split_result.append([split_1,split_2])
        return all_mappings,all_bonds,split_result

    def istooclose(self,atomlist1,atomlist2,dist_c=0.7):
        '''
        judge whether there are extreme short distance between two group of atoms
        '''
        tooclose = False
        for i in range(len(atomlist1)):
            if tooclose == True:
                break
            for j in range(len(atomlist2)):
                r1 = get_radi(atomlist1[i])
                r2 = get_radi(atomlist2[j])
                d = self.dist(atomlist1[i],atomlist2[j])
                #print(d, dist_c*(r1+r2))
                if d < dist_c*(r1+r2) and atomlist1[i] != atomlist2[j]:
                    tooclose = True
                    break

        return tooclose

    def _substrate_indices(self):
        from ..constraints import _indices
        excluded = set(_indices(getattr(self, "ads_indices", ()), len(self.all), "adsorbate"))
        return [i for i in range(len(self.all)) if i not in excluded]

    def getsurface(self, alpha_value=None, *, indices=False, anchors=()):
        """Probe from above, scan with 'alpha', or supply a fixed alpha value."""
        from .surface_probe import default_probe, surface_method, anchor_surface
        from .surface_alpha import SurfaceSelection, select_surface
        keep = self._substrate_indices()
        if not keep:
            raise ValueError("Surface selection requires substrate atoms")
        points = np.asarray([self.tran2c(self.all[i])[:3] for i in keep])
        if alpha_value is None:
            alpha_value = surface_method()
        if alpha_value == "probe":
            radii = [covalent_radii[atomic_numbers[self.all[i][3]]] for i in keep]
            result = default_probe(points, self.D2C, radii)
            if anchors:
                result = anchor_surface(points, self.D2C, radii, anchors, result)
            if not result.indices:
                fallback = select_surface(points, self.D2C)
                result = SurfaceSelection(fallback.indices, fallback.alpha, fallback.interval,
                                          "probe_empty_" + fallback.method)
        elif alpha_value == "alpha":
            result = select_surface(points, self.D2C)
        elif isinstance(alpha_value, str):
            raise ValueError("Expected 'probe', 'alpha' or a numeric alpha value")
        else:
            from alphashape import alphashape
            offsets = [(0,0,0), (1,0,0), (1,1,0), (1,-1,0), (0,1,0),
                       (0,-1,0), (-1,0,0), (-1,1,0), (-1,-1,0)]
            images = points[None,:,:] + (np.asarray(offsets) @ self.D2C)[:,None,:]
            mesh = alphashape(images.reshape(-1,3), alpha=alpha_value)
            vertices = set(map(tuple, mesh.vertices))
            mid = (points[:,2].max() + points[:,2].min())*.5
            ids = tuple(i for i,p in enumerate(points) if p[2] > mid and tuple(p) in vertices)
            result = SurfaceSelection(ids, alpha_value, None, "fixed")
        if len(keep) != len(self.all):
            from dataclasses import replace
            # Map both the seeds and per-atom diagnostics back to the input numbering.
            updates = dict(indices=tuple(keep[i] for i in result.indices))
            if hasattr(result, "areas"):
                areas = np.zeros((len(result.areas), len(self.all)))
                areas[:, keep] = result.areas
                updates["areas"] = tuple(map(tuple, areas.tolist()))
            result = replace(result, **updates)
        self.surface_selection = result
        return list(result.indices) if indices else [self.all[i] for i in result.indices]

    def recognition(self, ads_graph, bond_min=0.78, bond_max=1.15, *, ads_indices=None):
        """Return the species identified by composition and element-labelled bonds."""
        names, _ = self._recognize_adsorbates(ads_graph, bond_min, bond_max, include_atoms=False, ads_indices=ads_indices)
        return names

    def _recognize_adsorbates(self, ads_graph, bond_min, bond_max, *, include_atoms, ads_indices=None):
        atoms = [atom for atom in self.all if atom[3] in ADS_ELEMENTS]
        if ads_indices is None:
            ads_indices = getattr(self, "ads_indices", None)
        if ads_indices is not None:
            from ..constraints import _indices
            ids = _indices(ads_indices, len(self.all), "adsorbate indices")
            active = [self.all[i] for i in ids]
            if not active or any(a[3] not in ADS_ELEMENTS for a in active):
                raise ValueError("Invalid adsorbate composition")
            # Keep the normal bond window for cross-boundary contacts, even at TS.
            if len(active) < len(atoms):
                chosen = set(map(tuple, active))
                _, whole = self.searchbond(atoms)
                if any((x in chosen) != (y in chosen) for x,y in whole.edges):
                    return ["substrate_bond"], []
            atoms = active
        _, graph = self.searchbond(atoms, bond_min, bond_max)
        graph.add_nodes_from(map(tuple, atoms))

        names = []
        groups = []
        for atom in nx.isolates(graph):
            if ads_indices is not None or atom[3] != "C":
                names.append(atom[3])
                if include_atoms:
                    groups.append([list(atom)])

        for connected in nx.connected_components(graph):
            if len(connected) == 1:
                continue
            component_graph = graph.subgraph(connected)
            ads = list(component_graph.nodes)
            component = Counter(atom[3] for atom in ads)
            candidates = [
                name for name, entry in ads_graph.items()
                if components_match(entry["component"], component)
            ]
            names.append(_match_adsorbate(component_graph, candidates, ads_graph))
            if include_atoms and candidates:
                groups.append(self.rebuildatomlist(ads))

        return names or ["C"], groups

    def rebuildatomlist(self,atoms):
        from ..ordering import AtomOrder
        order = AtomOrder.from_symbols([a[3] for a in atoms])
        return [atoms[i] for i in order.new_to_old]

    def delaunaysites(self, alpha=None, filt=False, mask=((0, 1.0), (0, 1.0)),
                      *, periodic_fallback=False, anchors=()):
        """Return fractional adsorption sites from the exposed surface atoms."""
        try:
            surfaceatoms = self.getsurface(alpha, anchors=anchors)
        except IndexError as exc:
            # trimesh can fail while repairing an empty alpha mesh on open slabs.
            if not periodic_fallback or "too many indices" not in str(exc):
                raise
            surfaceatoms = []
        if periodic_fallback and not surfaceatoms:
            # Keep the uppermost 1.5 Angstrom as seeds for the periodic triangulation.
            substrate = [self.all[i] for i in self._substrate_indices()]
            heights = [self.tran2c(row)[2] for row in substrate]
            top = max(heights)
            surfaceatoms = [row for row,z in zip(substrate,heights) if z >= top - 1.5]

        extsurf = self.extent_surface(surfaceatoms)

        atop = []
        for i in range(len(surfaceatoms)):
            atom_C = self.tran2c(surfaceatoms[i])
            temp = atom_C[0:3]
            extsurf.append(temp)
            atop.append(temp)

        extsurf = np.array(extsurf)

        atop = np.array(atop)
        try:
            tri = Delaunay(extsurf.reshape(-1, 3)[:, :2])
        except QhullError:
            if not periodic_fallback or not len(atop):
                raise
            # A small supercell can have too few distinct surface atoms for
            # the neighbor-based extension to span both periodic directions.
            images = np.array([(i, j, 0) for i, j in itertools.product(range(-1, 2), repeat=2)])
            offsets = images @ self.D2C
            extsurf = (atop[None, :, :] + offsets[:, None, :]).reshape(-1, 3)
            tri = Delaunay(extsurf[:, :2])
        pos_nodes = extsurf[tri.simplices]

        hollow = np.array([t.sum(axis=0)/3 for t in pos_nodes])

        bridge = []
        for i in pos_nodes:
            bridge.append((i[0]+i[1])/2)
            bridge.append((i[0]+i[2])/2)
            bridge.append((i[1]+i[2])/2)
        bridge = np.array(bridge)

        delauney_site = atop.tolist() + hollow.tolist() + bridge.tolist()
        direct_site   = []
        for kk in range(len(delauney_site)):
            direct_coord = self.tran2d(delauney_site[kk])
            if filt == False:
                direct_site.append(direct_coord)
            else:
                if (mask[0][0] <= direct_coord[0] < mask[0][1]) and  (mask[1][0] <= direct_coord[1] < mask[1][1]):
                   direct_site.append(direct_coord)

        return direct_site
