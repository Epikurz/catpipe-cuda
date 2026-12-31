from .vasptools import struct
from .lasptools import ALLSTR
from .fs_generator import get_is
import os
import numpy as np
def readfreq(filename):
    if not os.path.isfile(filename):
        return None, None
    else:
        f = open(filename,"r")
        block = []
        freq_file = f.readlines()
        f.close()


        freq = float(freq_file[1].strip().split()[0])

        for i in range(2,len(freq_file)):
            if "*" not in freq_file[i]:
                vect = freq_file[i].strip().split()
                vect = [float(x) for x in vect]

                if len(vect) == 3:

                    block.append(vect)
            else:
                break
        return np.array(block),freq

def get_bond(slab:struct,isname:str,fsname1:str,fsname2:str,database:dict,bmin=0.78, bmax=1.6, *, ads_indices=None):
    ads_is = get_is(slab,isname, database,bmin,bmax,ads_indices=ads_indices)
    #print(ads_is)
    if ads_is == None:
        #print("fail to get adsorbate: %s" %(isname))
        return []
    a1 = []
    for i in database[fsname1]:
        new = slab.tran2d(i)
        a1.append(new)
    a2 = []
    for i in database[fsname2]:
        new = slab.tran2d(i)
        a2.append(new)
    try:
        split_a,bond,split_result = slab.splitads(ads_is,a1,a2,bmin,bmax)
    except ValueError:
        return []
    possible_bonds = []

    if len(split_result) >= 1:
        for i in range(len(split_result)):
            a = split_result[i][0][1]
            b = split_result[i][1][1]
            vect_bond = slab.dif_vect_car([a],[b])
            length = np.linalg.norm(vect_bond[0])
            a_indx = slab.all.index(a)
            b_indx = slab.all.index(b)
            possible_bonds.append([a_indx,b_indx,vect_bond,length])

    if len(possible_bonds) > 0:
        possible_bonds.sort(key = lambda x : x[-1],reverse = True)

    return possible_bonds

def anal_mode(ts_arc,vect_out,isname,fs1,fs2,datadict,graphdata,bmin=0.78,bmax=1.6,freq_min = -100, overlap_factor=0.7, *, ads_indices=None):

    from .arc_geometry import ts_geometry_issues
    issues = ts_geometry_issues(ts_arc, factor=overlap_factor)
    if issues:
        print(f"  [geometry] rejected TS/endpoints {ts_arc}: {issues}")
        return "bad"
    arc = ALLSTR(ts_arc)

    arc.recog(graphdata,bmin,bmax,overlap_factor,ads_by_frame=[ads_indices])

    stru = arc.allstr[0][0]

    if isname in arc.allstr[0][-1]:
        like_is = True
    else:
        like_is = False

    #print(arc.allstr[0][-1])

    bond = get_bond(stru,isname,fs1,fs2,datadict,bmin,bmax,ads_indices=ads_indices)
    #print(bond)

    vectors, freq = readfreq(vect_out)

    #print("same length of atoms:%s" %(len(vectors) == len(stru.all)))
    #print("imaginary frequence lower than %s cm -1 %s" %(freq_min, freq < freq_min))

    vect_norm = np.linalg.norm(vectors,axis=1)

    sumnorm = np.sum(vect_norm)
    #print(np.argmax(vect_norm))
    intensive = np.argmax(vect_norm)
    frac = np.max(vect_norm)/sumnorm


    quality = "bad"

    if len(bond) > 0 and freq < freq_min and like_is:
        for i in range(len(bond)):

            index1 = bond[i][0]
            index2 = bond[i][1]

            if intensive in [index1,index2]:

                vect1 = vectors[bond[i][0]]
                #print(vect1)
                vect2 = vectors[bond[i][1]]
                vect3 = bond[i][2][0]
                #print(vect3)

                dot1 = np.dot(vect1,vect3)/(np.linalg.norm(vect1)*np.linalg.norm(vect3))
                dot2 = np.dot(vect2,vect3)/(np.linalg.norm(vect2)*np.linalg.norm(vect3))

                #if dot1 * dot2  <  -0.6  and i == 0:
                if dot1 * dot2  <  -0.6  :
                    quality = "good"
                    break

                elif frac > 0.5 and (abs(dot1) > 0.8 or abs(dot2) > 0.8):
                    quality = "medium"

    return quality
