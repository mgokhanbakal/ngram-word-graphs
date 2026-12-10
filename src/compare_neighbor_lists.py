import os
import glob
from pathlib import Path


rootdir = 'results/simrank_results/custom/bladder_cancer/consolidated_graphs'

"""print(os.path.join(rootdir, "*", ""))
print(glob.glob(os.path.join(rootdir, "*")))

for file in os.listdir(rootdir):
    d = os.path.join(rootdir, file)
    if os.path.isdir(d):
        print(d)
paths= [path for path in Path(rootdir).iterdir()]
print((paths))


paths= [path for path in Path(rootdir).rglob('*.txt')]

#print((paths))
root_list=['results\node2vec_results','results\simrank_results','results\word2vec_results']
"""
def search_for_txt(root_dir):
    subdirs=[path for path in Path(root_dir).iterdir() if path.is_dir()]
    print(subdirs)
    if len(subdirs)==0:
        paths= [path for path in Path(root_dir).rglob('*_directed*.txt')]
        word_dic={}
        for path in paths:
            for line in open(path, 'r').readlines():
                line= line.split("\t")
                key=line[0]
                value=set()
                if key in word_dic:
                    value=word_dic[key]
                for word in line[1:]:
                    value.add(word.split(',')[0])
                word_dic[key]=value  

        #paths= [path for path in Path(root_dir).rglob('*_directed*.txt')]
        """ l=list(path.parts)
        l[1]='node2vec_results'
        l[4]='consolidated'
        path = Path(*l)
        for line in open(path, 'r').readlines():
            line= line.split("\t")
            key=line[0]
            value=set()
            if key in word_dic2:
                value=word_dic2[key]
            for word in line[1:]:
                value.add(word.split(',')[0])
            word_dic2[key]=value"""
        paths= [path for path in Path(root_dir).rglob('*_undirected*.txt')]
    else:
        for subdir in subdirs:
            search_for_txt(subdir)

search_for_txt(rootdir)
