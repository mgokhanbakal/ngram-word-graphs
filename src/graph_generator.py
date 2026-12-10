import itertools
from collections import Counter
import collections
import pickle
import gzip
from timeit import default_timer as timer
from datetime import timedelta
import networkx as nx
import sys
from operator import itemgetter
from os import listdir
from os.path import isfile, join
import glob
import ntpath
import os
#from networkx.algorithms.similarity import simrank_similarity
import gensim
from gensim.models import Word2Vec
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, word_tokenize
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, word_tokenize
import re
from nltk.corpus import stopwords
from tqdm import tqdm
from node2vec import Node2Vec

# ---------------------------------------------------------------------------
# Paths (originally absolute paths on the authors' machine).
# DATA_DIR   : folder that contains n-gram_objects/, graphML_files/, node2vec_models/, ...
# CORPUS_DIR : folder with the preprocessed corpus pickles and the PMID lists
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("NGRAM_GRAPH_DATA_DIR", "./")
CORPUS_DIR = os.environ.get("NGRAM_GRAPH_CORPUS_DIR", "./corpus/")

#CONSTANTS
REPLACE_BY_SPACE_RE = re.compile('[/(){}\[\]\|@,;]')
BAD_SYMBOLS_RE = re.compile('[^0-9a-z #+_]')
STOPWORDS = set(stopwords.words('english'))
THRESHOLD_VALUES = [500, 250, 100, 50]
NGRAM_LIST = ["bigram", "trigram", "fourgram", "fivegram"]

def ReadAFile(fileName):
    basePath = CORPUS_DIR + ""
    f = open(basePath + fileName,'r')
    lines = [x.rstrip() for x in f.readlines()]
    return lines

def LoadTokensDF_Pickle(fileName):
    basePath = CORPUS_DIR + ""
    df = pd.read_pickle(basePath+fileName + "_DF_Tokens_Cleaned_Lemmatized_ENGLISH_only_gzip_pkl", compression='gzip')
    return df

def LoadNgramList(fileName, disease):
    basePath = DATA_DIR + "n-gram_objects/" + disease + "/"
    fp=gzip.open(basePath + fileName + '_gzip_pkl','rb')
    loadedObj= pickle.load(fp)
    fp.close()
    return loadedObj
    
def ExtractNodesFromNGramCounterList(nGramCounterList):
    edges = [x for (x, y) in nGramCounterList]
    flattenedNodeTuple = list(sum(edges,()))
    return flattenedNodeTuple

def ExtractEdgesFromBiGramCounterList(nGramCounterList):
    edges = [x for (x, y) in nGramCounterList]
    return edges

def ExtractEdgesFromTriGramCounterList(nGramCounterList):
    edges = [x for (x, y) in nGramCounterList]
    tempExpandedEdges = list(sum([((x, y), (y, z)) for (x, y, z) in edges],()))
        
    return tempExpandedEdges

def ExtractEdgesFromFourGramCounterList(nGramCounterList):
    edges = [x for (x, y) in nGramCounterList]    
    tempExpandedEdges = [k for k in ([(w, x), (x, y), (y, z)] for (w, x, y, z) in edges)]
    
    return list(itertools.chain.from_iterable(tempExpandedEdges))

def ExtractEdgesFromFiveGramCounterList(nGramCounterList):
    edges = [x for (x, y) in nGramCounterList]    
    
    tempExpandedEdges = [k for k in ([(v, w), (w, x), (x, y), (y, z)] for (v, w, x, y, z) in edges)]
    
    return list(itertools.chain.from_iterable(tempExpandedEdges))

def GetListOfEdges(nGramType, threshold, diseaseNameArg):
    #Loading the all relevant ngrams
    nGramList = LoadNgramList(nGramType, diseaseNameArg) 
    
    #Counting and sorting ngrams
    itemCounterNGram = collections.Counter(nGramList)    
    sortedNGramList = sorted(itemCounterNGram.items(), key=lambda pair: pair[1], reverse=True)
    #filtering the n-grams to retain only the ones occuring at least given threshold times
    filteredItemsNGram = [(x, y) for (x, y) in sortedNGramList if y >= threshold]
    
    if nGramType == "bigram":
        edgeListNGrams = ExtractEdgesFromBiGramCounterList(filteredItemsNGram)
    elif nGramType == "trigram":
        edgeListNGrams = ExtractEdgesFromTriGramCounterList(filteredItemsNGram)
    elif nGramType == "fourgram":
        edgeListNGrams = ExtractEdgesFromFourGramCounterList(filteredItemsNGram)
    else:
        edgeListNGrams = ExtractEdgesFromFiveGramCounterList(filteredItemsNGram)
    
    return edgeListNGrams

def ConvertMultiGraphToSimpleGraph(M):
    G = nx.Graph()
    for u,v,data in M.edges(data=True):
        w = data['weight'] if 'weight' in data else 1.0
        if G.has_edge(u,v):
            G[u][v]['weight'] += w
        else:
            G.add_edge(u, v, weight=w)
    return G

def ConsolidateBalanced(thresholdArg, diseaseName):
    edgeListBigram = GetListOfEdges("bigram", thresholdArg, diseaseName)
    edgeListTrigram = GetListOfEdges("trigram", thresholdArg, diseaseName)
    edgeListFourgram = GetListOfEdges("fourgram", thresholdArg, diseaseName)
    edgeListFivegram = GetListOfEdges("fivegram", thresholdArg, diseaseName)
    
    globalEdgeList = []
    globalEdgeList.extend(edgeListBigram)
    globalEdgeList.extend(edgeListTrigram)
    globalEdgeList.extend(edgeListFourgram)
    globalEdgeList.extend(edgeListFivegram)
    
    return globalEdgeList

def ConsolidateImbalanced(thresholdBigram, thresholdTrigram, thresholdFourgram,
                          thresholdFivegram, diseaseName):
    edgeListBigram = GetListOfEdges("bigram", thresholdBigram, diseaseName)
    edgeListTrigram = GetListOfEdges("trigram", thresholdTrigram, diseaseName)
    edgeListFourgram = GetListOfEdges("fourgram", thresholdFourgram, diseaseName)
    edgeListFivegram = GetListOfEdges("fivegram", thresholdFivegram, diseaseName)
    
    globalEdgeList = []
    globalEdgeList.extend(edgeListBigram)
    globalEdgeList.extend(edgeListTrigram)
    globalEdgeList.extend(edgeListFourgram)
    globalEdgeList.extend(edgeListFivegram)
    
    return globalEdgeList

def ConsolidatedGraph(diseaseFolderName):
    for thresholdValue in THRESHOLD_VALUES:
        edgesBalanced = ConsolidateBalanced(thresholdValue, diseaseFolderName)
        counterEdgesBalanced = Counter(edgesBalanced)
        edgeCountListBalanced = list(counterEdgesBalanced.items())
        formedWeightedListBalanced = [(s, t, w) for ((s, t), w) in edgeCountListBalanced]
        
        
        G = nx.Graph()
        G.add_weighted_edges_from(formedWeightedListBalanced) # add_edges_from(edgesBalanced)
        DG = nx.DiGraph()
        DG.add_weighted_edges_from(formedWeightedListBalanced) #add_edges_from(edgesBalanced)
        
        nx.write_graphml_lxml(G, "graphML_files/" + diseaseFolderName + "/" +
                              "consolidated_graphs/balanced_threshold/" + "Consolidated_threshold_" +
                              str(thresholdValue) + "_balanced_undirected.graphml")
        
        nx.write_graphml_lxml(DG, "graphML_files/" + diseaseFolderName + "/" +
                              "consolidated_graphs/balanced_threshold/" + "Consolidated_threshold_" + 
                              str(thresholdValue) + "_balanced_directed.graphml")
    
        
    edgesImbalanced = ConsolidateImbalanced(THRESHOLD_VALUES[0], THRESHOLD_VALUES[1], 
                                  THRESHOLD_VALUES[2], THRESHOLD_VALUES[3], diseaseFolderName)
    counterEdgesImbalanced = Counter(edgesImbalanced)
    edgeCountListImbalanced = list(counterEdgesImbalanced.items())
    formedWeightedListImbalanced = [(s, t, w) for ((s, t), w) in edgeCountListImbalanced]
    
    G = nx.Graph()
    G.add_weighted_edges_from(formedWeightedListImbalanced)
    DG = nx.DiGraph()
    DG.add_weighted_edges_from(formedWeightedListImbalanced)
    nx.write_graphml_lxml(G, "graphML_files/" + diseaseFolderName + "/" +
                          "consolidated_graphs/imbalanced_threshold/" + "Consolidated_" + 
                          str(THRESHOLD_VALUES[0]) + "_to_" + str(THRESHOLD_VALUES[3]) + 
                            "_imbalanced_undirected.graphml")
    nx.write_graphml_lxml(DG, "graphML_files/" + diseaseFolderName + "/" +
                          "consolidated_graphs/imbalanced_threshold/" + "Consolidated_" + str(THRESHOLD_VALUES[0]) +
                          "_to_" + str(THRESHOLD_VALUES[3]) + "_imbalanced_directed.graphml")
    return

def CreateGraphFiles(finalEdgeList, diseaseFolderName, thresholdArg, nGramCombinations):
    G = nx.MultiGraph()
    G.add_edges_from(finalEdgeList)
    DG = nx.MultiDiGraph()
    DG.add_edges_from(finalEdgeList)
    nx.write_graphml_lxml(G, "graphML_files/" + diseaseFolderName + "/" +
                          "cumulative_graphs/balanced_threshold/" + "Cumulative_" + 
                          nGramCombinations + "threshold_" + str(thresholdArg) + 
                          "_balanced_undirected.graphml")
    nx.write_graphml_lxml(DG, "graphML_files/" + diseaseFolderName + "/" +
                          "cumulative_graphs/balanced_threshold/" + "Cumulative_" + 
                          nGramCombinations + "threshold_" + str(thresholdArg) + 
                          "_balanced_directed.graphml")    
    return

def CumulativeBalanced(thresholdArg, diseaseFolderName):
    globalEdgeList = []
    
    for ngramType in NGRAM_LIST:
        globalEdgeList.append(GetListOfEdges(ngramType, thresholdArg, diseaseFolderName))
        
    for upperBoundary in range(len(NGRAM_LIST)):
        nGramCombinations = ""
        finalEdgeList = []
        for nGramIndex in range(0, upperBoundary + 1):
            finalEdgeList.extend(globalEdgeList[nGramIndex])
            nGramCombinations += NGRAM_LIST[nGramIndex] + "_"
        
        counterEdgesBalanced = Counter(finalEdgeList)
        edgeCountListBalanced = list(counterEdgesBalanced.items())
        formedWeightedListBalanced = [(s, t, w) for ((s, t), w) in edgeCountListBalanced]

        G = nx.Graph()
        G.add_weighted_edges_from(formedWeightedListBalanced)
        DG = nx.DiGraph()
        DG.add_weighted_edges_from(formedWeightedListBalanced)
        nx.write_graphml_lxml(G, "graphML_files/" + diseaseFolderName + "/" +
                              "cumulative_graphs/balanced_threshold/" + "Cumulative_" + 
                              nGramCombinations + "threshold_" + str(thresholdArg) + 
                              "_balanced_undirected.graphml")
        nx.write_graphml_lxml(DG, "graphML_files/" + diseaseFolderName + "/" +
                              "cumulative_graphs/balanced_threshold/" + "Cumulative_" + 
                              nGramCombinations + "threshold_" + str(thresholdArg) + 
                              "_balanced_directed.graphml")    
    return

def CumulativeImbalanced(diseaseFolderName):
    globalEdgeList = []  
    
    for indx, ngramType in enumerate(NGRAM_LIST):
        globalEdgeList.append(GetListOfEdges(ngramType, THRESHOLD_VALUES[indx], diseaseFolderName))
    
    
    for upperBoundary in range(len(NGRAM_LIST)):
        nGramCombinations = ""
        finalEdgeList = []
        for nGramIndex in range(0, upperBoundary + 1):
            finalEdgeList.extend(globalEdgeList[nGramIndex])
            nGramCombinations += NGRAM_LIST[nGramIndex] + "_"
    
        counterEdgesImbalanced = Counter(finalEdgeList)
        edgeCountListImbalanced = list(counterEdgesImbalanced.items())
        formedWeightedListImbalanced = [(s, t, w) for ((s, t), w) in edgeCountListImbalanced]
            
        G = nx.Graph()
        G.add_weighted_edges_from(formedWeightedListImbalanced)
        DG = nx.DiGraph()
        DG.add_weighted_edges_from(formedWeightedListImbalanced)
        nx.write_graphml_lxml(G, "graphML_files/" + diseaseFolderName + "/" +
                              "cumulative_graphs/imbalanced_threshold/" + "Cumulative_" + 
                              nGramCombinations + "imbalanced_undirected.graphml")
        nx.write_graphml_lxml(DG, "graphML_files/" + diseaseFolderName + "/" +
                              "cumulative_graphs/imbalanced_threshold/" + "Cumulative_" +
                              nGramCombinations + "imbalanced_directed.graphml")
    return

def CumulativeGraph(diseaseFolderName):
    for thresholdValue in THRESHOLD_VALUES:
        CumulativeBalanced(thresholdValue, diseaseFolderName)
        
    CumulativeImbalanced(diseaseFolderName)
    return

def IndividualNgramGraphs(diseaseFolderName):
    for nGramType in NGRAM_LIST:
        for thresholdValue in THRESHOLD_VALUES:
            edges = GetListOfEdges(nGramType, thresholdValue, diseaseFolderName)
            
            counterEdgesIndividual = Counter(edges)
            edgeCountListIndividual = list(counterEdgesIndividual.items())
            formedWeightedListIndividual = [(s, t, w) for ((s, t), w) in edgeCountListIndividual]
            
            G = nx.Graph()
            G.add_weighted_edges_from(formedWeightedListIndividual)
            DG = nx.DiGraph()
            DG.add_weighted_edges_from(formedWeightedListIndividual)
            
            nx.write_graphml_lxml(G, "graphML_files/" + diseaseFolderName + "/" +
                                  "individual_graphs/" + nGramType + "/" + "Threshold_" +
                                  str(thresholdValue) + "_undirected.graphml")
            nx.write_graphml_lxml(DG, "graphML_files/" + diseaseFolderName + "/" +
                                  "individual_graphs/" + nGramType + "/" + "Threshold_" + 
                                  str(thresholdValue) + "_directed.graphml")
    return

def LoadGraphObject(fileNameArg):
    G = nx.read_graphml(fileNameArg)
        
    return G

def NormalizeEdgeWeightByGlobalMaxValue(fileName):
    G =  LoadGraphObject(fileName)
    
    edgesList = [((node1,node2,data['weight'])) for (node1,node2,data) in G.edges(data=True)]
    maxEdgeWeight = max(edgesList, key=itemgetter(2))[2]
    
    for s in G.nodes:
        #print()
        for keyItemDestination, WeightValueDict in G.degree._nodes[s].items():
            recentWeight = WeightValueDict['weight']
            updatedEdge = recentWeight/maxEdgeWeight
            G.degree._nodes[s][keyItemDestination]['weight'] = updatedEdge
            #print(updatedEdge)
    
    return G

def NormalizeEdgeWeightByLocalMaxValue(fileName):
    G =  LoadGraphObject(fileName)
    G.edges(data=True)
    edges = [(node1, node2, {'isVisited': False}) for (node1, node2, data) in G.edges(data=True)]
    edgesList = [((node1, node2, data['weight'], data['isVisite'])) for (node1, node2, data) in G.edges(data=True)]
    
    for s in G.nodes:
        #print()
        localEdgeWeights =[valDict['weight'] for destNode, valDict in G.degree._nodes[s].items()]
        maxLocalEdgeWeight = max(localEdgeWeights) if  len(localEdgeWeights) > 0 else 1 
        for keyItemDestination, WeightValueDict in G.degree._nodes[s].items():
            recentWeight = WeightValueDict['weight']
            updatedEdge = recentWeight/maxLocalEdgeWeight
            G.degree._nodes[s][keyItemDestination]['weight'] = updatedEdge
            #print(updatedEdge)
    
    return G

def path_leaf(path):
    head, tail = ntpath.split(path)
    return tail or ntpath.basename(head)

def CreateEdgeNormalizedGraphs(diseaseName, subStructure, balanceDetails):
    fileNames = glob.glob(DATA_DIR + "" + 
                          "graphML_files/" + diseaseName + "/" + subStructure + "/" +
                          balanceDetails + "/*.graphml")
    
    for graphFileFullPathName in fileNames:
        fileName = path_leaf(graphFileFullPathName)
        G_GlobalMaxNormalized = NormalizeEdgeWeightByGlobalMaxValue(graphFileFullPathName)
        nx.write_graphml_lxml(G_GlobalMaxNormalized, DATA_DIR + "graphML_files/" + diseaseName + 
                              "/" + subStructure + "/" + balanceDetails + "/GlobalMaxNormalized/" +
                              "Global_Normalized_" + fileName)
        
        #G_LocalMaxNormalized = NormalizeEdgeWeightByLocalMaxValue(graphFileFullPathName)
        #nx.write_graphml_lxml(G_LocalMaxNormalized, DATA_DIR + "graphML_files/" + diseaseName + 
        #                      "/" + subStructure + "/" + balanceDetails + "/LocalMaxNormalized/" +
        #                      "Local_Normalized_" + fileName)
    return

def GraphSimRankSimilarity(G):
    return nx.simrank_similarity(G)


def GraphAlgorithmExecution(diseaseName, subStructure, balanceDetails):
    fileNames = glob.glob(DATA_DIR + "" + 
                          "graphML_files/" + diseaseName + "/" + subStructure + "/" +
                          balanceDetails + "/*.graphml")
    
    for graphFileFullPathName in fileNames:
        fileName = path_leaf(graphFileFullPathName)
        
        graphObject = LoadGraphObject(graphFileFullPathName)
        
        simRankSimilarityDict = GraphSimRankSimilarity(graphObject)
        SaveDictObj(simRankSimilarityDict, diseaseName + "/" + subStructure +
                    "/" + balanceDetails + "/SimRank_similarity_" + 
                    fileName.split('.')[0])
        print("DONE\t" + fileName)
    return

def SaveDictObj(dictObj, fileName):
    basePathOutput = DATA_DIR + ""
    fp = gzip.open(basePathOutput + 'node2vec_models/' + fileName + '_gzip_pkl','wb')
    pickle.dump(dictObj,fp)
    fp.close()  

def LoadDictObj(fileName):
    basePathOutput = DATA_DIR + ""
    fp = gzip.open(basePathOutput + fileName,'rb')
    loadedObj = pickle.load(fp)
    fp.close()
    return loadedObj


def GenerateKMostSimilarNodes(diseaseName, subStructure, balanceDetails, keyword, k):
    #SimRank_similarity_Consolidated_threshold_50_balanced_directed_gzip_pkl
    
    directoryPath = (DATA_DIR + "" + 
    "similarity_objects/" + diseaseName + "/" + subStructure + "/" + 
    balanceDetails)
                          
    #fileNames = glob.glob(directoryPath)
    
    #l = listdir(directoryPath)
    #filesNew = list(filter(os.path.isfile, os.listdir( directoryPath ) ))
    #li=[x.split('.')[0] for x in l if not os.path.isfile(x)]
    #files = [f for f in os.listdir(directoryPath) if os.path.isfile(f)]
    
    loadedObj = LoadDictObj("similarity_objects/" + diseaseName + "/" +
                            subStructure + "/" + balanceDetails + "/" + 
                            "SimRank_similarity_Consolidated_threshold_250_balanced_undirected_gzip_pkl")
    words = loadedObj.keys()
    
    for word in words:
        similarWordsWithScores = loadedObj[word]
        sortedByScore = dict(sorted(similarWordsWithScores.items(), 
                                    reverse=True, key=lambda item: item[1]))
        selectedKElements = dict(list(sortedByScore.items())[0: k])
        
        
    
    print(loadedObj)
    
    sys.exit()
    
    files_no_ext = [f for f in listdir(directoryPath) if not os.path.isfile(f) and not os.path.isdir(f)]
    
    for similarityObjName in files_no_ext:
        loadedDict = LoadDictObj("similarity_objects/" + diseaseName + "/" + 
                                 subStructure + "/" + balanceDetails + "/" +
                                 similarityObjName)
        print(loadedDict)
    
    return

# Util Functions
def clean_text(text):
    text = text.lower() # lowercase text
    text = REPLACE_BY_SPACE_RE.sub(' ', text) # replace REPLACE_BY_SPACE_RE symbols by space in text. substitute the matched string in REPLACE_BY_SPACE_RE with space.
    text = BAD_SYMBOLS_RE.sub('', text) # remove symbols which are in BAD_SYMBOLS_RE from text. substitute the matched string in BAD_SYMBOLS_RE with nothing. 
    #text = text.replace('x', '')
#    text = re.sub(r'\W+', '', text)
    text = ' '.join(word for word in text.split() if word not in STOPWORDS) # remove stopwors from text
    return text

def get_sentences(text):
    sent_text = nltk.sent_tokenize(text)    
    #sent_text = [sent[:-1] for sent in sent_text if sent[-1:] == '.']
    return sent_text

def get_lemmatized_sentences(text):
    wordnetLemmatizer = WordNetLemmatizer()
    lemmas = []
    
    tokens = text.split()
    for word, tag in pos_tag(tokens):
        wntag = tag[0].lower()
        wntag = wntag if wntag in ['a', 'r', 'n', 'v'] else None
        if not wntag:
            lemma = word
        else:
            lemma = wordnetLemmatizer.lemmatize(word, wntag)
        
        lemmas.append(lemma)
    return " ".join(lemmas)

def Word2VecGeneration(diseaseName, documents, windowSize ):
    #"n-gram_objects/bladder_cancer/fivegram_gzip_pkl"
    
    
    w2v_modelSkipGram = Word2Vec(documents, min_count=2, sg=1, window=windowSize, workers = 6,
                         compute_loss=(True), iter=10)
    
    w2v_modelCBow = Word2Vec(documents, min_count=2, sg=0, window=windowSize, workers = 6,
                             compute_loss=(True), iter=10)
    
    w2v_modelSkipGram.save("w2v_models/" + diseaseName + "/w2v_sg_window-" + str(windowSize) + ".model")
    w2v_modelCBow.save("w2v_models/" + diseaseName + "/w2v_cbow_window-" + str(windowSize) + ".model")
    print("w2v models are created!")
    
    return

def GetTestWordsByNGrams():
    nGramType = "unigram"
    diseaseNameArg = "bladder_cancer" # bladder_cancer leukemia
    nGramList = LoadNgramList(nGramType, diseaseNameArg) 
    
    counter = collections.Counter(nGramList)
    
    print()
    return

def GetSimilarWordsBySimRank():
     # bladder_cancer leukemia
    diseaseName = "bladder_cancer"
    # consolidated_graphs, cumulative_graphs, individual_graphs
    subStructure = "consolidated_graphs"
    # balanced_threshold, imbalanced_threshold, bigram, trigram, fourgram, fivegram
    balanceDetails = "balanced_threshold"
    
    keyword = "Consolidated"
    GenerateKMostSimilarNodes(diseaseName, subStructure, balanceDetails, keyword, 5)
    sys.exit()
    
    return

def GetSimilarWordsByWord2Vec():
    diseaseType = "Leukemia"
    sgModel = Word2Vec.load("w2v_models/" + diseaseType + "/w2v_sg_window-5.model")
    cbowModel = Word2Vec.load("w2v_models/" + diseaseType + "/w2v_cbow_window-5.model")
    
    sims = sgModel.wv.most_similar('computer', topn=10)
    return

def GenerateNode2VecSimilarities(graphItem, diseaseName, windowSize, subStructure, balanceDetails, threshold, direction, nGramType):
    
    fileName = (DATA_DIR + "node2vec_models/")
    
    node2vec = Node2Vec(graphItem, dimensions=100, workers=6)

    model = node2vec.fit(min_count=2, window=windowSize, workers = 6,
                         compute_loss=(True), iter=10)
    
    
    if diseaseName == "leukemia":
        keywords = ["disease", "cancer", "leukemia", "patient", "blood"]
    else:
        keywords = ["disease", "cancer", "bladder", "patient", "tumour"]
    
    f = open('results/node2vec_results/custom/' + diseaseName + "/" +
                 subStructure + "/" + balanceDetails + "/" + subStructure.capitalize()  +
                  "_" + balanceDetails + "_threshold_" + str(threshold) + "_" + direction + "_windowSize_" + 
                  str(windowSize) + ".txt", "a")
    
    for term in keywords:
        if term in model.wv:
            similarities = model.most_similar(term, topn=10)   
        #print(similarities)
        
            f.write(term + "\t" +  "\t".join([trm + ", " + str(score) for trm, score in similarities]) + "\n")
    
    SaveDictObj(model, diseaseName + "/" +subStructure + "/" + balanceDetails +
                "/" +  subStructure.capitalize() + "_" + balanceDetails + "_threshold_" +
                str(threshold) + "_" + direction + "_windowSize_" + str(windowSize) +"_Node2Vec_model")
    
    print(diseaseName + "/" +subStructure + "/" + balanceDetails + "/" + 
          subStructure.capitalize() + "_" + balanceDetails + "_threshold_" +
          str(threshold) + "_" + direction + "_windowSize_" + str(windowSize) + " is DONE\n")
    
    return
    
    
if __name__ == '__main__':
    # CONSTANT PARAMETERS
    #BladderCancer, Leukemia, for word2vec
    diseaseType = "Leukemia"
     # bladder_cancer leukemia
    diseaseName = "bladder_cancer"
    # consolidated_graphs, cumulative_graphs, individual_graphs
    subStructure = "individual_graphs"
    # balanced_threshold, imbalanced_threshold, bigram, trigram, fourgram, fivegram
    balanceDetails = "fivegram"
    
    #GetTestWordsByNGrams()
    
    #GetSimilarWordsBySimRank()
    
    directions = ["directed", "undirected"]
    thresholds = [50, 100, 250, 500]
    nGramTypes = ["bigram"] #, "bigram_trigram", "bigram_trigram_fourgram", "bigram_trigram_fourgram_fivegram"]
    
    for thrsld in thresholds:
        for direction in directions:
            for nGramItem in nGramTypes:
                fileName = (DATA_DIR + "graphML_files/" + 
                    diseaseName + "/" + subStructure + "/" + balanceDetails + "/")
                fileName = (fileName + "Threshold_" + str(thrsld) + "_" + direction + 
                            ".graphml")
                #fileName = (fileName + subStructure.split('_')[0].capitalize() + 
                #"_" + balanceDetails.split('_')[0] + "_" + 
                #direction + ".graphml")
                graphObj = LoadGraphObject(fileName)
                # [2, 3, 4, 5, 10]
                for windowSize in tqdm([2, 3, 4, 5, 10]):
                    GenerateNode2VecSimilarities(graphObj, diseaseName, windowSize, 
                                                 subStructure.split('_')[0], 
                                                 balanceDetails.split('_')[0], 
                                                 thrsld, direction, nGramItem)
            
            
    
    
    
    
    print("ALL DONE")  
    sys.exit()

    # Word2Vec Generation Part
    #BladderCancer, Leukemia diseaseType = "Leukemia"
    tokensDf = LoadTokensDF_Pickle(diseaseType)
    ids = ReadAFile("Available_abstract_single_class_PUBMEDIDs_" + diseaseType 
                    + "_ENGLISH_only.txt")
    print("Files are loaded...")
    documents = []
    
    for pubMdId in tqdm(ids):
        query = 'pubmedId == '
        dfPiece = tokensDf.query(query + pubMdId)
        text = dfPiece["abstract"].values[0]
        sentences = get_sentences(text)
        tempSentences = []

        for sentence in sentences: #lemmatizedSentences:
            cleanText = clean_text(sentence)
            finalSentence = get_lemmatized_sentences(cleanText)
            tempSentences.extend(finalSentence.split(' '))
        
        documents.append(tempSentences)
        
    Word2VecGeneration(diseaseType, documents, 2)
    Word2VecGeneration(diseaseType, documents, 3)
    Word2VecGeneration(diseaseType, documents, 4)
    Word2VecGeneration(diseaseType, documents, 10)

    print("ALL DONE")
    
    sys.exit()
    
   
    #SimRank Similarity generation
    GraphAlgorithmExecution(diseaseName, subStructure, balanceDetails)
    
    print("DONE")
    sys.exit()
    
    # Weighted Graph generation 
    CreateEdgeNormalizedGraphs(diseaseName, subStructure, balanceDetails)
    print("DONE")
    sys.exit()
    
    
    
   
    G = LoadGraphObject("fileName")
    
    lis=[(101, 153, 999), (255, 827, 990), (361, 961, 1000)]
    r = max(lis,key=itemgetter(2))[2]
    print(r)
    
    
    edgesList = [((node1,node2,data['weight'])) for (node1,node2,data) in G.edges(data=True)]
    mx = max(edgesList, key=itemgetter(2))[2]
    
    for (node1,node2,data) in G.edges(data=True):
        print(G.degree[node1])
        print(G.degree[node2])
        print(data['weight'])
        
        
    

    
    sys.exit()
    start = timer()
    print("Started... at " + str(start))
    ConsolidatedGraph("leukemia") #bladder_cancer leukemia
    CumulativeGraph("leukemia")
    IndividualNgramGraphs("leukemia")
    end = timer()
    print("DONE at " + str(end) + " , duration " + str(timedelta(seconds=end-start)))