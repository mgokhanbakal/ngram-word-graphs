import sys
from gensim.models import Word2Vec
import gzip
import pickle
from os import listdir
import os
import glob
import random
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths (originally absolute paths on the authors' machine).
# DATA_DIR   : folder that contains n-gram_objects/, graphML_files/, node2vec_models/, ...
# CORPUS_DIR : folder with the preprocessed corpus pickles and the PMID lists
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("NGRAM_GRAPH_DATA_DIR", "./")
CORPUS_DIR = os.environ.get("NGRAM_GRAPH_CORPUS_DIR", "./corpus/")

def ReadAFile(fileName):
    basePath = "test_sets/"
    f = open(basePath + fileName,'r')
    lines = [x.rstrip() for x in f.readlines()]
    return lines




def LoadDictObj(fileName):
    basePathOutput = DATA_DIR + ""
    fp = gzip.open(basePathOutput + fileName,'rb')
    loadedObj = pickle.load(fp)
    fp.close()
    return loadedObj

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

def GetSimilarWordsByWord2Vec(diseaseType):
    if diseaseType == "leukemia":
        keywords = ["disease", "cancer", "leukemia", "patient", "blood"]
    else:
        keywords = ["disease", "cancer", "bladder", "patient", "tumour"]
               #["disease", "cancer", "leukemia", "patient", "blood"]
               #["disease", "cancer", "bladder", "patient", "tumour"] for bladder
               
    for windowSize in tqdm([2, 3, 4, 5, 10]):
        sgModel = Word2Vec.load("w2v_models/" + diseaseType + "/w2v_sg_window-" 
                                + str(windowSize) + ".model")
        cbowModel = Word2Vec.load("w2v_models/" + diseaseType + "/w2v_cbow_window-" 
                              + str(windowSize) +".model")
    
    
        fSg = open("results/word2vec_results/custom/" + diseaseType + "/skip_gram/" +
                 "SkipGram_windowSize_" + str(windowSize) + ".txt", "a")
        
        for term in keywords:
            if term in sgModel.wv:
                similaritiesSG = sgModel.wv.most_similar(term, topn=10)   
                
                fSg.write(term + "\t" +  "\t".join([trm + ", " + str(score) for trm, score in similaritiesSG]) + "\n")
             
        fCbow = open("results/word2vec_results/custom/" + diseaseType + "/cbow/" +
                 "Cbow_windowSize_" + str(windowSize) + ".txt", "a")    
        
        for term in keywords:
            if term in cbowModel.wv:
                similaritiesCBOW = cbowModel.wv.most_similar(term, topn=10)    
            
                fCbow.write(term + "\t" +  "\t".join([trm + ", " + str(score) for trm, score in similaritiesCBOW]) + "\n")
        
    return


def GenerateKMostSimilarNodes(diseaseName, subStructure, balanceDetails, 
                              keywords, k, testType, instanceCount):
    #SimRank_similarity_Consolidated_threshold_50_balanced_directed_gzip_pkl

    directoryPath = ("similarity_objects/" + diseaseName + "/" + subStructure 
                     + "/" + balanceDetails)

    files_no_ext = [f for f in listdir(directoryPath) if not os.path.isfile(f) and not os.path.isdir(f)]
    
    for fileName in files_no_ext:
        resultsDict = {}
        loadedObj = LoadDictObj("similarity_objects/" + diseaseName + "/" +
                                subStructure + "/" + balanceDetails + "/" + 
                                fileName)
        
        for term in keywords:
            if not term in loadedObj:
                print(term)
            else:
                similarWordsWithScores = loadedObj[term]
                sortedByScore = dict(sorted(similarWordsWithScores.items(), 
                                        reverse=True, key=lambda item: item[1]))
                selectedKElements = list(sortedByScore.items())[1: k+1]
                
                resultsDict[term] = selectedKElements
            
        SaveDictObj(resultsDict, "simrank_results", testType, instanceCount, diseaseName, 
                     subStructure, fileName, k)
        
        # words = loadedObj.keys()
        
       # sys.exit()
    return 

def GenerateSimilarNodes(diseaseName, subStructure, balanceDetails):
    #SimRank_similarity_Consolidated_threshold_50_balanced_directed_gzip_pkl
    
    #print("here")
    directoryPath = ("similarity_objects/" + diseaseName + "/" + subStructure 
                     + "/" + balanceDetails + "/")
    
    nGramTypes = [1]#["bigram", "bigram_trigram", "bigram_trigram_fourgram",
                 # "bigram_trigram_fourgram_fivegram"]
    
    thresholds = [500, 250, 100, 50]
    k = 10
    directions = ["directed", "undirected"]
    #thresholdItemCountDict = {50:2653, 100:1507, 250:682, 500:320}
    keywords = ["disease", "cancer", "leukemia", "patient", "blood"]
               #["disease", "cancer", "leukemia", "patient", "blood"]
               #["disease", "cancer", "bladder", "patient", "tumour"] for bladder
    for threshold in thresholds:
        for nGramgroup in nGramTypes:
            for direction in directions:
                
                loadedObj = LoadDictObj(directoryPath + "SimRank_similarity_Threshold_" + 
                                        str(threshold) + "_" + direction + "_gzip_pkl")
                #(directoryPath + "SimRank_similarity_Consolidated_" + 
                #                        "threshold_" + str(threshold) + 
                #                      "_balanced_" + direction + "_gzip_pkl")
                
                x = loadedObj["cell"]
            
                resultsDict = {}
                
                f = open('results/simrank_results/custom/' + diseaseName +
                                 "/" + subStructure + "/" + balanceDetails  + "/" +
                                      "individual_graphs_Threshold_" + str(threshold) 
                                    + "_" + direction + ".txt", "a")
                #'results/simrank_results/custom/' + diseaseName +
                #                 "/" + subStructure + "/" + balanceDetails.split("_")[0]  + "/" +
                #                    "consolidated_threshold_" + str(threshold) + "_balanced_" + direction + ".txt", "a")
    
                for term in keywords:
                    if not term in loadedObj:
                        print(term)
                    else:
                        similarWordsWithScores = loadedObj[term]
                        sortedByScore = dict(sorted(similarWordsWithScores.items(), 
                                                reverse=True, key=lambda item: item[1]))
                        selectedKElements = list(sortedByScore.items())[1: k+1]
                        
                        resultsDict[term] = selectedKElements
                        
                        
                        f.write(term + "\t" +  "\t".join([trm + ", " + str(score) for trm, score in selectedKElements]) + "\n")
                        
                
                SaveDictObj(resultsDict, "simrank_results", "custom", diseaseName, 
                          subStructure, balanceDetails, "individual_graphs_Threshold_" + str(threshold) 
                                    + "_" + direction  + "-top_" + str(k))
                          
                            #resultsDict, "simrank_results", "custom", diseaseName, 
                          #subStructure, balanceDetails.split("_")[0], "consolidated_threshold_" + 
                          #str(threshold) + "_balanced_" + direction + "-top_" + str(k))

    
    print()
    return

def WriteDictObj(dictObj, methodName, testSetType, diseaseName, 
                subStructure, balancedType, fileName):
    with open('results/' + methodName + "/" + testSetType + "/" + diseaseName +
                   "/" + subStructure + "/" + balancedType + "/" + fileName +
                   '_similar_results_gzip_pkl', 'wb') as f:
        print(dictObj, file=f)
    
    

def SaveDictObj(dictObj, methodName, testSetType, diseaseName, 
                subStructure, balancedType, fileName):
    fp = gzip.open('results/' + methodName + "/" + testSetType + "/" + diseaseName +
                   "/" + subStructure + "/" + balancedType + "/" + fileName +
                   '_similar_results_gzip_pkl','wb')
    pickle.dump(dictObj,fp)
    fp.close() 
    
def CheckSimilarWordResults():
    #/results/simrank_results/random_terms/bladder_cancer/cumulative_graphs
    file = "random-10_terms_SimRank_similarity_Cumulative_bigram_threshold_500_balanced_undirected_gzip_pkl_top-10_similar_results_gzip_pkl"
    filePath = ("results/simrank_results/random_terms/bladder_cancer/cumulative_graphs/" + file)
    similarObj = LoadDictObj(filePath)
    
    print()
    return

if __name__ == '__main__':
    
    #CheckSimilarWordResults()
   
    
    
    # CONSTANT PARAMETERS
    #BladderCancer, Leukemia, for word2vec
    diseaseType = "leukemia"
     # bladder_cancer leukemia
    diseaseName = "bladder_cancer"
    # consolidated_graphs, cumulative_graphs, individual_graphs
    subStructure = "individual_graphs"
    # balanced_threshold, imbalanced_threshold, bigram, trigram, fourgram, fivegram
    balanceDetails = "bigram"
    
    GetSimilarWordsByWord2Vec(diseaseName)
    #GenerateSimilarNodes(diseaseName, subStructure, balanceDetails)
    sys.exit()
    
    termSelectionTypes = ["top", "random"]
    termCounts = [10, 20, 30, 40, 50]
    top_k = 10
    
    for selectionType in termSelectionTypes:
        for termCount in termCounts:
            terms = ReadAFile(selectionType + "_terms/" + 
                              selectionType + "-" + str(termCount) + ".txt")
            GenerateKMostSimilarNodes(diseaseName, subStructure, balanceDetails,
                                      terms, top_k, selectionType, termCount)
            print()
            
    print("ALL DONE!")