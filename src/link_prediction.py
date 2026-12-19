from abc import ABC, abstractmethod
import math
import numpy as np

class LinkPrediction(ABC):
    def __init__(self, graph):
        self.graph = graph
        self.N = len(graph)

    def neighbors(self,v):
        neighbors_list= self.graph.neighbors(v)
        return list(neighbors_list)

    @abstractmethod
    def fit(self):
        raise NotImplementedError("Fit must be implmnted")

    def candidate_pairs(self):
        self.nbrs = {v: set(self.neighbors(v)) for v in self.graph}
        for u in self.graph:
            seen = set()
            for w in self.nbrs[u]:
                for v in self.nbrs[w]:
                    if v>u and v not in self.nbrs[u] and v not in seen:
                        yield (u,v)
                        seen.add(v)

    def predict(self,k, seed=None):
        pairs = list(self.scores)
        values= np.array([self.scores[p] for p in pairs])
        rng= np.random.default_rng(seed)
        order = np.lexsort((rng.random(len(pairs)), -values))
        return [pairs[i] for i in order[:k]]

class CommonNeighbors(LinkPrediction):

    def __init__(self, graph):
        super(CommonNeighbors, self).__init__(graph)

    def fit(self):
        self.scores = {}
        for u,v in self.candidate_pairs():
            self.scores[(u,v)] = len(self.nbrs[u] & self.nbrs[v])
        return self 

class Jaccard(LinkPrediction):
    def __init__(self, graph):
        super(Jaccard, self).__init__(graph)

    def fit(self):
        self.scores = {}
        for u,v in self.candidate_pairs():
            common = len(self.nbrs[u] & self.nbrs[v])
            union = len(self.nbrs[u] | self.nbrs[v])
            self.scores[(u,v)] = common / union
        return self

class AdamicAdar(LinkPrediction):
    def __init__(self, graph):
        super(AdamicAdar, self).__init__(graph)

    def fit(self):
        self.scores = {}
        for u,v in self.candidate_pairs():
            common = self.nbrs[u] & self.nbrs[v]
            self.scores[(u,v)] = sum(1 / math.log(len(self.nbrs[w])) for w in common)
        return self
        
