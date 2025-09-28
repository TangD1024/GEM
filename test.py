import pickle

with open("/env/Projects/tqd/GEM/eval/graph_0.pkl", 'rb') as f:
    G = pickle.load(f)

print(len(list(G.nodes())))