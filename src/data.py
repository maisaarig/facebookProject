from pathlib import Path
import networkx as nx


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "fb100_gml"
ATTRIBUTES = ["student_fac", "gender", "major_index", "second_major", "dorm", "year", "high_school",]

def list_networks(data_dir=DATA_DIR):
    return sorted(p.stem for p in Path(data_dir).glob("*.gml"))

def load_network(name, data_dir=DATA_DIR):
    path = Path(data_dir) / f"{name}.gml"
    nodes = {}
    edges = []
    mode = None
    current = {}
    source = target = None 

    with open(path, encoding="utf-8") as f:
        for line in f: 
            s = line.strip()
            if s== "node [":
                mode, current = "node", {}
            elif s == "edge [":
                mode, source, target = "edge", None, None
            elif s == "]":
                if mode == "node":
                    nodes[current.pop("id")] = current
                elif mode == "edge":
                    edges.append((source,target))
                mode = None
            elif mode == "node":
                key, value = s.split(None,1)
                if key != "label":
                    current[key]= int(value)
            elif mode == "edge":
                key,value = s.split(None,1)
                if key == "source":
                    source = int(value)
                elif key == "target":
                    target = int(value)


    G = nx.Graph(name=name)
    G.add_nodes_from(nodes.items())
    G.add_edges_from(edges)
    G.remove_edges_from(nx.selfloop_edges(G))

    return G 
            