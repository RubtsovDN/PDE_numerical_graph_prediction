"""Согласованные с операторным словарём формулы и вычислительный DAG."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from lab4_models import TERM_IDS, TERM_LABELS

def build_computation_graph(mask,theta=None):
    G=nx.DiGraph()
    def node(key,label,kind,parents=()):
        if key not in G:
            G.add_node(key,label=label,kind=kind)
            G.add_edges_from((p,key) for p in parents)
        return key
    u=node('u','u','input'); v=node('v','v','input')
    U=node('U','U=(u,v)','pack',(u,v))
    total=node('sum','Σ','sum')
    for k in np.flatnonzero(mask):
        if k==0:
            div=node('div','div U','operator',(U,))
            branch=node('L','∇ div U','operator',(div,))
        elif k==1:
            curl=node('curl','curl U','operator',(U,))
            branch=node('T','−rot curl U','operator',(curl,))
        elif k==2:
            direction=node('e','e=(1,1)/√2','constant')
            branch=node('A','−(e·∇)U','operator',(U,direction))
        elif k in (3,6):
            energy=node('norm2','u²+v²','operator',(U,))
            branch=node('G','−∇(norm²/2)','operator',(energy,)) if k==3 else node(
                'C','−norm² U','operator',(energy,U))
        elif k in (4,7):
            rotation=node('Q','JU=(−v,u)','operator',(U,))
            if k==4:
                curl=node('curl','curl U','operator',(U,))
                branch=node('V','−ω JU','operator',(curl,rotation))
            else:
                branch=rotation
        else:
            branch=U
        value=f"θ{TERM_LABELS[k]}" if theta is None else f"θ{TERM_LABELS[k]}={theta[k]:.3g}"
        coefficient=node('theta_'+str(k),value,'parameter')
        product=node('product_'+str(k),'×','multiply',(branch,coefficient))
        G.add_edge(product,total)
    if not np.any(mask):
        zero=node('zero','0','constant'); G.add_edge(zero,total)
    node('output','∂t U=(∂t u,∂t v)','output',(total,))
    return G

def build_dependency_graph(mask):
    G=nx.DiGraph()
    G.add_nodes_from(['u(t)','v(t)','∂t u','∂t v'])
    # Каноническая структура, не каузальное доказательство.
    for k in np.flatnonzero(mask):
        if k in (2,5):
            edges=[('u(t)','∂t u'),('v(t)','∂t v')]
        elif k==7:
            edges=[('u(t)','∂t v'),('v(t)','∂t u')]
        else:
            edges=[(a,b) for a in ('u(t)','v(t)') for b in ('∂t u','∂t v')]
        for a,b in edges:
            if G.has_edge(a,b):
                G[a][b]['terms']+=','+TERM_LABELS[k]
            else:
                G.add_edge(a,b,terms=TERM_LABELS[k])
    return G

def equation_string(mask,theta):
    terms=[f"({theta[k]:.5g}) {TERM_LABELS[k]}" for k in np.flatnonzero(mask)]
    return "∂t U = "+(" + ".join(terms) if terms else "0")

def adjacency_frame(graph):
    nodes=list(graph)
    return pd.DataFrame(nx.to_numpy_array(graph,nodelist=nodes,dtype=int),index=nodes,columns=nodes)

def graph_layout(graph):
    # Поколения DAG дают устойчивую раскладку без Graphviz.
    pos={}
    for level,generation in enumerate(nx.topological_generations(graph)):
        nodes=list(generation)
        for row,node in enumerate(nodes):
            pos[node]=(level,(len(nodes)-1)/2-row)
    return pos

def save_graph_history(history,output_dir):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    (out/'history.json').write_text(json.dumps(history,ensure_ascii=False,indent=2))
    for item in history:
        G=build_computation_graph(np.asarray(item['mask'],bool),np.asarray(item['theta']))
        nx.write_graphml(G,out/f"step_{item['step']:02d}.graphml")
