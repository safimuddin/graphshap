"""Information Dependency Graph (IDG), Tarjan SCC condensation, and antichain utilities."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math
from typing import Literal

from graphshap.models import IDGEdge, TopologyEdge, TraceEvent


@dataclass(frozen=True, slots=True)
class DominatorAnalysis:
    """Cooper-Harvey-Kennedy forward/post-dominator analysis on the SCC-condensed DAG."""

    idom_fwd: dict[str, str]
    idom_rev: dict[str, str]
    bottlenecks: frozenset[str]
    structural_roles: dict[str, Literal["bottleneck", "branch", "leaf"]]
    dominator_depths: dict[str, int]
    sccs: list[list[str]] = field(default_factory=list)


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_information_dependency_graph(trace: list[TraceEvent]) -> list[IDGEdge]:
    """Build an Information Dependency Graph (IDG) grouped strictly by example_index.

    Avoids fake cross-example edges and computes exact per-key UTF-8 byte counts plus lexical
    overlap over full extracted terms rather than 180-char JSON previews.
    """
    by_example: dict[int, list[TraceEvent]] = defaultdict(list)
    for ev in trace:
        by_example[ev.example_index].append(ev)

    edge_map: dict[tuple[str, str], dict[str, object]] = {}

    for events in by_example.values():
        ordered = sorted(events, key=lambda e: e.step_index)
        for i, writer in enumerate(ordered):
            if writer.masked or not writer.keys_written:
                continue
            writer_keys = set(writer.keys_written)
            writer_terms = set(writer.output_terms)

            for reader in ordered[i + 1 :]:
                if reader.masked or reader.node_name == writer.node_name:
                    continue
                shared = sorted(writer_keys & set(reader.keys_read))
                if not shared:
                    continue

                overlap = _jaccard(writer_terms, set(reader.output_terms))
                pair = (writer.node_name, reader.node_name)
                if pair not in edge_map:
                    edge_map[pair] = {
                        "shared_keys": set(shared),
                        "key_bytes": {k: int(writer.key_bytes.get(k, 0)) for k in shared},
                        "overlaps": [overlap],
                    }
                else:
                    existing_keys = edge_map[pair]["shared_keys"]
                    assert isinstance(existing_keys, set)
                    existing_keys.update(shared)
                    kb = edge_map[pair]["key_bytes"]
                    assert isinstance(kb, dict)
                    for k in shared:
                        kb[k] = max(int(kb.get(k, 0)), int(writer.key_bytes.get(k, 0)))
                    overlaps = edge_map[pair]["overlaps"]
                    assert isinstance(overlaps, list)
                    overlaps.append(overlap)

    edges: list[IDGEdge] = []
    for (src, dst), data in sorted(edge_map.items()):
        shared_keys = sorted(data["shared_keys"])  # type: ignore[arg-type]
        kb: dict[str, int] = dict(data["key_bytes"])  # type: ignore[arg-type]
        overlaps: list[float] = data["overlaps"]  # type: ignore[assignment]
        mean_overlap = round(sum(overlaps) / len(overlaps), 4) if overlaps else 0.0
        total_key_bytes = sum(kb.values())
        edges.append(
            IDGEdge(
                source=src,
                target=dst,
                shared_keys=shared_keys,
                key_bytes=kb,
                payload_chars=total_key_bytes,
                lexical_overlap=mean_overlap,
                is_active_dataflow=True,
            )
        )
    return edges


def compute_tarjan_sccs(nodes: list[str], edges: list[TopologyEdge]) -> list[list[str]]:
    """Iterative Tarjan's algorithm (non-recursive) returning SCCs in deterministic order."""
    node_set = set(nodes)
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        if e.source in node_set and e.target in node_set:
            adj[e.source].append(e.target)
    for n in adj:
        adj[n].sort()

    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    tarjan_stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    for start in sorted(nodes):
        if start in indices:
            continue
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)
        call_stack: list[tuple[str, int]] = [(start, 0)]

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj[v]
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))
    return sccs


def condense_scc_dag(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[list[str], list[tuple[str, str]], dict[str, str], dict[str, list[str]]]:
    """Condense any possibly-cyclic directed graph into an acyclic SCC super-node DAG."""
    topo_edges = [TopologyEdge(source=s, target=t) for s, t in edges]
    sccs = sorted(compute_tarjan_sccs(nodes, topo_edges), key=lambda c: c[0])
    node_to_scc: dict[str, str] = {}
    scc_members: dict[str, list[str]] = {}
    scc_nodes: list[str] = []
    for idx, comp in enumerate(sccs):
        sid = f"__scc_{idx}"
        scc_nodes.append(sid)
        scc_members[sid] = comp
        for u in comp:
            node_to_scc[u] = sid

    edge_set: set[tuple[str, str]] = set()
    node_set = set(nodes)
    for s, t in edges:
        if s in node_set and t in node_set:
            su, sv = node_to_scc[s], node_to_scc[t]
            if su != sv:
                edge_set.add((su, sv))
    return scc_nodes, sorted(edge_set), node_to_scc, scc_members


def topological_order_nodes(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> list[str]:
    """Deterministic Kahn topological ordering (operating on SCC-condensed DAG when cyclic)."""
    if not nodes:
        return []
    scc_nodes, scc_edges, _, scc_members = condense_scc_dag(nodes, edges)
    indeg: dict[str, int] = {sid: 0 for sid in scc_nodes}
    adj: dict[str, list[str]] = {sid: [] for sid in scc_nodes}
    for s, t in scc_edges:
        adj[s].append(t)
        indeg[t] += 1
    ready = sorted(sid for sid, d in indeg.items() if d == 0)
    ordered: list[str] = []
    while ready:
        sid = ready.pop(0)
        ordered.extend(scc_members[sid])
        for nxt in adj[sid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort()
    return ordered


def _chk_dominators(
    entry: str,
    nodes: list[str],
    succs: dict[str, list[str]],
    preds: dict[str, list[str]],
) -> dict[str, str]:
    """Cooper-Harvey-Kennedy iterative dominator tree (non-recursive)."""
    # Iterative post-order DFS from entry to compute reverse post-order (RPO)
    visited: set[str] = {entry}
    postorder: list[str] = []
    stack: list[tuple[str, int]] = [(entry, 0)]
    while stack:
        u, idx = stack[-1]
        nbrs = succs.get(u, [])
        if idx < len(nbrs):
            stack[-1] = (u, idx + 1)
            v = nbrs[idx]
            if v not in visited:
                visited.add(v)
                stack.append((v, 0))
        else:
            stack.pop()
            postorder.append(u)

    rpo = list(reversed(postorder))
    rpo_num = {u: i for i, u in enumerate(rpo)}
    idom: dict[str, str] = {entry: entry}

    def _intersect(b1: str, b2: str) -> str:
        f1, f2 = b1, b2
        while f1 != f2:
            while rpo_num[f1] > rpo_num[f2]:
                f1 = idom[f1]
            while rpo_num[f2] > rpo_num[f1]:
                f2 = idom[f2]
        return f1

    changed = True
    while changed:
        changed = False
        for b in rpo:
            if b == entry:
                continue
            processed = [p for p in preds.get(b, []) if p in idom]
            if not processed:
                continue
            new_idom = processed[0]
            for p in processed[1:]:
                new_idom = _intersect(p, new_idom)
            if idom.get(b) != new_idom:
                idom[b] = new_idom
                changed = True
    return idom


def _dominator_ancestors(target: str, idom: dict[str, str]) -> set[str]:
    out: set[str] = set()
    cur = target
    while cur in idom:
        out.add(cur)
        parent = idom[cur]
        if parent == cur:
            break
        cur = parent
    return out


def compute_dominator_analysis(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> DominatorAnalysis:
    """Compute forward dominators & post-dominators on the SCC-condensed DAG via virtual START/END."""
    if not nodes:
        return DominatorAnalysis({}, {}, frozenset(), {}, {}, [])

    v_start = "__GS_START__"
    v_end = "__GS_END__"
    scc_nodes, scc_edges, node_to_scc, scc_members = condense_scc_dag(nodes, edges)
    all_sccs = sorted(scc_members.values(), key=lambda c: c[0])

    fwd_succ: dict[str, list[str]] = {u: [] for u in scc_nodes}
    fwd_pred: dict[str, list[str]] = {u: [] for u in scc_nodes}
    for s, t in scc_edges:
        fwd_succ[s].append(t)
        fwd_pred[t].append(s)

    roots = sorted(u for u in scc_nodes if not fwd_pred[u])
    sinks = sorted(u for u in scc_nodes if not fwd_succ[u])

    fwd_succ[v_start] = list(roots)
    fwd_pred[v_start] = []
    for r in roots:
        fwd_pred[r].append(v_start)
    fwd_succ[v_end] = []
    fwd_pred[v_end] = list(sinks)
    for sk in sinks:
        fwd_succ[sk].append(v_end)

    rev_succ: dict[str, list[str]] = {u: list(ps) for u, ps in fwd_pred.items()}
    rev_pred: dict[str, list[str]] = {u: list(ss) for u, ss in fwd_succ.items()}

    idom_fwd = _chk_dominators(v_start, [v_start, *scc_nodes, v_end], fwd_succ, fwd_pred)
    idom_rev = _chk_dominators(v_end, [v_end, *scc_nodes, v_start], rev_succ, rev_pred)

    dom_end = _dominator_ancestors(v_end, idom_fwd)
    pdom_start = _dominator_ancestors(v_start, idom_rev)
    bottleneck_sccs = {u for u in scc_nodes if u in dom_end and u in pdom_start}

    # Compute dominator-tree depth from virtual START (excluding virtual START itself)
    scc_depth: dict[str, int] = {v_start: 0}
    for u in scc_nodes:
        depth = 0
        cur = u
        seen: set[str] = set()
        while cur in idom_fwd and cur != v_start and cur not in seen:
            seen.add(cur)
            cur = idom_fwd[cur]
            depth += 1
        scc_depth[u] = depth

    sink_set = set(sinks)
    bottlenecks: set[str] = set()
    structural_roles: dict[str, Literal["bottleneck", "branch", "leaf"]] = {}
    dominator_depths: dict[str, int] = {}

    for u in nodes:
        sid = node_to_scc[u]
        dominator_depths[u] = scc_depth.get(sid, 0)
        if sid in bottleneck_sccs:
            bottlenecks.add(u)
            structural_roles[u] = "bottleneck"
        elif sid in sink_set:
            structural_roles[u] = "leaf"
        else:
            structural_roles[u] = "branch"

    return DominatorAnalysis(
        idom_fwd=idom_fwd,
        idom_rev=idom_rev,
        bottlenecks=frozenset(bottlenecks),
        structural_roles=structural_roles,
        dominator_depths=dominator_depths,
        sccs=[c for c in all_sccs if len(c) > 1],
    )


def compute_biconnected_components(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[list[frozenset[str]], frozenset[str]]:
    """Iterative Tarjan biconnected components & articulation points on undirected condensed graph."""
    if not nodes:
        return [], frozenset()

    scc_nodes, scc_edges, _, scc_members = condense_scc_dag(nodes, edges)
    adj: dict[str, list[str]] = {u: [] for u in scc_nodes}
    seen_undir: set[tuple[str, str]] = set()
    for s, t in scc_edges:
        pair = (s, t) if s < t else (t, s)
        if s != t and pair not in seen_undir:
            seen_undir.add(pair)
            adj[s].append(t)
            adj[t].append(s)
    for u in adj:
        adj[u].sort()

    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    time_counter = 0
    edge_stack: list[tuple[str, str]] = []
    scc_blocks: list[set[str]] = []
    art_sccs: set[str] = set()

    for root in sorted(scc_nodes):
        if root in disc:
            continue
        disc[root] = low[root] = time_counter
        time_counter += 1
        parent[root] = None
        root_children = 0
        call_stack: list[tuple[str, int]] = [(root, 0)]

        while call_stack:
            u, idx = call_stack[-1]
            nbrs = adj[u]
            if idx < len(nbrs):
                call_stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                if v not in disc:
                    if u == root:
                        root_children += 1
                    parent[v] = u
                    disc[v] = low[v] = time_counter
                    time_counter += 1
                    edge_stack.append((u, v))
                    call_stack.append((v, 0))
                elif v != parent[u] and disc[v] < disc[u]:
                    edge_stack.append((u, v))
                    low[u] = min(low[u], disc[v])
            else:
                call_stack.pop()
                p = parent[u]
                if p is not None:
                    low[p] = min(low[p], low[u])
                    if (parent[p] is None and root_children > 1) or (
                        parent[p] is not None and low[u] >= disc[p]
                    ):
                        art_sccs.add(p)
                    if low[u] >= disc[p]:
                        block: set[str] = set()
                        while edge_stack:
                            eu, ev = edge_stack.pop()
                            block.add(eu)
                            block.add(ev)
                            if (eu, ev) == (p, u):
                                break
                        if block:
                            scc_blocks.append(block)
        if not adj[root]:
            scc_blocks.append({root})

    blocks: list[frozenset[str]] = []
    for sb in scc_blocks:
        expanded: set[str] = set()
        for sid in sb:
            expanded.update(scc_members[sid])
        blocks.append(frozenset(expanded))
    blocks.sort(key=lambda b: (len(b), sorted(b)))

    art_nodes: set[str] = set()
    for sid in art_sccs:
        art_nodes.update(scc_members[sid])
    return blocks, frozenset(art_nodes)


def find_safe_slice_cut(
    idg_edges: list[IDGEdge],
    sources: list[str],
    sinks: list[str],
    *,
    edge_causal_deltas: dict[tuple[str, str, str], float] | None = None,
    guarded_edges: set[tuple[str, str, str]] | None = None,
    essential_edges: set[tuple[str, str, str]] | None = None,
) -> tuple[list[tuple[str, str, str]], int, float]:
    """Pure-Python Edmonds-Karp causal-weighted s-t min-cut selecting lowest-capacity slicable keys.

    Capacity rule:
      - Protected (guarded or essential): cap = inf (uncuttable)
      - Slicable: cap = max(1e-6, abs(edge_causal_delta)) / max(1.0, log2(1.0 + key_bytes))
    Returns (cut_edges, total_bytes_saved, residual_risk) where each cut_edge is (src, dst, key).
    If max_flow == inf (all paths protected), returns ([], 0, 0.0).
    """
    if not idg_edges or not sources or not sinks:
        return [], 0, 0.0

    deltas = edge_causal_deltas or {}
    guarded = guarded_edges or set()
    essential = essential_edges or set()

    s_star = "__EK_SRC__"
    t_star = "__EK_SNK__"

    # Flow network adjacency with node-split arcs so individual keys can be cut cleanly
    cap: dict[tuple[str, str], float] = defaultdict(float)
    adj: dict[str, list[str]] = defaultdict(list)

    def _add_edge(u: str, v: str, c: float) -> None:
        if v not in adj[u]:
            adj[u].append(v)
        if u not in adj[v]:
            adj[v].append(u)
        cap[(u, v)] += c

    for src in sources:
        _add_edge(s_star, src, math.inf)
    for snk in sinks:
        _add_edge(snk, t_star, math.inf)

    split_meta: dict[str, tuple[str, str, str, int, float]] = {}
    for e in idg_edges:
        for k in e.shared_keys:
            triple = (e.source, e.target, k)
            kbytes = int(e.key_bytes.get(k, 0))
            if triple in guarded or triple in essential:
                c = math.inf
                risk = 0.0
            else:
                delta_val = abs(float(deltas.get(triple, 0.0)))
                c = max(1e-6, delta_val) / max(1.0, math.log2(1.0 + max(0, kbytes)))
                risk = delta_val
            mid = f"__EK_E__:{e.source}:{e.target}:{k}"
            _add_edge(e.source, mid, math.inf)
            _add_edge(mid, e.target, c)
            split_meta[mid] = (e.source, e.target, k, kbytes, risk)

    # Edmonds-Karp BFS max-flow
    flow: dict[tuple[str, str], float] = defaultdict(float)
    max_flow = 0.0

    def _bfs() -> tuple[dict[str, str], float]:
        parent: dict[str, str] = {s_star: s_star}
        q: deque[tuple[str, float]] = deque([(s_star, math.inf)])
        while q:
            u, pushed = q.popleft()
            for v in adj[u]:
                rem = cap[(u, v)] - flow[(u, v)]
                if v not in parent and rem > 1e-12:
                    parent[v] = u
                    new_flow = min(pushed, rem)
                    if v == t_star:
                        return parent, new_flow
                    q.append((v, new_flow))
        return {}, 0.0

    while True:
        parent, pushed = _bfs()
        if not parent or pushed <= 1e-12:
            break
        if math.isinf(pushed):
            # All s-t paths are protected by inf-capacity edges — never force an unsafe slice!
            return [], 0, 0.0
        max_flow += pushed
        cur = t_star
        while cur != s_star:
            prev = parent[cur]
            flow[(prev, cur)] += pushed
            flow[(cur, prev)] -= pushed
            cur = prev

    if math.isinf(max_flow):
        return [], 0, 0.0

    # Reachable vertices from s_star in final residual graph define the exact min-cut
    reachable: set[str] = {s_star}
    q = deque([s_star])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in reachable and (cap[(u, v)] - flow[(u, v)]) > 1e-12:
                reachable.add(v)
                q.append(v)

    cut_edges: list[tuple[str, str, str]] = []
    total_bytes = 0
    residual_risk = 0.0
    for mid, (src, dst, k, kbytes, risk) in sorted(split_meta.items()):
        if mid in reachable and dst not in reachable:
            if math.isinf(cap[(mid, dst)]):
                return [], 0, 0.0
            cut_edges.append((src, dst, k))
            total_bytes += kbytes
            residual_risk += risk

    return cut_edges, total_bytes, round(residual_risk, 6)


NodeRole = Literal["source", "agent", "tool", "verifier", "declassifier", "approval", "sink", "anchor"]


@dataclass
class InformationDependencyGraph:
    """Rich IDG supporting FIDES lattice taint propagation, CHK dominator gates, and governance audits."""

    nodes: list[str]
    edges: list[tuple[str, str]]
    edge_keys: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    node_roles: dict[str, NodeRole] = field(default_factory=dict)
    node_taint: dict[str, object] = field(default_factory=dict)
    declassifiers: dict[str, object] = field(default_factory=dict)
    sink_policies: dict[str, object] = field(default_factory=dict)
    node_paths: dict[str, list[str]] = field(default_factory=dict)
    node_models: dict[str, str] = field(default_factory=dict)
    has_abort_tool: dict[str, bool] = field(default_factory=dict)
    has_iteration_cap: dict[str, bool] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    def _adj(self) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
        node_set = set(self.nodes)
        succs: dict[str, list[str]] = {n: [] for n in self.nodes}
        preds: dict[str, list[str]] = {n: [] for n in self.nodes}
        for s, t in self.edges:
            if s in node_set and t in node_set and t not in succs[s]:
                succs[s].append(t)
                preds[t].append(s)
        for n in succs:
            succs[n].sort()
            preds[n].sort()
        return succs, preds

    def tarjan_scc(self) -> list[list[str]]:
        """Run iterative Tarjan SCC detection on this IDG."""
        topo_edges = [TopologyEdge(source=s, target=t) for s, t in self.edges]
        return compute_tarjan_sccs(self.nodes, topo_edges)

    def compute_dominators(self, entry: str) -> dict[str, set[str]]:
        """Compute dominator sets via Cooper-Harvey-Kennedy iterative algorithm from `entry`."""
        if entry not in self.nodes:
            return {}
        succs, preds = self._adj()
        idom = _chk_dominators(entry, self.nodes, succs, preds)
        doms: dict[str, set[str]] = {}
        for n in self.nodes:
            if n in idom:
                doms[n] = _dominator_ancestors(n, idom)
        return doms

    def _find_bypass_path(self, entry: str, target: str, blocked: set[str]) -> list[str]:
        if entry in blocked or target in blocked:
            return []
        succs, _ = self._adj()
        q: deque[list[str]] = deque([[entry]])
        seen: set[str] = {entry}
        while q:
            path = q.popleft()
            u = path[-1]
            if u == target:
                return path
            for v in succs.get(u, []):
                if v not in seen and v not in blocked:
                    seen.add(v)
                    q.append([*path, v])
        return []

    def _reachable_from(self, starts: set[str]) -> set[str]:
        succs, _ = self._adj()
        visited = set(starts)
        q: deque[str] = deque(sorted(starts))
        while q:
            u = q.popleft()
            for v in succs.get(u, []):
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        return visited

    def propagate_taint(self) -> dict[str, object]:
        """Fixed-point worklist taint propagation over the finite-height FIDES product lattice."""
        from graphshap.security import Integrity, TaintLabel

        succs, preds = self._adj()
        init_labels: dict[str, TaintLabel] = {}
        for n in self.nodes:
            existing = self.node_taint.get(n)
            if isinstance(existing, TaintLabel):
                init_labels[n] = existing
            else:
                init_labels[n] = TaintLabel(integrity=Integrity.TRUSTED)

        out_labels: dict[str, TaintLabel] = {}
        for n in self.nodes:
            lbl = init_labels[n]
            decl = self.declassifiers.get(n)
            if decl is not None and hasattr(decl, "declassify"):
                lbl = decl.declassify(lbl)
            out_labels[n] = lbl

        # Worklist with finite-height safety cap (handles cycles cleanly)
        work = deque(sorted(self.nodes))
        in_queue = set(work)
        max_steps = max(32, len(self.nodes) * len(self.nodes) * 6 + 64)
        steps = 0
        while work and steps < max_steps:
            steps += 1
            v = work.popleft()
            in_queue.discard(v)
            joined = init_labels[v]
            for p in preds.get(v, []):
                joined = joined.join(out_labels[p])
            decl = self.declassifiers.get(v)
            if decl is not None and hasattr(decl, "declassify"):
                candidate = decl.declassify(joined)
            else:
                candidate = joined
            if candidate != out_labels[v]:
                out_labels[v] = candidate
                for nxt in succs.get(v, []):
                    if nxt not in in_queue:
                        work.append(nxt)
                        in_queue.add(nxt)

        self.node_taint = dict(out_labels)
        return dict(out_labels)

    def check_dominator_gates(
        self,
        entry: str,
        policies: list[object] | None = None,
    ) -> list[object]:
        """Verify dominator gates, FIDES P-T / P-F policies, and cyclic taint escalation."""
        from graphshap.security import (
            DEFAULT_CODING_AGENT_POLICIES,
            Integrity,
            SecurityFinding,
            SinkPolicy,
            TaintLabel,
            check_sink_label,
        )

        active_policies: list[SinkPolicy] = (
            [p for p in policies if isinstance(p, SinkPolicy)]
            if policies is not None
            else list(DEFAULT_CODING_AGENT_POLICIES)
        )
        taint_map = self.propagate_taint()
        doms = self.compute_dominators(entry)
        untrusted_starts = {
            n for n, lbl in taint_map.items() if isinstance(lbl, TaintLabel) and lbl.integrity == Integrity.UNTRUSTED
        }
        # Also include nodes initially marked UNTRUSTED even if later declassified downstream
        reach_from_untrusted = self._reachable_from(untrusted_starts)
        gate_nodes = {
            n for n in self.nodes if self.node_roles.get(n) in {"approval", "declassifier"}
        }

        findings: list[SecurityFinding] = []
        for s in sorted(self.nodes):
            role = self.node_roles.get(s)
            assigned_pol = self.sink_policies.get(s)
            matched_policies: list[tuple[SinkPolicy, bool]] = []

            if isinstance(assigned_pol, SinkPolicy):
                tpaths = self.node_paths.get(s, [])
                trav = False
                if tpaths:
                    for tp in tpaths:
                        m, tv = assigned_pol.matches_call(assigned_pol.sink_name, tp)
                        if m or tv:
                            trav = trav or tv
                matched_policies.append((assigned_pol, trav))
            elif role == "sink":
                tpaths = self.node_paths.get(s, [])
                for pol in active_policies:
                    if pol.sink_name == s or s.startswith(pol.sink_name):
                        if pol.path_globs and tpaths:
                            for tp in tpaths:
                                m, tv = pol.matches_call(pol.sink_name, tp)
                                if m or tv:
                                    matched_policies.append((pol, tv))
                        elif not pol.path_globs:
                            matched_policies.append((pol, False))
                    elif tpaths and pol.path_globs:
                        for tp in tpaths:
                            m, tv = pol.matches_call("write_file", tp)
                            if (m or tv) and pol.sink_name == "write_file":
                                matched_policies.append((pol, tv))

            if not matched_policies:
                continue

            lbl = taint_map.get(s)
            if not isinstance(lbl, TaintLabel):
                continue

            s_dom = doms.get(s, set())
            for pol, trav in matched_policies:
                # 1. Bypassable Dominator Gate check (UNPROTECTED_SINK)
                if pol.requires_dominator_gate and s in reach_from_untrusted:
                    dominating_gates = (s_dom - {s}) & gate_nodes
                    if not dominating_gates:
                        witness = self._find_bypass_path(entry, s, gate_nodes - {s})
                        findings.append(
                            SecurityFinding(
                                code="UNPROTECTED_SINK",
                                severity="CRITICAL",
                                node_id=s,
                                policy_id=pol.policy_id,
                                message=(
                                    f"Sink '{s}' is reachable from UNTRUSTED input without a dominating "
                                    f"approval/declassifier gate on every path from '{entry}'."
                                ),
                                witness_path=witness,
                                sources=sorted(lbl.sources),
                            )
                        )
                # 2. P-T / P-F lattice checks (and traversal)
                findings.extend(check_sink_label(s, lbl, pol, traversal_detected=trav))

        # 3. Cyclic Taint Escalation check via Tarjan SCC
        for comp in self.tarjan_scc():
            if len(comp) <= 1:
                continue
            comp_set = set(comp)
            has_untrusted = any(
                (isinstance(taint_map.get(n), TaintLabel) and taint_map[n].integrity == Integrity.UNTRUSTED)  # type: ignore[union-attr]
                for n in comp_set
            )
            has_sink_or_decl = any(
                self.node_roles.get(n) in {"sink", "declassifier"} for n in comp_set
            )
            has_anchor = any(self.node_roles.get(n) == "anchor" for n in comp_set)
            if has_untrusted and has_sink_or_decl and not has_anchor:
                findings.append(
                    SecurityFinding(
                        code="CYCLIC_TAINT_VIOLATION",
                        severity="HIGH",
                        node_id=comp[0],
                        policy_id="cyclic_taint_scc",
                        message=(
                            f"Cycle SCC {comp} mixes UNTRUSTED data with sink/declassifier nodes "
                            "and has no deterministic anchor exit check."
                        ),
                        witness_path=list(comp),
                    )
                )

        return findings


def _reachability_map(nodes: list[str], edges: list[tuple[str, str]]) -> dict[str, set[str]]:
    adj: dict[str, set[str]] = {n: set() for n in nodes}
    for s, t in edges:
        if s in adj and t in adj and s != t:
            adj[s].add(t)

    reach: dict[str, set[str]] = {}
    for start in nodes:
        visited: set[str] = set()
        stack = list(adj[start])
        while stack:
            cur = stack.pop()
            if cur in visited or cur == start:
                continue
            visited.add(cur)
            stack.extend(adj[cur])
        reach[start] = visited
    return reach


def maximal_antichain(subset: list[str], nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    """Return maximal elements of `subset` under reachability `<` (latest topological frontier)."""
    if len(subset) <= 1:
        return sorted(subset)
    reach = _reachability_map(nodes, edges)
    sub_set = set(subset)
    return sorted(u for u in sub_set if not any(v in reach[u] for v in sub_set if v != u))


def minimal_antichain(subset: list[str], nodes: list[str], edges: list[tuple[str, str]]) -> list[str]:
    """Return minimal elements of `subset` under reachability `<` (earliest root-cause frontier)."""
    if len(subset) <= 1:
        return sorted(subset)
    reach = _reachability_map(nodes, edges)
    sub_set = set(subset)
    return sorted(u for u in sub_set if not any(u in reach[v] for v in sub_set if v != u))


def transitive_reduction_parents(
    target: str,
    nodes: list[str],
    idg_edges: list[IDGEdge],
) -> list[str]:
    """Return direct parallel parent peers of `target` excluding strict ancestors of other parents."""
    direct = sorted({e.source for e in idg_edges if e.target == target and e.source in nodes and e.source != target})
    if len(direct) <= 1:
        return direct
    edge_pairs = [(e.source, e.target) for e in idg_edges]
    return maximal_antichain(direct, nodes, edge_pairs)
