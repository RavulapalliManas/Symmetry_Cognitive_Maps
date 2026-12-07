"""Test whether decoded replay candidates admit a complete physical path.

This setting evaluates supplied decoder candidates, not offline ground truth. A
unique witness establishes consistency with the graph, not the location of an
offline hidden state. Multiple witnesses remain ambiguous. An induced quotient
is a relaxation; its paths need not lift to the physical graph.

Queries label movement and heading interventions. The existing offline recurrence
is exposed as ``predictive_view_feedback``; it is not zero-view replay with noise
and adaptation from project7_retention/reports/framework.md, Definition 1.5.

The JSON evaluator uses sparse adjacency and dynamic programming. At defaults,
candidate storage is capped at 16,384 entries per sequence, graph edges at 16,384,
and input/output JSON at 8 MiB. No dense state-by-state array is allocated.
Optional recurrence output uses steps x hidden units x element_size bytes; its
explicit cap covers retained output, not model weights or imported libraries.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _paths(candidates, queries, graph):
    """Count whole paths, saturated at two, and retain one full witness."""
    counts = {s: 1 for s in candidates[0]}
    parents = [{}]
    local = []
    first_impossible = None if counts else 0
    for t, query in enumerate(queries, 1):
        allowed = set(candidates[t])
        local.append(any(v in allowed for u in candidates[t - 1]
                         for v in graph[u].get(query, ())))
        next_counts, previous = {}, {}
        for source, count in counts.items():
            for target in sorted(set(graph[source].get(query, ())) & allowed):
                next_counts[target] = min(2, next_counts.get(target, 0) + count)
                previous.setdefault(target, source)
        counts = next_counts
        parents.append(previous)
        if not counts and first_impossible is None:
            first_impossible = t
    total = min(2, sum(counts.values()))
    witness = []
    if counts:
        witness = [min(counts)]
        for t in range(len(queries), 0, -1):
            witness.append(parents[t][witness[-1]])
        witness.reverse()
    return {"status": ("impossible", "unique", "ambiguous")[total],
            "path_count_capped": total, "witness": witness,
            "first_impossible_step": first_impossible, "locally_feasible": local}


def check_sequence(candidates, queries, graph, orbit, *, contexts=None,
                   identified_contexts=None):
    """Compare full-path existence before and after quotient projection.

    ``graph[source][query]`` lists allowed successors. ``orbit[state]`` is a
    declared partition, not a verified observation symmetry. Context evidence
    must come from an independent measurement, never this path checker.
    """
    if not graph or set(orbit) != set(graph):
        raise ValueError("graph must be nonempty and orbit must cover every state")
    if any(not isinstance(s, str) for s in graph) or any(
            not isinstance(o, str) for o in orbit.values()):
        raise ValueError("state and orbit identifiers must be strings")
    if not candidates or len(queries) != len(candidates) - 1:
        raise ValueError("one query is required for each transition")
    for row in candidates:
        if not row:
            raise ValueError("candidate sets must be nonempty")
        if any(s not in graph for s in row):
            raise ValueError("unknown candidate state")
    if any(not isinstance(q, str) for q in queries):
        raise ValueError("queries must be strings")
    quotient = {o: {} for o in orbit.values()}
    for source, edges in graph.items():
        for query, targets in edges.items():
            if not isinstance(query, str) or any(t not in graph for t in targets):
                raise ValueError("graph has an unknown target or invalid query")
            quotient[orbit[source]].setdefault(query, set()).update(orbit[t] for t in targets)
    filtered = [sorted(set(row)) for row in candidates]
    if identified_contexts is not None:
        if contexts is None or set(contexts) != set(graph):
            raise ValueError("context evidence requires a context for every state")
        if len(identified_contexts) != len(candidates):
            raise ValueError("context evidence must align with candidate sets")
        filtered = [[s for s in row if identified_contexts[t] is None
                     or contexts[s] == identified_contexts[t]]
                    for t, row in enumerate(filtered)]
    projected = [sorted({orbit[s] for s in row}) for row in filtered]
    return {"full_graph": _paths(filtered, queries, graph),
            "quotient_graph": _paths(projected, queries, quotient),
            "context_evidence_applied": identified_contexts is not None}


def evaluate_bundle(bundle, *, seed=0, max_states=2048, max_steps=256,
                    max_candidates=16384, max_edges=16384):
    """Evaluate matched offline, wake, and temporally shuffled wake sequences."""
    if min(max_states, max_steps, max_candidates, max_edges) < 1:
        raise ValueError("caps must be positive")
    graph, orbit = bundle["graph"], bundle["orbit"]
    if len(graph) > max_states or sum(len(v) for edges in graph.values()
                                     for v in edges.values()) > max_edges:
        raise ValueError("graph exceeds state or edge cap")
    offline, wake = bundle["offline"], bundle["wake"]
    if (offline["queries"] != wake["queries"]
            or len(offline["candidates"]) != len(wake["candidates"])):
        raise ValueError("offline and wake require matched lengths and query controls")
    for sequence in (offline, wake):
        if len(sequence["candidates"]) > max_steps or sum(
                len(row) for row in sequence["candidates"]) > max_candidates:
            raise ValueError("sequence exceeds step or candidate cap")
    if bundle.get("offline_mode") not in (
            "supplied_decoder_candidates", "predictive_view_feedback", "synthetic_control"):
        raise ValueError("explicit supported offline_mode is required")
    permutation = list(range(len(wake["candidates"])))
    random.Random(seed).shuffle(permutation)
    shuffled = {"candidates": [wake["candidates"][i] for i in permutation],
                "queries": list(wake["queries"])}
    if "identified_contexts" in wake:
        shuffled["identified_contexts"] = [wake["identified_contexts"][i] for i in permutation]
    sequences = {"wake": wake, "shuffled_wake": shuffled, "offline": offline}
    outcomes = {name: check_sequence(s["candidates"], s["queries"], graph, orbit,
                                     contexts=bundle.get("contexts"),
                                     identified_contexts=s.get("identified_contexts"))
                for name, s in sequences.items()}
    return {"config": {"seed": seed, "max_states": max_states, "max_steps": max_steps,
                       "max_candidates": max_candidates, "max_edges": max_edges,
                       "offline_mode": bundle["offline_mode"],
                       "decoder_fit": "none; supplied candidates",
                       "quotient": "induced labelled graph; partition not validated as symmetry"},
            "outcomes": outcomes, "raw": {**bundle, "shuffled_wake": shuffled},
            "shuffle_permutation": permutation,
            "interpretation": "Consistency under supplied candidates and graph, not offline ground truth"}


def predictive_view_feedback(model, h0, actions, *, max_steps=256, max_output_bytes=8388608):
    """Reuse the existing recurrence without changing its sensory input mode."""
    if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[0] > max_steps:
        raise ValueError("actions must be a nonempty step-by-feature matrix within cap")
    if h0.ndim != 1 or actions.shape[1] != model.rnn.cell.weight_ih.shape[1] - model.W_out.shape[0]:
        raise ValueError("state or action dimensions do not match the existing recurrence")
    output_bytes = actions.shape[0] * h0.numel() * h0.element_size()
    # Existing rollout retains step tensors, then stacks them into a second copy.
    if 2 * output_bytes > max_output_bytes:
        raise ValueError("retained rollout output exceeds byte cap")
    from project5_symmetry.analysis.run_replay import offline_rollout
    return {"mode": "predictive_view_feedback", "hidden": offline_rollout(model, h0, actions),
            "locations": None, "retained_output_bytes_bound": 2 * output_bytes}


def prepare_control(*, steps=32, seed=0, world_name="translation"):
    """Prepare a synthetic ambiguity control using the existing world oracle.

    This preparation enumerates the existing environment, never an offline
    neural trajectory. Queries encode ``speed:current_heading``. Zero speed
    permits the generator's left, right, or stop actions.
    """
    if not 2 <= steps <= 256:
        raise ValueError("control steps must be between 2 and 256")
    from project5_symmetry.analysis import ceiling_exact as ce
    env = ce.make_world_env(world_name)
    try:
        world = ce.build_world(env)
        graph, orbit, contexts, states = {}, {}, {}, {}
        labels = ce.room_label(world)
        for i, (col, row, heading) in enumerate(world["states"]):
            node = str(i)
            states[node] = [int(col), int(row), int(heading)]
            graph[node] = {
                f"1:{heading}": [str(int(world["nxt"][ce.FORWARD, i]))],
                f"0:{heading}": [str(int(world["nxt"][a, i])) for a in (ce.LEFT, ce.RIGHT, ce.STOP)],
            }
            twin = i
            if labels[i] != 2:  # The existing room transform is undefined in the corridor.
                (trow, tcol), th = world["inner"].group_action((int(row), int(col)), int(heading))
                twin = world["index"][(tcol, trow, th)]
            orbit[node] = str(min(i, twin))
            contexts[node] = str(int(labels[i]))
        rng = random.Random(seed)
        path = [rng.choice(sorted(graph))]
        queries = []
        for _ in range(steps - 1):
            query = rng.choice(sorted(graph[path[-1]]))
            queries.append(query)
            path.append(rng.choice(graph[path[-1]][query]))
        members = {}
        for s, o in orbit.items():
            members.setdefault(o, []).append(s)
        return {"offline_mode": "synthetic_control", "graph": graph, "orbit": orbit,
                "contexts": contexts, "states_col_row_heading": states,
                "wake": {"candidates": [[s] for s in path], "queries": queries},
                "offline": {"candidates": [members[orbit[s]] for s in path], "queries": queries},
                "provenance": {"world": world_name, "seed": seed,
                               "oracle": "project5_symmetry.analysis.ceiling_exact.build_world",
                               "candidate_source": "synthetic orbit aliases, not a fitted decoder"}}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "evaluate"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--world", choices=("translation", "rotation"), default="translation")
    parser.add_argument("--n-states", type=int, default=2048)
    parser.add_argument("--max-steps", type=int, default=256)
    parser.add_argument("--max-candidates", type=int, default=16384)
    parser.add_argument("--max-edges", type=int, default=16384)
    parser.add_argument("--max-bytes", type=int, default=8388608)
    args = parser.parse_args()
    if args.max_bytes < 1:
        parser.error("--max-bytes must be positive")
    if args.mode == "prepare":
        bundle = prepare_control(steps=args.steps, seed=args.seed, world_name=args.world)
    else:
        if args.input is None:
            parser.error("evaluate requires --input")
        with args.input.open("rb") as handle:
            payload = handle.read(args.max_bytes + 1)
        if len(payload) > args.max_bytes:
            parser.error("input exceeds byte cap")
        bundle = json.loads(payload)
    result = evaluate_bundle(bundle, seed=args.seed, max_states=args.n_states,
                             max_steps=args.max_steps, max_candidates=args.max_candidates,
                             max_edges=args.max_edges)
    payload = json.dumps(bundle if args.mode == "prepare" else result, indent=2) + "\n"
    if len(payload.encode()) > args.max_bytes:
        parser.error("output exceeds byte cap")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        handle.write(payload)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
