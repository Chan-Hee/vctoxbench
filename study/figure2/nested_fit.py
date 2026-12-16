"""Refit structural calibration scores without the evaluation or calibration block.

The two remaining blocks determine checkpoint selection and, in the second
sensitivity analysis, the ranking of candidate QSAR configurations.
"""
import argparse
from pathlib import Path
from itertools import combinations
import multiprocessing as mp
import sys
import json
import numpy as np


def graphs(task, engine, graph, out):
    split = graph.Split(*task)
    stem = out / (split.key + '_graph')
    output = {}
    history = {}
    assert (split.y[split.test] == -1).all()
    for first, second in combinations(range(1, 5), 2):
        target = 'x' + str(first) + str(second)
        train, both = split.parts((first, second))
        assert set(split.fold[train]) == {1, 2, 3, 4} - {first, second}
        assert len(set(graph.groups[train]) & set(graph.groups[np.r_[both, split.test]])) == 0
        # Mask both omitted blocks in the device label array as well.
        masked = np.full_like(split.y, -1)
        masked[train] = split.y[train]
        assert set(masked[train]) == {0,1}
        engine.y[:-1].copy_(graph.torch.as_tensor(masked, dtype=graph.torch.float32))
        logs, best = [], []
        for hold in sorted(set(split.fold[train])):
            valid = split.blocks[hold]
            fit = train[split.fold[train] != hold]
            assert len(valid) + len(fit) == len(train)
            predictions, terms = [], []
            for seed in graph.seeds:
                run = engine.learn(fit, valid, seed)
                assert run['reason'] == 'patience'
                logs.append(dict(run, validation_fold=int(hold)))
                predictions.append(engine.predict(valid))
                terms.append(run['selected_epoch'])
            output[target+'v'+str(hold)] = np.stack(predictions)
            best.append(terms)
        durations = np.ceil(np.median(best, axis=0)).astype(int)
        pred = []
        for seed, epochs in zip(graph.seeds, durations):
            run = engine.learn(train, np.empty(0, int), seed, int(epochs))
            assert run['epochs_run'] == epochs
            logs.append(run)
            pred.append(engine.predict(both))
        output[target] = np.stack(pred)
        output[target + '_ix'] = both
        history[target] = logs
    assert len(history)==6 and all(len(v)==9 for v in history.values())
    assert all(np.isfinite(v).all() for v in output.values())
    graph.save_npz(stem.with_suffix('.npz'),key=split.key,**output)
    graph.save_json(stem.with_suffix('.json'), history)
    print(split.key, 'six omitted pairs, 36 validation and 18 final fits', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode',choices=('classic','graph'))
    ap.add_argument('--benchmark',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--slice',nargs=2,type=int,default=(0,1))
    ap.add_argument('-j',type=int,default=4)
    args = ap.parse_args()
    assert not sys.flags.optimize and 0 <= args.slice[0] < args.slice[1]
    root = args.output.resolve()
    assert not root.is_relative_to(args.benchmark.resolve())
    sys.path.insert(0, str(args.benchmark.resolve() / 'src'))
    import qclassical as conventional
    tasks = conventional.tasklist(['HepaRG','MCF7'])
    assert len(tasks)==60
    tasks = tasks[args.slice[0]::args.slice[1]]
    dest = root / 'qfit'
    dest.mkdir(exist_ok=True, parents=True)
    if args.mode == 'classic':
        # For each ranking on the two remaining blocks, score one using
        # a fit on just the other. Reuse each such fit for three contrasts.
        conventional.W = root
        conventional.exclusions = list(combinations(range(1,5),3))
        with mp.get_context('fork').Pool(args.j) as pool:
            for message in pool.imap_unordered(conventional.job,tasks,chunksize=1):
                print(message, flush=True)
    else:
        import qgraph as graph
        runner = graph.Runner(graph.GraphData(graph.training.graph_table(graph.f.smiles)))
        runner.check(np.random.default_rng(1234).permutation(graph.N))
        for task in tasks:
            graphs(task,runner,graph,dest)


if __name__ == '__main__':
    main()
