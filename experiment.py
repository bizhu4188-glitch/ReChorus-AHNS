import argparse
import hashlib
import json
import logging
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from framework import ROOT, use_framework

use_framework()

from helpers.BaseReader import BaseReader
from helpers.BaseRunner import BaseRunner
from models.general.BPRMF import BPRMF
from models.general.NeuMF import NeuMF
from utils import utils

COURSE = ('grocery', 'movielens')
PAPER = ('paper_movielens', 'paper_phones')
COURSE_METHODS = ('BPRMF', 'NeuMF', 'MF+RNS', 'MF+DNS', 'MF+AHNS(-2)')
PAPER_METHODS = ('MF+RNS', 'MF+DNS', 'MF+AHNS(-1)', 'MF+AHNS(-2)')
PARAMS = {
    'grocery': (0.5, 0.1, 16),
    'movielens': (0.1, 0.4, 16),
    'paper_movielens': (0.1, 0.4, 16),
    'paper_phones': (1.0, 0.1, 32),
}
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def read_corpus(dataset):
    args = BaseReader.parse_data_args(argparse.ArgumentParser()).parse_args([])
    args.path = str(DATA)
    args.dataset = dataset
    return BaseReader(args)


def train_run(corpus, method, seed, options):
    # 独立保存模型和每轮记录。验证集选出最佳轮次后，再计算一次测试指标。
    dataset = corpus.dataset
    paper = dataset in PAPER
    alpha, beta, candidates = PARAMS[dataset]
    if options.alpha is not None:
        alpha = options.alpha
    if options.beta is not None:
        beta = options.beta
    if options.candidates is not None:
        candidates = options.candidates
    sampler = 'rns' if method == 'MF+RNS' else 'dns' if method == 'MF+DNS' else 'ahns'
    p = -1 if method == 'MF+AHNS(-1)' else -2
    device = options.device
    model_cls = {'BPRMF': BPRMF, 'NeuMF': NeuMF}.get(method)
    runner_cls = BaseRunner
    if model_cls is None:
        from adaptive_mf import AdaptiveMF, AdaptiveRunner
        model_cls, runner_cls = AdaptiveMF, AdaptiveRunner
        if paper:
            from paper_eval import PaperRunner
            runner_cls = PaperRunner

    args = runner_cls.parse_runner_args(argparse.ArgumentParser())
    args = model_cls.parse_model_args(args).parse_args([])
    args.lr, args.l2 = {
        'BPRMF': (1e-3, 1e-6),
        'NeuMF': (5e-4, 1e-7),
    }.get(method, (1e-3, 0))
    args.dropout = 0.2 if method == 'NeuMF' else 0
    args.random_seed = seed
    args.device = torch.device(device)
    args.batch_size = options.batch_size
    args.eval_batch_size = 512
    args.pin_memory = int(device == 'cuda')
    args.buffer = int(not paper)
    args.num_workers = 0
    args.train = 1
    args.topk = '20,50' if paper else '10,20'
    args.metric = 'RECALL,NDCG' if paper else 'HR,NDCG'
    args.main_metric = 'RECALL@20' if paper else 'NDCG@20'
    if method.startswith('MF+'):
        args.sampler, args.alpha, args.beta, args.candidates, args.p = sampler, alpha, beta, candidates, p
        args.batch_l2 = 1e-4

    signature = {
        **{name: value for name, value in vars(args).items() if name not in ('device', 'model_path')},
        'dataset': dataset, 'method': method, 'device': device, 'threads': options.threads,
        'epochs': options.epochs, 'eval_every': options.eval_every, 'patience': options.patience,
        'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
        'python': platform.python_version(),
        'data_sha256': corpus.data_sha256,
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:12]
    folder = options.output / dataset / method / f'seed{seed}-{key}'
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / 'result.json'
    checkpoint = folder / 'best.pt'
    label = f'{dataset} | {method} | seed {seed}'
    if saved.exists() and checkpoint.exists():
        print(f'{label} | 已有完整结果', flush=True)
        return json.loads(saved.read_text(encoding='utf-8'))
    args.model_path = str(checkpoint)
    args.log_file = str(folder / 'train.log')

    utils.init_seed(seed)
    model = model_cls(args, corpus).to(args.device)
    runner = runner_cls(args)
    data = {phase: model_cls.Dataset(model, corpus, phase) for phase in ('train', 'dev', 'test')}
    for split in data.values():
        split.prepare()

    best_epoch = 0
    best_metric = -float('inf')
    best_dev = {}
    history = []
    print(f'{label} | 训练开始', flush=True)
    for epoch in range(1, options.epochs + 1):
        start = perf_counter()
        loss = runner.fit(data['train'], epoch)
        if device == 'cuda':
            torch.cuda.synchronize()
        entry = {'epoch': epoch, 'loss': float(loss), 'train_seconds': perf_counter() - start}
        if not np.isfinite(loss):
            raise RuntimeError(f'{label} 第 {epoch} 轮损失为 {loss}')
        if hasattr(model, 'hardness_stats'):
            entry.update(model.hardness_stats())

        if epoch == 1 or epoch % options.eval_every == 0 or epoch == options.epochs:
            with torch.no_grad():
                dev = runner.evaluate(data['dev'], runner.topk, runner.metrics)
            dev = {name: float(value) for name, value in dev.items()}
            entry.update({f'dev_{name}': value for name, value in dev.items()})
            score = dev[runner.main_metric]
            if score > best_metric:
                best_metric, best_epoch, best_dev = score, epoch, dev
                model.save_model()
            print(f'{label} | epoch {epoch:3d} | loss {loss:.4f} | dev {runner.main_metric} {score:.4f}', flush=True)
        history.append(entry)
        pd.DataFrame(history).to_csv(folder / 'history.csv', index=False)

        if 'dev_' + runner.main_metric in entry and epoch >= best_epoch + options.patience:
            break

    model.load_model()
    with torch.no_grad():
        test = runner.evaluate(data['test'], runner.topk, runner.metrics)
    if paper:
        test.pop('RECALL@50', None)
    result = {
        'dataset': dataset, 'method': method, 'seed': seed, 'best_epoch': best_epoch,
        'epochs_run': len(history), 'dev': best_dev,
        'test': {name: float(value) for name, value in test.items()},
        'epoch_seconds': float(np.mean([row['train_seconds'] for row in history])),
        'config': signature, 'history': str((folder / 'history.csv').relative_to(options.output).as_posix()),
    }
    write_json(saved, result)
    print(f'{label} | test {result["test"]}', flush=True)
    return result


def run_suite(protocol, options):
    names = COURSE if protocol == 'course' else PAPER
    methods = COURSE_METHODS if protocol == 'course' else PAPER_METHODS
    torch.set_num_threads(options.threads)
    for dataset in options.datasets or names:
        corpus = read_corpus(dataset)
        corpus.data_sha256 = {
            name: hashlib.sha256((DATA / dataset / f'{name}.csv').read_bytes()).hexdigest()
            for name in ('train', 'dev', 'test')
        }
        for seed in options.seeds:
            for method in options.methods or methods:
                train_run(corpus, method, seed, options)


def read_results(path=RESULTS):
    rows = []
    for file in sorted(Path(path).glob('*/*/seed*/result.json')):
        result = json.loads(file.read_text(encoding='utf-8'))
        rows.append({
            **{key: result[key] for key in ('dataset', 'method', 'seed', 'best_epoch', 'epochs_run', 'epoch_seconds', 'history')},
            'epoch_budget': result['config']['epochs'], 'device': result['config']['device'],
            **result['test'],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='用 ReChorus 运行 AHNS 复现实验')
    parser.add_argument('protocol', choices=['course', 'paper'])
    parser.add_argument('--datasets', nargs='+')
    parser.add_argument('--methods', nargs='+')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=20)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--beta', type=float)
    parser.add_argument('--candidates', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', type=Path, default=RESULTS)
    options = parser.parse_args()
    names, methods = (COURSE, COURSE_METHODS) if options.protocol == 'course' else (PAPER, PAPER_METHODS)
    if set(options.datasets or []) - set(names) or set(options.methods or []) - set(methods):
        parser.error(f'{options.protocol} 可选数据集 {names}，可选方法 {methods}')
    if min(options.epochs, options.eval_every, options.patience, options.threads, options.batch_size) < 1:
        parser.error('训练轮次、验证间隔、早停轮数、线程数、批大小须大于 0')
    if any(value is not None and (not np.isfinite(value) or value <= 0)
           for value in (options.alpha, options.beta, options.candidates)):
        parser.error('alpha、beta 和候选数须为有限正数')
    if options.device == 'cuda' and not torch.cuda.is_available():
        parser.error('当前 PyTorch 无法使用 CUDA')
    options.output = options.output.resolve()
    logging.basicConfig(level=logging.WARNING)
    run_suite(options.protocol, options)


if __name__ == '__main__':
    main()
