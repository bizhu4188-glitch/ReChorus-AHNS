from weakref import WeakKeyDictionary

import torch

from adaptive_mf import AdaptiveRunner


class PaperRunner(AdaptiveRunner):
    """AHNS论文的逐用户多正例评估。"""

    # 同一份Reader数据可用于多个采样方法和随机种子。
    _eval_cache = WeakKeyDictionary()

    def _eval_batches(self, corpus, phase):
        cache = self._eval_cache.setdefault(corpus, {})
        key = (phase, self.eval_batch_size)
        if key in cache:
            return cache[key]

        truth = corpus.data_df[phase].groupby('user_id')['item_id'].agg(set)
        dev = {}
        if phase == 'test':
            dev = corpus.data_df['dev'].groupby('user_id')['item_id'].agg(set).to_dict()

        batches = []
        for start in range(0, len(truth), self.eval_batch_size):
            batch = truth.iloc[start:start + self.eval_batch_size]
            hidden_rows, hidden_items = [], []
            hit_rows, hit_items, counts = [], [], []

            for row, (user, positives) in enumerate(batch.items()):
                known = corpus.train_clicked_set.get(user, set()) | dev.get(user, set())
                # 测试过滤训练和验证中见过的物品，保留当次评估的正例。
                masked = sorted(known - positives)
                hidden_rows.extend([row] * len(masked))
                hidden_items.extend(item - 1 for item in masked)
                hit_rows.extend([row] * len(positives))
                hit_items.extend(item - 1 for item in sorted(positives))
                counts.append(len(positives))

            batches.append((
                torch.tensor(batch.index.to_numpy(), dtype=torch.long),
                torch.tensor([hidden_rows, hidden_items], dtype=torch.long),
                torch.tensor([hit_rows, hit_items], dtype=torch.long),
                torch.tensor(counts, dtype=torch.long),
            ))

        cache[key] = batches
        return batches

    @staticmethod
    def _top_items(scores, k):
        # 多取一个名额，检查第k名和下一名是否同分。
        values, ids = scores.topk(min(k + 1, scores.shape[1]), dim=1)
        top = ids[:, :k].sort(dim=1).values
        order = scores.gather(1, top).argsort(dim=1, descending=True, stable=True)
        top = top.gather(1, order)
        if values.shape[1] > k:
            tied = (values[:, k - 1] == values[:, k]) & values[:, k].isfinite()
            if tied.any():
                # 分数相同的候选按物品ID从小到大排列。
                top[tied] = scores[tied].argsort(dim=1, descending=True, stable=True)[:, :k]
        return top

    @torch.no_grad()
    def evaluate(self, dataset, topks, metrics):
        model = dataset.model
        model.eval()
        # 编号0是填充占位，分数矩阵第0列对应物品1。
        item_weights = model.i_embeddings.weight[1:]
        device = item_weights.device
        batches = self._eval_batches(dataset.corpus, dataset.phase)
        k_max = min(max(topks), len(item_weights))
        discount = torch.arange(2, k_max + 2, device=device, dtype=torch.float64).log2().reciprocal()
        ideal = discount.cumsum(dim=0)
        recalls = torch.zeros(len(topks), device=device, dtype=torch.float64)
        ndcgs = torch.zeros_like(recalls)
        total_users = 0

        for users, hidden, hits, counts in batches:
            users, hidden, hits, counts = (x.to(device) for x in (users, hidden, hits, counts))
            scores = model.u_embeddings(users) @ item_weights.T
            scores[hidden[0], hidden[1]] = -torch.inf
            recommended = self._top_items(scores, k_max)

            # 仅在当前批次展开相关性矩阵，1表示本次留出的真实交互。
            relevant = torch.zeros_like(scores, dtype=torch.bool)
            relevant[hits[0], hits[1]] = True
            hit = relevant.gather(1, recommended)

            for j, k in enumerate(topks):
                recalls[j] += (hit[:, :k].sum(dim=1) / counts.double()).sum()
                gain = (hit[:, :k] * discount[:k]).sum(dim=1)
                ndcgs[j] += (gain / ideal[counts.clamp(max=min(k, k_max)) - 1]).sum()
            total_users += len(users)

        totals = {'RECALL': recalls, 'NDCG': ndcgs}
        return {
            f'{metric}@{k}': value / total_users
            for metric in metrics
            for k, value in zip(topks, totals[metric].tolist())
        }
