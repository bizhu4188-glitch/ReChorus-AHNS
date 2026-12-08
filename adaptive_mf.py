import numpy as np
import torch
import torch.nn.functional as F

from helpers.BaseRunner import BaseRunner
from models.general.BPRMF import BPRMF


class AdaptiveMF(BPRMF):
    """在同一个矩阵分解模型中比较RNS、DNS与AHNS。"""

    runner = 'AdaptiveRunner'
    extra_log_args = BPRMF.extra_log_args + [
        'sampler', 'candidates', 'alpha', 'beta', 'p', 'batch_l2'
    ]
    threshold = 1e-6

    @staticmethod
    def parse_model_args(parser):
        BPRMF.parse_model_args(parser)
        parser.add_argument('--sampler', choices=['rns', 'dns', 'ahns'], default='ahns')
        parser.add_argument('--candidates', type=int, default=16)
        parser.add_argument('--alpha', type=float, default=0.1)
        parser.add_argument('--beta', type=float, default=0.4)
        parser.add_argument('--p', type=int, choices=[-1, -2], default=-2)
        parser.add_argument('--batch_l2', type=float, default=1e-4)
        return parser

    @staticmethod
    def init_weights(module):
        if isinstance(module, torch.nn.Embedding):
            torch.nn.init.xavier_uniform_(module.weight)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        self.sampler = args.sampler
        self.candidates = 1 if args.sampler == 'rns' else args.candidates
        self.alpha = args.alpha
        self.beta = args.beta
        self.p = args.p
        self.batch_l2 = args.batch_l2
        self.seed = args.random_seed
        if self.candidates < 1:
            raise ValueError('候选数至少为1。')
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError('alpha和beta都应大于0。')
        self.register_buffer('_hardness_sum', torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer('_hardness_count', torch.zeros((), dtype=torch.long), persistent=False)
        self.sample_count = 0

    @torch.no_grad()
    def select_negative(self, pos_scores, candidate_scores):
        """候选得分形状为[批大小,候选数]，返回每行选中的列号。"""
        if self.sampler == 'rns':
            return torch.zeros_like(pos_scores, dtype=torch.long)
        if self.sampler == 'dns':
            return candidate_scores.argmax(dim=1)

        if self.p == -1:
            target = torch.full_like(pos_scores, self.beta)
        else:
            offset = pos_scores + self.alpha
            # p=-2时在0附近按原符号保留极小分母。
            offset = torch.copysign(offset.abs().clamp_min(1e-8), offset)
            target = self.beta / offset

        # 目标落在候选范围外时，最近项是边界分数。截到边界可避免大数相减丢失精度。
        target = target.clamp(candidate_scores.amin(dim=1), candidate_scores.amax(dim=1))
        distance = (candidate_scores - target[:, None]).abs()
        return distance.argmin(dim=1)

    def training_loss(self, users, positives, candidates):
        u = self.u_embeddings(users)
        pos = self.i_embeddings(positives)
        pos_scores = (u * pos).sum(dim=1)

        with torch.no_grad():
            if self.sampler == 'rns':
                neg_ids = candidates[:, 0]
            else:
                pool = self.i_embeddings(candidates)
                candidate_scores = torch.bmm(pool, u.unsqueeze(2)).squeeze(2)
                columns = self.select_negative(pos_scores, candidate_scores)
                neg_ids = candidates.gather(1, columns[:, None]).squeeze(1)

        # 最终选中的一个负例参与BPR和嵌入正则。
        neg = self.i_embeddings(neg_ids)
        neg_scores = (u * neg).sum(dim=1)
        loss = F.softplus(neg_scores - pos_scores).mean()
        reg = (u.square().sum() + pos.square().sum() + neg.square().sum()) / (2 * len(users))
        self.record_hardness(pos_scores, neg_scores)
        return loss + self.batch_l2 * reg

    def reset_hardness(self):
        self._hardness_sum.zero_()
        self._hardness_count.zero_()
        self.sample_count = 0

    @torch.no_grad()
    def record_hardness(self, pos_scores, neg_scores):
        # 论文的相对难度定义要求正分数。正分数接近0时，比值也不稳定。
        valid = pos_scores > self.threshold
        ratio = neg_scores / pos_scores.clamp_min(self.threshold)
        self._hardness_sum += torch.where(valid, ratio, 0).sum(dtype=torch.float64)
        self._hardness_count += valid.sum()
        self.sample_count += len(pos_scores)

    def hardness_stats(self):
        count = self._hardness_count.item()
        return {
            'mean_hardness': self._hardness_sum.item() / count if count else None,
            'hardness_count': count,
            'sample_count': self.sample_count,
        }

    class Dataset(BPRMF.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            if phase != 'train':
                return

            self.users = np.asarray(self.data['user_id'], dtype=np.int64)
            self.positives = np.asarray(self.data['item_id'], dtype=np.int64)
            self.rng = np.random.default_rng(model.seed)
            self.order_rng = np.random.default_rng(model.seed + 1)

            # 同一用户的训练行共用该用户的未交互物品索引。
            order = self.users.argsort(kind='stable')
            sorted_users = self.users[order]
            splits = np.flatnonzero(sorted_users[1:] != sorted_users[:-1]) + 1
            self.groups = []
            for rows in np.split(order, splits):
                clicked = sorted(corpus.train_clicked_set[self.users[rows[0]]])
                gaps = np.asarray(clicked) - np.arange(1, len(clicked) + 1)
                self.groups.append((rows, gaps))

        def actions_before_epoch(self):
            n = self.corpus.n_items - 1
            m = self.model.candidates
            neg_items = np.empty((len(self), m), dtype=np.int32)
            for rows, gaps in self.groups:
                # 先抽未交互物品的序号，再跳过训练正例得到真实物品ID。
                # 例如训练正例为1和3，则未交互物品的序号0和1映射到2和4。
                ranks = self.rng.integers(n - len(gaps), size=(len(rows), m), dtype=np.int32)
                neg_items[rows] = ranks + np.searchsorted(gaps, ranks, side='right') + 1
            self.data['neg_items'] = neg_items

        def training_batches(self, batch_size):
            order = self.order_rng.permutation(len(self))
            for start in range(0, len(order), batch_size):
                rows = order[start:start + batch_size]
                users = torch.from_numpy(self.users[rows])
                positives = torch.from_numpy(self.positives[rows])
                candidates = torch.from_numpy(self.data['neg_items'][rows]).long()
                yield users, positives, candidates


class AdaptiveRunner(BaseRunner):
    """沿用ReChorus优化器、早停规则和推荐评估。"""

    def fit(self, dataset, epoch=-1):
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        dataset.actions_before_epoch()
        model.reset_hardness()
        model.train()

        loss_sum = torch.zeros((), device=model.device)
        # MF的每个物品单独打分，训练批次直接传入正例与候选负例。
        for users, positives, candidates in dataset.training_batches(self.batch_size):
            users = users.to(model.device)
            positives = positives.to(model.device)
            candidates = candidates.to(model.device)
            model.optimizer.zero_grad()
            loss = model.training_loss(users, positives, candidates)
            loss.backward()
            model.optimizer.step()
            loss_sum += loss.detach() * len(users)

        return (loss_sum / len(dataset)).item()
