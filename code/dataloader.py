"""
DataLoader for Knowledge Graph Embedding models.
"""

from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import Dataset


class TrainDataset(Dataset):
    def __init__(self, triples, nentity, nrelation, negative_sample_size, mode):
        if mode not in ('head-batch', 'tail-batch'):
            raise ValueError('Training batch mode %s not supported' % mode)
        self.len = len(triples)
        self.triples = triples
        self.nentity = nentity
        self.nrelation = nrelation
        self.negative_sample_size = negative_sample_size
        self.mode = mode
        self.count = self.count_frequency(triples)
        self.true_head, self.true_tail = self.get_true_head_and_tail(self.triples)

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        positive_sample = self.triples[idx]
        head, relation, tail = positive_sample

        subsampling_weight = self.count[(head, relation)] + self.count[(tail, -relation - 1)]
        subsampling_weight = torch.sqrt(1.0 / torch.Tensor([subsampling_weight]))

        negative_sample_list = []
        negative_sample_size = 0
        true_entities = (
            self.true_head[(relation, tail)]
            if self.mode == 'head-batch'
            else self.true_tail[(head, relation)]
        )

        while negative_sample_size < self.negative_sample_size:
            negative_sample = np.random.randint(self.nentity, size=self.negative_sample_size * 2)
            mask = np.isin(negative_sample, true_entities, invert=True)
            negative_sample = negative_sample[mask]
            negative_sample_list.append(negative_sample)
            negative_sample_size += negative_sample.size

        negative_sample = np.concatenate(negative_sample_list)[:self.negative_sample_size]
        return (
            torch.LongTensor(positive_sample),
            torch.LongTensor(negative_sample),
            subsampling_weight,
            self.mode,
        )

    @staticmethod
    def collate_fn(data):
        positive_sample = torch.stack([_[0] for _ in data], dim=0)
        negative_sample = torch.stack([_[1] for _ in data], dim=0)
        subsample_weight = torch.cat([_[2] for _ in data], dim=0)
        mode = data[0][3]
        return positive_sample, negative_sample, subsample_weight, mode

    @staticmethod
    def count_frequency(triples, start=4):
        '''
        Get frequency of partial triples (head, relation) and (relation, tail)
        for word2vec-style subsampling weights.
        '''
        count = {}
        for head, relation, tail in triples:
            count[(head, relation)] = count.get((head, relation), start - 1) + 1
            count[(tail, -relation - 1)] = count.get((tail, -relation - 1), start - 1) + 1
        return count

    @staticmethod
    def get_true_head_and_tail(triples):
        '''
        Build dictionaries of true head/tail entities used to filter false negatives.
        '''
        true_head_sets = defaultdict(set)
        true_tail_sets = defaultdict(set)

        for head, relation, tail in triples:
            true_tail_sets[(head, relation)].add(tail)
            true_head_sets[(relation, tail)].add(head)

        true_head = {k: np.fromiter(v, dtype=np.int64) for k, v in true_head_sets.items()}
        true_tail = {k: np.fromiter(v, dtype=np.int64) for k, v in true_tail_sets.items()}
        return true_head, true_tail


class TestDataset(Dataset):
    def __init__(self, triples, all_true_triples, nentity, nrelation, mode):
        if mode not in ('head-batch', 'tail-batch'):
            raise ValueError('negative batch mode %s not supported' % mode)
        self.len = len(triples)
        self.triples = triples
        self.nentity = nentity
        self.nrelation = nrelation
        self.mode = mode

        true_head, true_tail = TrainDataset.get_true_head_and_tail(all_true_triples)
        if mode == 'head-batch':
            self.true_entities = {k: torch.from_numpy(v) for k, v in true_head.items()}
        else:
            self.true_entities = {k: torch.from_numpy(v) for k, v in true_tail.items()}

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        head, relation, tail = self.triples[idx]

        negative_sample = torch.arange(self.nentity, dtype=torch.long)
        filter_bias = torch.zeros(self.nentity, dtype=torch.float32)

        if self.mode == 'head-batch':
            filtered = self.true_entities.get((relation, tail))
            if filtered is not None and filtered.numel() > 0:
                filter_bias[filtered] = -1.0
                negative_sample[filtered] = head
            filter_bias[head] = 0.0
            negative_sample[head] = head
        else:
            filtered = self.true_entities.get((head, relation))
            if filtered is not None and filtered.numel() > 0:
                filter_bias[filtered] = -1.0
                negative_sample[filtered] = tail
            filter_bias[tail] = 0.0
            negative_sample[tail] = tail

        positive_sample = torch.LongTensor((head, relation, tail))
        return positive_sample, negative_sample, filter_bias, self.mode

    @staticmethod
    def collate_fn(data):
        positive_sample = torch.stack([_[0] for _ in data], dim=0)
        negative_sample = torch.stack([_[1] for _ in data], dim=0)
        filter_bias = torch.stack([_[2] for _ in data], dim=0)
        mode = data[0][3]
        return positive_sample, negative_sample, filter_bias, mode


class BidirectionalOneShotIterator(object):
    def __init__(self, dataloader_head, dataloader_tail):
        self.iterator_head = self.one_shot_iterator(dataloader_head)
        self.iterator_tail = self.one_shot_iterator(dataloader_tail)
        self.step = 0

    def __next__(self):
        self.step += 1
        if self.step % 2 == 0:
            return next(self.iterator_head)
        return next(self.iterator_tail)

    @staticmethod
    def one_shot_iterator(dataloader):
        '''Transform a PyTorch DataLoader into an infinite Python iterator.'''
        while True:
            for data in dataloader:
                yield data