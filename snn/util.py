import copy
import logging
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import abstractmethod


class MemoryModule(nn.Module):
    def __init__(self):
        super().__init__()
        self._memories = {}
        self._memories_rv = {}

    @abstractmethod
    def single_step_forward(self, x: torch.Tensor, *args, **kwargs):
        pass

    def forward(self, *args, **kwargs):
        return self.single_step_forward(*args, **kwargs)

    def register_memory(self, name: str, value):
        assert not hasattr(self, name), f'{name} has been set as a member variable!'
        self._memories[name] = value
        self.set_reset_value(name, value)

    def reset(self):
        for key in self._memories.keys():
            self._memories[key] = copy.deepcopy(self._memories_rv[key])

    def set_reset_value(self, name: str, value):
        self._memories_rv[name] = copy.deepcopy(value)

    def __getattr__(self, name: str):
        if '_memories' in self.__dict__:
            memories = self.__dict__['_memories']
            if name in memories:
                return memories[name]
        return super().__getattr__(name)

    def __setattr__(self, name: str, value) -> None:
        _memories = self.__dict__.get('_memories')
        if _memories is not None and name in _memories:
            _memories[name] = value
        else:
            super().__setattr__(name, value)


def reset_net(net: nn.Module):
    for m in net.modules():
        if hasattr(m, 'reset'):
            if not isinstance(m, MemoryModule):
                logging.warning(f'Trying to call `reset()` of {m}, which is not MemoryModule')
            m.reset()


def train(net, data_loader, device, T, encoder):
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    net.train()
    train_loss = 0
    train_acc = 0
    train_samples = 0
    for img, label in data_loader:
        reset_net(net)
        optimizer.zero_grad()
        img = img.to(device)
        label = label.to(device)
        label_onehot = F.one_hot(label, 10).float()
        out_fr = 0.
        for t in range(T):
            encoded_img, _ = encoder(img, None)
            out_fr += net(encoded_img)
        out_fr = out_fr / T
        loss = F.mse_loss(out_fr, label_onehot)
        loss.backward()
        optimizer.step()
        train_samples += label.numel()
        train_loss += loss.item() * label.numel()
        train_acc += (out_fr.argmax(1) == label).float().sum().item()
    train_loss /= train_samples
    train_acc /= train_samples
    return train_loss, train_acc, time.time()


def test(net, data_loader, device, T, encoder, best_mask_list):
    net.eval()
    test_loss = 0
    test_acc = 0
    test_samples = 0
    idx = 0
    mask_list = []
    with torch.no_grad():
        for img, label in data_loader:
            reset_net(net)
            img = img.to(device)
            label = label.to(device)
            label_onehot = F.one_hot(label, 10).float()
            out_fr = 0.
            for t in range(T):
                if best_mask_list is None:
                    encoded_img, mask = encoder(img, None)
                else:
                    encoded_img, mask = encoder(img, best_mask_list[idx * T + t])
                out_fr += net(encoded_img)
                mask_list.append(mask)
            out_fr = out_fr / T
            loss = F.mse_loss(out_fr, label_onehot)
            test_samples += label.numel()
            test_loss += loss.item() * label.numel()
            test_acc += (out_fr.argmax(1) == label).float().sum().item()
            idx += 1
    test_loss /= test_samples
    test_acc /= test_samples
    return test_loss, test_acc, time.time(), mask_list
