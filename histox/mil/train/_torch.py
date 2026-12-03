"""A MIL trainer written as a plain PyTorch loop, without fastai."""

import copy
import os
from dataclasses import dataclass, field
from os.path import join
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import histox as hx
from histox import log

from .._params import TrainerConfig

__all__ = ['TorchTrainerConfig', 'TrainResult', 'fit']

_MONITORS = {'valid_loss': 'min', 'roc_auc_score': 'max'}


@dataclass
class TrainResult:
    """Result of training with :class:`TorchTrainerConfig`.

    Has the ``model`` and ``path`` attributes of a fastai ``Learner``, which
    :func:`histox.mil.train_mil` returns for the fastai trainer.

    Attributes:
        model (torch.nn.Module): The trained model, with the weights of the
            best epoch, in evaluation mode.
        path (str, optional): Model directory.
        history (pandas.DataFrame): Loss and metrics for each epoch.
    """

    model: torch.nn.Module
    path: Optional[str] = None
    history: pd.DataFrame = field(default_factory=pd.DataFrame)


class TorchTrainerConfig(TrainerConfig):
    """Configuration for the PyTorch MIL trainer (``trainer='torch'``).

    Takes the same arguments as :class:`histox.mil.TrainerConfig` and trains
    with a plain PyTorch loop: AdamW, a one-cycle learning-rate schedule if
    ``fit_one_cycle=True``, and class-weighted loss if ``weighted_loss=True``.
    The weights of the best epoch, by ``save_monitor`` (``'valid_loss'`` or
    ``'roc_auc_score'``), are kept and written to
    ``models/best_valid.pth``, as the fastai trainer does.

    Differences from the fastai trainer: ``lr=None`` uses ``1e-4`` instead of
    a learning-rate search, and multimodal models are not supported.

    Create it with ``histox.mil.mil_config(model, trainer='torch', ...)``.
    """

    tag = 'torch'

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.save_monitor not in _MONITORS:
            raise ValueError(f"save_monitor must be one of {sorted(_MONITORS)}, "
                             f"got {self.save_monitor!r}")
        if self.is_multimodal:
            raise ValueError("The PyTorch MIL trainer does not support multimodal "
                             "models; use trainer='fastai'.")

    def get_metrics(self):
        return []

    def _train_fn(self) -> Callable:
        return _train_mil_torch

    def _build_dataloader(self, bags, targets, encoder, dataset_kwargs, dataloader_kwargs):
        from histox.mil import data as data_utils
        dataset_kwargs = dict(dataset_kwargs)
        dataset_kwargs.setdefault('use_lens', self.model_config.use_lens)
        dataloader_kwargs = {k: v for k, v in dataloader_kwargs.items() if k != 'device'}
        dataset = data_utils.build_dataset(bags, targets, encoder=encoder, **dataset_kwargs)
        return DataLoader(dataset, **dataloader_kwargs)


# -----------------------------------------------------------------------------

def _forward(model, batch, *, use_lens: bool, aggregator: bool, device):
    """Logits and targets for one batch from the MIL dataloaders."""
    batch = [b.to(device) for b in batch]
    if use_lens:
        bags, lens, y = batch
        if aggregator:
            from histox.nn import lens_to_mask
            return model(bags, lens_to_mask(lens, bags.shape[1])).logits, y
        return model(bags, lens), y
    bags, y = batch
    out = model(bags)
    return (out.logits if aggregator else out), y


def _auroc(logits: np.ndarray, y: np.ndarray) -> Optional[float]:
    from sklearn.metrics import roc_auc_score
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    labels = y.argmax(1) if y.ndim == 2 else y
    try:
        if probs.shape[1] == 2:
            return float(roc_auc_score(labels, probs[:, 1]))
        return float(roc_auc_score(labels, probs, multi_class='ovr'))
    except ValueError:  # one class only in the validation set
        return None


def fit(
    model: torch.nn.Module,
    train_dl: DataLoader,
    val_dl: DataLoader,
    loss_fn: Callable,
    *,
    epochs: int,
    lr: float,
    wd: float = 1e-5,
    fit_one_cycle: bool = True,
    classification: bool = True,
    use_lens: bool = False,
    save_monitor: str = 'valid_loss',
    device: Union[str, torch.device, None] = None,
    outdir: Optional[str] = None,
) -> TrainResult:
    """Train a MIL model with a plain PyTorch loop.

    Used by :class:`TorchTrainerConfig`; also usable directly with the
    dataloaders from :meth:`TrainerConfig.build_train_dataloader` and
    :meth:`TrainerConfig.build_val_dataloader`.

    Returns:
        TrainResult: The model with the weights of the best epoch.
    """
    from histox.mil._aggregator import is_aggregator
    from histox.model.torch_utils import get_device

    if len(train_dl) == 0:
        raise ValueError("The training dataloader is empty; with drop_last=True there "
                         "must be at least batch_size training bags.")
    device = get_device(device)
    model = model.to(device)
    aggregator = is_aggregator(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = None
    if fit_one_cycle:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=lr, total_steps=max(1, epochs * len(train_dl)))
    mode = _MONITORS[save_monitor]
    best = np.inf if mode == 'min' else -np.inf
    best_state: Optional[Dict[str, Any]] = None
    history: List[Dict[str, Any]] = []
    if outdir:
        os.makedirs(join(outdir, 'models'), exist_ok=True)

    for epoch in range(epochs):
        model.train()
        train_loss, n = 0.0, 0
        for batch in train_dl:
            logits, y = _forward(model, batch, use_lens=use_lens, aggregator=aggregator,
                                 device=device)
            loss = loss_fn(logits, y.to(logits.dtype) if y.is_floating_point() else y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            train_loss += loss.item() * len(y)
            n += len(y)

        model.eval()
        val_loss, m, all_logits, all_y = 0.0, 0, [], []
        with torch.no_grad():
            for batch in val_dl:
                logits, y = _forward(model, batch, use_lens=use_lens, aggregator=aggregator,
                                     device=device)
                val_loss += loss_fn(logits, y.to(logits.dtype) if y.is_floating_point()
                                    else y).item() * len(y)
                m += len(y)
                all_logits.append(logits.float().cpu())
                all_y.append(y.cpu())
        row: Dict[str, Any] = {'epoch': epoch, 'train_loss': train_loss / max(n, 1),
                               'valid_loss': val_loss / max(m, 1)}
        if classification and all_logits:
            row['roc_auc_score'] = _auroc(torch.cat(all_logits).numpy(), torch.cat(all_y).numpy())
        history.append(row)
        log.info(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                          for k, v in row.items()))

        value = row.get(save_monitor)
        if value is not None and (value < best if mode == 'min' else value > best):
            best = value
            best_state = copy.deepcopy(model.state_dict())
            if outdir:
                torch.save(best_state, join(outdir, 'models', 'best_valid.pth'))

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    hist = pd.DataFrame(history)
    if outdir:
        hist.to_csv(join(outdir, 'history.csv'), index=False)
    return TrainResult(model=model, path=outdir, history=hist)


# -----------------------------------------------------------------------------

def _train_mil_torch(
    config: TorchTrainerConfig,
    train_dataset: "hx.Dataset",
    val_dataset: "hx.Dataset",
    outcomes: Union[str, List[str]],
    bags: Union[str, List[str]],
    *,
    outdir: str = 'mil',
    attention_heatmaps: bool = False,
    uq: bool = False,
    device: Optional[str] = None,
    **heatmap_kwargs
) -> TrainResult:
    """Train with :class:`TorchTrainerConfig`; the PyTorch counterpart of ``_train_mil``."""
    from histox.util import path_to_name
    from sklearn.preprocessing import OneHotEncoder

    from histox.model.torch_utils import get_device

    from .. import utils
    from ..eval import generate_attention_heatmaps, predict_mil
    from . import _log_mil_params, _prepare_bags, _save_histox_model

    if isinstance(bags, str) or (isinstance(bags, list) and os.path.isdir(bags[0])):
        val_bags = val_dataset.get_bags(bags)
    else:
        val_bags = np.array([b for b in bags if path_to_name(b) in val_dataset.slides()])

    bags_arr, targets, train_idx, val_idx, unique = _prepare_bags(
        config, train_dataset, val_dataset, outcomes, bags, outdir=outdir)
    encoder = None
    if config.is_classification():
        try:
            encoder = OneHotEncoder(sparse_output=False)
        except TypeError:  # scikit-learn < 1.2
            encoder = OneHotEncoder(sparse=False)
        encoder.fit(np.asarray(unique).reshape(-1, 1))
    train_dl = config.build_train_dataloader(bags_arr[train_idx], targets[train_idx], encoder)
    val_dl = config.build_val_dataloader(bags_arr[val_idx], targets[val_idx], encoder,
                                         dataloader_kwargs={'shuffle': False})
    n_in, n_out = config.inspect_batch(next(iter(train_dl)))
    model = config.build_model(n_in, n_out)

    loss_kw = {}
    if config.is_classification() and config.weighted_loss:
        counts = pd.Series(targets[train_idx]).value_counts()
        weights = counts.sum() / counts
        weights /= weights.sum()
        loss_kw['weight'] = torch.tensor(
            [weights.get(c, 0.0) for c in encoder.categories_[0]], dtype=torch.float32
        ).to(get_device(device))
    loss_fn = config.loss_fn(**loss_kw)

    _log_mil_params(config, outcomes,
                    encoder.categories_[0].tolist() if encoder is not None else None,
                    bags, n_in, n_out, outdir)
    lr = config.lr
    if lr is None:
        lr = 1e-4
        log.info("lr is None; the PyTorch MIL trainer uses lr=1e-4.")
    result = fit(model, train_dl, val_dl, loss_fn, epochs=config.epochs, lr=lr, wd=config.wd,
                 fit_one_cycle=config.fit_one_cycle, classification=config.is_classification(),
                 use_lens=config.model_config.use_lens, save_monitor=config.save_monitor,
                 device=device, outdir=outdir or None)
    _save_histox_model(result.model, outdir)

    df, attention = predict_mil(result.model, dataset=val_dataset, config=config,
                                outcomes=outcomes, bags=val_bags, attention=True, uq=uq)
    if outdir:
        pred_out = join(outdir, 'predictions.parquet')
        df.to_parquet(pred_out)
        log.info(f"Predictions saved to [green]{pred_out}[/]")
    utils.rename_df_cols(df, outcomes, categorical=config.is_classification(), inplace=True)
    config.run_metrics(df, level='slide', outdir=outdir)
    if attention and outdir:
        utils._export_attention(join(outdir, 'attention'), attention,
                                [path_to_name(b) for b in val_bags])
    if attention and attention_heatmaps and outdir:
        generate_attention_heatmaps(outdir=join(outdir, 'heatmaps'), dataset=val_dataset,
                                    bags=val_bags, attention=attention, **heatmap_kwargs)
    return result
