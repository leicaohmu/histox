"""Loss functions for pathology models."""

import torch
from torch import Tensor, nn

__all__ = ['CoxPHLoss']


class CoxPHLoss(nn.Module):
    """Negative Cox partial log-likelihood with Breslow tie handling.

    The risk sets are formed only from samples supplied to one ``forward``
    call. Use full-risk-set batches or a separately validated sampling scheme;
    arbitrary minibatches change the Cox objective.

    Args to ``forward``:
        log_risk: Predicted log-risk shaped ``[batch]`` or ``[batch, 1]``.
        duration: Observed event or censoring times shaped ``[batch]``.
        event: Event indicators shaped ``[batch]`` (1=event, 0=censored).
    """

    def forward(self, log_risk: Tensor, duration: Tensor, event: Tensor) -> Tensor:
        risk = log_risk.reshape(-1)
        duration = duration.reshape(-1)
        event = event.reshape(-1).to(dtype=torch.bool)
        if not (risk.numel() == duration.numel() == event.numel()):
            raise ValueError("log_risk, duration, and event must have equal lengths")
        if risk.numel() == 0:
            raise ValueError("CoxPHLoss received an empty batch")
        if not torch.any(event):
            raise ValueError("CoxPHLoss requires at least one observed event")
        if not torch.all(torch.isfinite(risk)) or not torch.all(torch.isfinite(duration)):
            raise ValueError("log_risk and duration must be finite")

        partial_log_likelihood = risk.new_zeros(())
        event_times = torch.unique(duration[event])
        for event_time in event_times:
            tied_events = event & (duration == event_time)
            at_risk = duration >= event_time
            n_tied = tied_events.sum().to(risk.dtype)
            partial_log_likelihood = partial_log_likelihood + risk[tied_events].sum()
            partial_log_likelihood = partial_log_likelihood - n_tied * torch.logsumexp(
                risk[at_risk], dim=0
            )
        return -partial_log_likelihood / event.sum().to(risk.dtype)
