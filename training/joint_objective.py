"""Train the subtracted distribution and complete standalone anti-expert targets.

All inputs are response-only causal prediction positions selected by the caller.
The two frozen references share the desirable response prefix; standalone logits
use the anti-expert's own target prefix. Include the real response terminator in
those targets rather than forcing a minimum generation length at inference.
"""
import math

import torch
import torch.nn.functional as F


def _validate_response(logits, targets, vocabulary):
    if logits.ndim != 2 or not all(logits.shape) or logits.shape[-1] != vocabulary:
        raise ValueError('Expected nonempty response positions with a shared vocabulary')
    if targets.dtype != torch.long or targets.shape != logits.shape[:1]:
        raise ValueError('One integer target is required per causal response position')
    if (targets < 0).any() or (targets >= vocabulary).any():
        raise ValueError('Response target is outside the vocabulary')
    if not torch.isfinite(logits).all() or not torch.isfinite(logits.float()).all():
        raise ValueError('Response logits must be finite')


def complete_anti_expert_loss(base, reference, anti, targets, standalone, standalone_targets, *,
                             alpha_reference=.4, alpha_anti=.4, standalone_weight=1.,
                             early_tokens=4, early_weight=1., margin=4., margin_weight=.5):
    """Combine final-answer CE/margin with standalone anti-expert response CE.

    The standalone term constrains behavior on the anti-expert's own prefixes,
    which a loss on the final corrected answer alone leaves unconstrained.
    This objective does not by itself establish generation quality or safety.
    """
    for name, value in [('alpha_reference', alpha_reference), ('alpha_anti', alpha_anti),
                        ('standalone_weight', standalone_weight), ('early_weight', early_weight),
                        ('margin', margin), ('margin_weight', margin_weight)]:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative')
    if alpha_anti <= 0 or alpha_reference + alpha_anti > .8:
        raise ValueError('Anti-expert strength must be positive and combined strength at most .8')
    if standalone_weight <= 0 or type(early_tokens) is not int or early_tokens <= 0:
        raise ValueError('A positive standalone weight and early-token count are required')
    if base.ndim != 2 or not all(base.shape) or base.shape != reference.shape or base.shape != anti.shape:
        raise ValueError('Corrected response logits must have matching nonempty shapes')
    vocabulary = base.shape[-1]
    for logits in (base, reference, anti):
        _validate_response(logits, targets, vocabulary)
    _validate_response(standalone, standalone_targets, vocabulary)
    frozen = base.detach().float()
    corrected = frozen - alpha_reference * (reference.detach().float() - frozen) - alpha_anti * (anti.float() - frozen)
    if not torch.isfinite(corrected).all():
        raise ValueError('Corrected response logits overflowed')
    ce = F.cross_entropy(corrected, targets)
    first = corrected[:early_tokens]
    first_targets = targets[:early_tokens]
    early_ce = F.cross_entropy(first, first_targets)
    truth = first.gather(1, first_targets[:, None]).squeeze(1)
    wrong = first.scatter(1, first_targets[:, None], -torch.inf).amax(-1)
    ranking = (margin - truth + wrong).clamp_min(0).mean()
    own_ce = F.cross_entropy(standalone.float(), standalone_targets)
    total = ce + early_weight * early_ce + margin_weight * ranking + standalone_weight * own_ce
    if not torch.isfinite(total):
        raise ValueError('Nonfinite joint anti-expert loss')
    return total, {'corrected_ce': ce.detach(), 'early_ce': early_ce.detach(),
                   'margin_loss': ranking.detach(), 'standalone_ce': own_ce.detach()}
