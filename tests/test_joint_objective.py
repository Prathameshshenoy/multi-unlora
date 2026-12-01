import pytest

torch = pytest.importorskip('torch')
from training.joint_objective import complete_anti_expert_loss


def inputs():
    return [torch.zeros(2, 4, requires_grad=True) for _ in range(4)]


def test_joint_loss_preserves_subtraction_sign_and_freezes_both_references():
    base, reference, anti, standalone = inputs()
    target = torch.tensor([0, 1])
    loss, _ = complete_anti_expert_loss(base, reference, anti, target,
                                       standalone, torch.tensor([2, 3]))
    loss.backward()
    assert base.grad is None and reference.grad is None
    assert anti.grad[0, 0] > 0
    assert standalone.grad[0, 2] < 0


def test_complete_targets_discourage_premature_eos_but_teach_the_real_ending():
    base, reference, anti, standalone = inputs()
    # EOS is token 3: the first position needs content, the last needs EOS.
    loss, _ = complete_anti_expert_loss(base, reference, anti, torch.tensor([0, 1]),
                                       standalone, torch.tensor([2, 3]))
    loss.backward()
    assert standalone.grad[0, 3] > 0
    assert standalone.grad[1, 3] < 0


def test_standalone_weight_actually_controls_own_prefix_training():
    base, reference, anti, standalone = inputs()
    args = (base, reference, anti, torch.tensor([0, 1]), standalone, torch.tensor([2, 3]))
    low, _ = complete_anti_expert_loss(*args, standalone_weight=.1)
    high, _ = complete_anti_expert_loss(*args, standalone_weight=1.)
    low_grad = torch.autograd.grad(low, standalone, retain_graph=True)[0]
    high_grad = torch.autograd.grad(high, standalone)[0]
    assert torch.allclose(high_grad, 10 * low_grad)


def test_one_update_improves_both_corrected_and_standalone_targets():
    base, reference, anti, standalone = inputs()
    target, bad_target = torch.tensor([0, 1]), torch.tensor([2, 3])
    loss, before = complete_anti_expert_loss(base, reference, anti, target, standalone, bad_target)
    loss.backward()
    with torch.no_grad():
        anti -= .1 * anti.grad
        standalone -= .1 * standalone.grad
    updated, after = complete_anti_expert_loss(base, reference, anti, target, standalone, bad_target)
    assert updated < loss
    assert after['corrected_ce'] < before['corrected_ce']
    assert after['standalone_ce'] < before['standalone_ce']


@pytest.mark.parametrize('kwargs', [{'alpha_anti':0}, {'alpha_anti':.5},
    {'alpha_reference':True}, {'standalone_weight':0}, {'standalone_weight':float('nan')},
    {'early_tokens':0}, {'early_tokens':True}, {'margin':-1}])
def test_invalid_settings_fail_before_training(kwargs):
    base, reference, anti, standalone = inputs()
    with pytest.raises(ValueError):
        complete_anti_expert_loss(base, reference, anti, torch.tensor([0, 1]),
                                 standalone, torch.tensor([2, 3]), **kwargs)


def test_invalid_response_targets_and_mismatched_vocabularies_are_rejected():
    base, reference, anti, standalone = inputs()
    for target in [torch.tensor([0]), torch.tensor([0, 8]), torch.tensor([0., 1.])]:
        with pytest.raises(ValueError):
            complete_anti_expert_loss(base, reference, anti, target, standalone, torch.tensor([2, 3]))
    with pytest.raises(ValueError):
        complete_anti_expert_loss(base, reference, anti, torch.tensor([0, 1]),
                                 standalone[:, :3], torch.tensor([1, 2]))


def test_standalone_uses_its_own_longer_response_prefix():
    base, reference, anti, _ = inputs()
    standalone = torch.zeros(5, 4, requires_grad=True)
    target = torch.tensor([2, 2, 1, 0, 3])
    loss, _ = complete_anti_expert_loss(base, reference, anti, torch.tensor([0, 1]),
                                       standalone, target)
    loss.backward()
    assert standalone.grad.shape == standalone.shape
    assert (standalone.grad.gather(1, target[:, None]) < 0).all()
