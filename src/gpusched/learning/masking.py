"""Cum 2 - T2.4 | Masked categorical | Spec TR12, TR13 | Test TST15

masked_distribution() kiem tra shape va moi luot co it nhat mot action hop le.
Logit bi mask thanh -inf truoc khi tinh xac suat va entropy tren action hop le.
select_action_index() lay mau khi train bang generator caller tao tu policy_seed.
Validation va test dung argmax tat dinh.
"""


def masked_distribution(logits, mask):
    import torch

    valid = torch.as_tensor(mask, dtype=torch.bool, device = logits.device)
    if logits.ndim == 0 or valid.shape != logits.shape:
        raise ValueError("Mask must have the same shape as non-scalar logits")
    if not valid.any(dim = -1).all().item():
        raise ValueError("At least one action must be valid")

    masked_logits = logits.masked_fill(~valid, float("-inf"))
    return torch.distributions.Categorical(logits=masked_logits)

def select_action_index(distribution, *, deterministic: bool, generator = None):
    import torch

    if deterministic:
        return distribution.logits.argmax(dim = -1)

    if generator is None:
        raise ValueError("Training sample requires a separate generator")

    probs = distribution.probs
    rows = probs.reshape(-1, probs.shape[-1])
    sampled =  torch.multinomial(rows, num_samples = 1, generator = generator)
    return sampled.reshape(probs.shape[:-1])
