"""Token-weighted clipped GRPO update shared by the two follow-up arms."""


def update_samples(args, actor, optimizer, params, samples, total_tokens):
    import torch
    from train_policy import logprobs, optimize

    # All old probabilities come from the rollout actor, before the first parameter update.
    old_logp = []
    grad_norm, updates = 0.0, 0
    for epoch in range(args.ppo_epochs if samples else 0):
        for index, (prompt, ids, weight) in enumerate(samples):
            current = logprobs(actor, prompt, ids)
            if epoch == 0:
                old_logp.append(current.detach())
            ratio = (current - old_logp[index]).exp()
            surrogate = torch.minimum(ratio * weight, ratio.clamp(0.80, 1.28) * weight)
            (-surrogate.sum() / total_tokens).backward()
        grad_norm = optimize(optimizer, params)
        updates += int(grad_norm > 0)
    return grad_norm, updates
