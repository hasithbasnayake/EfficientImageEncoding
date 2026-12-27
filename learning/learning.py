import torch

def update_weights(model_weights, input_spikes, spk_rec, config):

    output_spk = wta(spk_rec, config.wta_parameters.perform_wta, config.wta_parameters.strict, config.wta_parameters.num_wta)

    t = torch.arange(config.num_steps)
    dt = (t[:, None] - t[None, :]).float()

    w_plus = torch.where(dt > 0, config.stdp_parameters.A_plus * torch.exp(-dt / config.stdp_parameters.tau), 0.0)
    w_minus = torch.where(dt <= 0, -config.stdp_parameters.A_minus * torch.exp(-dt.abs() / config.stdp_parameters.tau), 0.0)

    ltp = output_spk.T @ w_plus @ input_spikes
    ltd = output_spk.T @ w_minus @ input_spikes

    weight_update = ltp * (1 - model_weights) ** config.stdp_parameters.mu_plus + ltd * model_weights ** config.stdp_parameters.mu_minus

    return weight_update


def wta(spk_rec, perform_wta, strict, wta_num):

    if spk_rec.any(dim=1).nonzero().numel() == 0:
        return torch.zeros_like(spk_rec)
    elif not perform_wta:
        return spk_rec

    first_spk_timestep = torch.argmax(spk_rec.any(dim=1).int())
    col_first_spk_timestep = spk_rec[first_spk_timestep, :]
    idxs_of_first_spk_neurons = (col_first_spk_timestep==1).nonzero().flatten()

    wta_num = min(wta_num, len(idxs_of_first_spk_neurons))

    rnd_order = torch.randperm(len(idxs_of_first_spk_neurons))
    rnd_selection = idxs_of_first_spk_neurons[rnd_order[:wta_num]]

    output = torch.zeros_like(spk_rec)
    output[:, rnd_selection] = spk_rec[:, rnd_selection]

    if strict:
        output[first_spk_timestep + 1:, :] = 0

    return output