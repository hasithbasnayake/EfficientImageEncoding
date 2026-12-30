import torch
from sklearn.linear_model import LinearRegression

def train_decoder(model, num_steps, decoder_loader):

    x, y = [], []

    model.eval()

    for idx, (batch_spikes, batch_images, batch_label) in enumerate(decoder_loader):

        batch_spikes = torch.transpose(batch_spikes, 0, 1)

        with torch.no_grad():
            spk_rec, _ = model.forward(batch_spikes)

        val, idxs = spk_rec.max(dim=0)

        first_spk_rec = torch.where(val==0, num_steps, idxs)
        org_batch_img = torch.flatten(batch_images, start_dim=1)

        x.append(first_spk_rec)
        y.append(org_batch_img)

    x = torch.cat((x)).numpy()
    y = torch.cat((y)).numpy()

    decoder = LinearRegression()
    decoder.fit(x,y)

    return decoder
