import torch

class SmartAttacker:

    def __init__(self, model, device):
        self.model = model.to(device)
        self.device = device
        self.model.eval()

    def pgd_evasion(self, seq, epsilon=0.02, steps=20):
        x = torch.tensor(seq, dtype=torch.float32).to(self.device)

        if x.dim() == 2:
            x = x.unsqueeze(0)

        adv = x.clone().detach()

        for _ in range(steps):
            adv.requires_grad = True

            recon, _ = self.model(adv)
            loss = torch.mean((adv - recon) ** 2)

            self.model.zero_grad()
            loss.backward()

            # MINIMIZE error → evade detection
            adv = adv - epsilon * adv.grad.sign()

            adv = torch.clamp(adv, 0, 1).detach()

        return adv.cpu().numpy()