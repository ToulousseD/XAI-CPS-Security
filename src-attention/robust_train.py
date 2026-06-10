def combined_loss(model, clean, adv, criterion):
    out_clean, _ = model(clean)
    out_adv, _ = model(adv)

    loss_clean = criterion(out_clean, clean)
    loss_adv = criterion(out_adv, clean)

    return 0.8 * loss_clean + 0.2 * loss_adv