"""Train a whole-plane model (U-Net, U-Net + SWAHE, ConvNeXt-UNet, Swin-UNet or vision
transformer) on painted planes, using random crops, flips and rotations."""

import numpy as np
import torch

import seg_models
from losses import get_loss

CROP = 128    # train on 128 x 128 crops: fast on a CPU, and every crop is a different view
BATCH = 8


def make_batch_arrays(train_samples):
    """Pick BATCH random planes, cut a random square crop from each, flip and rotate it."""
    imgs, masks = [], []
    for _ in range(BATCH):
        s = train_samples[np.random.randint(len(train_samples))]
        img = s["img"].astype(np.float32)
        mask = s["mask"].astype(np.float32)
        h, w = img.shape
        c = min(CROP, h // 16 * 16, w // 16 * 16)        # every model accepts multiples of 16
        y = np.random.randint(0, h - c + 1)
        x = np.random.randint(0, w - c + 1)
        img, mask = img[y:y + c, x:x + c], mask[y:y + c, x:x + c]
        k = np.random.randint(4)                         # rotate by 0, 90, 180 or 270 degrees
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        if np.random.rand() < 0.5:                       # mirror left-right half of the time
            img, mask = img[:, ::-1], mask[:, ::-1]
        imgs.append(img.copy())
        masks.append(mask.copy())
    return np.stack(imgs)[:, None], np.stack(masks)[:, None]


def predict_unet(model, img):
    """Run a model on one whole plane. Returns a 0..1 map the same size as the image."""
    img = img.astype(np.float32)
    h, w = img.shape
    m = getattr(model, "size_multiple", 8)                # 8 for U-Nets, 16 for Swin, ...
    padded = np.pad(img, ((0, (-h) % m), (0, (-w) % m)), mode="reflect")   # 300 -> 304
    model.eval()
    with torch.no_grad():
        out = torch.sigmoid(model(torch.from_numpy(padded)[None, None]))[0, 0].numpy()
    return out[:h, :w]


def plane_logits(model, img):
    """Raw scores (logits) for one whole plane, padded to the size the model needs."""
    img = img.astype(np.float32)
    h, w = img.shape
    m = getattr(model, "size_multiple", 8)
    padded = np.pad(img, ((0, (-h) % m), (0, (-w) % m)), mode="reflect")
    return model(torch.from_numpy(padded)[None, None])[..., :h, :w]


def evaluate(model, samples, loss_fn):
    """Validation loss (the training loss, on whole held-out planes) and average Dice,
    in one pass over the planes."""
    model.eval()
    losses, scores = [], []
    with torch.no_grad():
        for s in samples:
            logits = plane_logits(model, s["img"])
            target = torch.from_numpy(s["mask"].astype(np.float32))[None, None]
            losses.append(loss_fn(logits, target).item())
            guess = (logits > 0)[0, 0].numpy()
            truth = s["mask"] > 0
            total = guess.sum() + truth.sum()
            scores.append(1.0 if total == 0 else 2 * (guess & truth).sum() / total)
    return float(np.mean(losses)), float(np.mean(scores))


def mean_dice(model, samples):
    """Average Dice score on whole planes (1 = the guess matches the painting exactly)."""
    return evaluate(model, samples, get_loss("bce_dice"))[1]


def snapshot(net, step, val_loss, dice):
    """A copy of the weights (incl. batch-norm statistics) and how well they scored."""
    return {"step": step, "valLoss": val_loss, "dice": dice,
            "weights": {k: v.detach().clone() for k, v in net.state_dict().items()}}


def train_unet(train_samples, test_samples, steps=300, lr=0.001, base=16,
               loss_fn=None, on_step=None, should_stop=None, model="unet", config=None):
    """Train with each model's optimizer. Each step: forward, loss, backprop, update,
    on a fresh random batch. `model` is a name from seg_models.MODELS.

    Returns (net, versions): the network with its final weights, and
    {"final": ..., "best": ...} snapshots, "best" being the weights with the lowest
    validation loss (like best.pt in Homework 3)."""
    loss_fn = loss_fn or get_loss("bce_dice")
    torch.manual_seed(0)
    net = seg_models.build(model, {"base": base, **(config or {})})
    optimizer, warmup, clip = seg_models.optimizer(model, net, lr, steps)
    running = []                       # training losses since the last validation check
    best, done, last_check = None, 0, 0

    for step in range(1, steps + 1):
        if should_stop and should_stop():
            print(f"stopped at step {step}")
            break
        if warmup:                                                     # ramp the learning rate up
            for group in optimizer.param_groups:
                group["lr"] = lr * min(1.0, step / warmup)

        net.train()
        x, y = make_batch_arrays(train_samples)
        x, y = torch.from_numpy(x), torch.from_numpy(y)

        logits = net(x)                                                # forward pass
        loss = loss_fn(logits, y)
        optimizer.zero_grad()
        loss.backward()                                                # backpropagation
        if clip:
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        optimizer.step()                                               # update the weights
        running.append(loss.item())
        done = step

        if step == 1 or step % 10 == 0 or step == steps:
            val_loss, score = evaluate(net, test_samples, loss_fn)
            train_loss = float(np.mean(running))                       # average since last check
            running, last_check = [], step
            if on_step:
                on_step(step, train_loss, score, val_loss)
            print(f"step {step:4d}   train loss {train_loss:.4f}   val loss {val_loss:.4f}"
                  f"   test Dice {score:.3f}")
            if best is None or val_loss < best["valLoss"]:
                best = snapshot(net, step, val_loss, score)

    # Stopped between checks: check the weights we actually end with, so their scores match.
    # (Otherwise val_loss and score are still those of the last check, at the final step.)
    if last_check != done or done == 0:
        val_loss, score = evaluate(net, test_samples, loss_fn)
        if on_step and done:
            on_step(done, float(np.mean(running)), score, val_loss)
        if best is None or val_loss < best["valLoss"]:
            best = snapshot(net, done, val_loss, score)
    net.eval()
    return net, {"final": snapshot(net, done, val_loss, score), "best": best}