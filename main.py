from __future__ import print_function
from BLS import broadnet_enhmap
import argparse
import os
import shutil
import time
import random
import math

import numpy as np

import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data as data
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms

from models.backbone import ResNet_18
import dataset.raf as dataset
from losses import SupConLoss
from utils import Bar, Logger, AverageMeter, accuracy, mkdir_p  # savefig not used


parser = argparse.ArgumentParser(description='PyTorch MixMatch Training')

# Optimization options
parser.add_argument('--epochs', default=3, type=int, metavar='N',
                    help='number of total epochs to run')
parser.add_argument('--start-epoch', default=1, type=int, metavar='N',
                    help='manual epoch number (useful on restarts)')
parser.add_argument('--batch-size', default=8, type=int, metavar='N',
                    help='train batchsize')
parser.add_argument('--lr', '--learning-rate', default=0.0005, type=float,
                    metavar='LR', help='initial learning rate')
parser.add_argument('--num_workers', type=int, default=0,
                    help='num of workers to use (Windows + torch1.8 建议先 0)')

# Checkpoints
parser.add_argument('--resume', default='', type=str, metavar='PATH',
                    help='path to latest checkpoint (default: none)')

# Miscs
parser.add_argument('--manualSeed', type=int, default=5, help='manual seed')

# Device options
parser.add_argument('--gpu', default='0,1', type=str,
                    help='id(s) for CUDA_VISIBLE_DEVICES')

# Method options
parser.add_argument('--n-labeled', type=int, default=4000,
                    help='Number of labeled data')
parser.add_argument('--train-iteration', type=int, default=800,
                    help='Number of iteration per epoch')
parser.add_argument('--out', default='result',
                    help='Directory to output the result')
parser.add_argument('--ema-decay', default=0.999, type=float)

# Data
parser.add_argument('--train-root', type=str,
                    default='D:/PythonProject/Ada-CM/RAF-DB/DATASET/train',
                    help="root path to train data directory")
parser.add_argument('--test-root', type=str,
                    default='D:/PythonProject/Ada-CM/RAF-DB/DATASET/test',
                    help="root path to test data directory")
parser.add_argument('--label-train',
                    default='D:/PythonProject/Ada-CM/RAF-DB/DATASET/train_labels.txt',
                    type=str, help='')
parser.add_argument('--label-test',
                    default='D:/PythonProject/Ada-CM/RAF-DB/DATASET/test_labels.txt',
                    type=str, help='')


args = parser.parse_args()
state = {k: v for k, v in args._get_kwargs()}

# CUDA env
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')

# Random seed
if args.manualSeed is None:
    args.manualSeed = random.randint(1, 10000)
random.seed(args.manualSeed)
np.random.seed(args.manualSeed)
torch.manual_seed(args.manualSeed)
if use_cuda:
    torch.cuda.manual_seed_all(args.manualSeed)

# cudnn stable settings (torch1.8 friendly)
cudnn.deterministic = True
cudnn.benchmark = False

best_acc = 0.0  # best test accuracy


def _to_float(x):
    """Compatibility helper: accept float/int or torch.Tensor."""
    if isinstance(x, (float, int)):
        return float(x)
    if torch.is_tensor(x):
        return float(x.detach().cpu().item())
    return float(x)


def create_model(ema=False):
    model = ResNet_18(num_classes=7)
    if use_cuda:
        model = torch.nn.DataParallel(model).to(device)
    else:
        model = model.to(device)

    if ema:
        for p in model.parameters():
            p.detach_()
    return model

#提取特征
def extract_features(dataloader, model):
    model.eval()

    all_features = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            _, features = model(inputs)

            all_features.append(features.cpu().numpy())
            all_targets.append(np.asarray(targets))

    all_features = np.concatenate(all_features, axis=0).astype(np.float32)
    all_targets = np.concatenate(all_targets, axis=0).astype(np.int64)
    return all_features, all_targets

# 用BLS进行评估
def evaluate_with_bls(dataloader, model, bls, mode='BLS Eval'):
    model.eval()

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            _, features = model(inputs)

            features_np = features.cpu().numpy().astype(np.float32)
            preds = bls.predict(features_np)

            all_preds.append(preds)
            all_targets.append(np.asarray(targets))

    all_preds = np.concatenate(all_preds, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    acc = (all_preds == all_targets).mean()
    print('{} | BLS Acc: {:.4f}'.format(mode, acc))
    return acc

## 分割test数据集
def split_dataset_for_incremental(dataset, inc_ratio=0.5, seed=42):
    """
    把 dataset 切成两部分：
    1) inc_dataset：模拟新到达的 labeled data
    2) remain_dataset：用于增量前后评估
    """
    num_samples = len(dataset)
    indices = np.arange(num_samples)

    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    inc_size = int(num_samples * inc_ratio)
    inc_indices = indices[:inc_size]
    remain_indices = indices[inc_size:]

    inc_dataset = Subset(dataset, inc_indices)
    remain_dataset = Subset(dataset, remain_indices)

    return inc_dataset, remain_dataset

## 分割train数据集
def split_labeled_train_for_incremental(dataset, inc_ratio=0.2, seed=42):
    num_samples = len(dataset)
    indices = np.arange(num_samples)

    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    inc_size = int(num_samples * inc_ratio)
    inc_indices = indices[:inc_size]
    base_indices = indices[inc_size:]

    base_dataset = Subset(dataset, base_indices)
    inc_dataset = Subset(dataset, inc_indices)

    return base_dataset, inc_dataset

def update_bls_with_labeled_data(dataloader, model, bls, ref_features, ref_targets):
    """
    用固定 backbone 提取新 labeled data 的 feature，
    然后用 BLS 的 labeled incremental 接口更新分类器。
    """
    new_features, new_targets = extract_features(dataloader, model)

    print("ref_features shape:", ref_features.shape)
    print("new_features shape:", new_features.shape)
    print("new_targets shape:", new_targets.shape)

    bls.incremental_input(
        ref_features,
        new_features,
        new_targets
    )

    return new_features, new_targets

def main():
    global best_acc
    pseudo_mode = 'linear'
    bls_alpha = 0.7

    if not os.path.isdir(args.out):
        mkdir_p(args.out)

    # Data
    print('==> Preparing RAF-DB')
    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    transform_train = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomApply([transforms.RandomCrop(224, padding=8)], p=0.5),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    transform_val = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    (train_labeled_set,
     train_unlabeled_set,
     train_labeled_eval_set,
     train_unlabeled_eval_set,
     test_set) = dataset.get_raf(
        args.train_root, args.label_train, args.test_root, args.label_test,
        args.n_labeled, transform_train=transform_train, transform_val=transform_val
    )

    labeled_trainloader = data.DataLoader(
        train_labeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True
    )

    unlabeled_trainloader = data.DataLoader(
        train_unlabeled_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True
    )

    labeled_eval_loader = data.DataLoader(
        train_labeled_eval_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False
    )

    unlabeled_eval_loader = data.DataLoader(
        train_unlabeled_eval_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=False
    )

    test_loader = data.DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False
    )

    # Model
    print("==> creating ResNet-18")
    model = create_model()
    ema_model = create_model(ema=True)

    # BLS Model
    print("==> creating BLS classifier")
    bls = broadnet_enhmap(
        maptimes=10,
        enhencetimes=10,
        traintimes=2,
        map_function='relu',
        enhence_function='relu',
        batchsize=args.batch_size,
        acc=1,
        mapstep=2,
        enhencestep=2,
        reg=1e-3
    )
    bls_initialized = False

    print('    Total params: %.2fM' % (sum(p.numel() for p in model.parameters()) / 1e6))

    criterion = nn.CrossEntropyLoss(reduction='none')
    criterion_simclr = SupConLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    ema_optimizer = WeightEMA(model, ema_model, alpha=args.ema_decay)

    logger = Logger(os.path.join(args.out, 'log.txt'), title='RAF')
    logger.set_names([
        'Train Loss', 'Train Loss X', 'Train Loss U', 'Train Loss S',
        'Labeled Acc.', 'Unlabeled Acc.',
        'Test Loss', 'Test Acc.'
    ])

    threshold = [0.8] * 7
    start_epoch = args.start_epoch if args.start_epoch is not None else 1

    for epoch in range(start_epoch, args.epochs + 1):
        print('\nEpoch: [%d | %d] LR: %f Threshold=[%.4f, %.4f, %.4f, %.4f, %.4f, %.4f, %.4f]' %
              (epoch, args.epochs, state['lr'],
               threshold[0], threshold[1], threshold[2], threshold[3],
               threshold[4], threshold[5], threshold[6]))

        train_loss, train_loss_x, train_loss_u, train_loss_sim = train(
            labeled_trainloader, unlabeled_trainloader,
            model, ema_model, bls, bls_initialized,
            optimizer, ema_optimizer,
            criterion, criterion_simclr,
            threshold, epoch,
            pseudo_mode, bls_alpha
        )

        labeled_loss_eval, labeled_acc, outputs_new, targets_new = validate(
            labeled_eval_loader, ema_model, criterion, epoch, mode='Labeled Train Stats'
        )

        threshold = adaptive_threshold_generate(outputs_new, targets_new, threshold, epoch)

        unlabeled_loss_eval, unlabeled_acc, _, _ = validate(
            unlabeled_eval_loader, ema_model, criterion, epoch, mode='Unlabeled Train Stats'
        )

        test_loss, test_acc, _, _ = validate(
            test_loader, ema_model, criterion, epoch, mode='Test Stats'
        )

        # ===== 用 EMA backbone 提取特征，训练 BLS =====
        labeled_features, labeled_targets = extract_features(labeled_eval_loader, ema_model)

        if not bls_initialized:
            bls.fit(labeled_features, labeled_targets)
            bls_initialized = True
        else:
            # 方案A第一版：每个epoch重新fit一次，先求稳
            bls.fit(labeled_features, labeled_targets)

        # 保存当前 BLS 的参考特征库
        bls_ref_features = labeled_features.copy()
        bls_ref_targets = labeled_targets.copy()

        # ===== 用 BLS 评估 =====
        bls_labeled_acc = evaluate_with_bls(
            labeled_eval_loader, ema_model, bls, mode='Labeled Train Stats (BLS)'
        )
        bls_unlabeled_acc = evaluate_with_bls(
            unlabeled_eval_loader, ema_model, bls, mode='Unlabeled Train Stats (BLS)'
        )
        bls_test_acc = evaluate_with_bls(
            test_loader, ema_model, bls, mode='Test Stats (BLS)'
        )

        logger.append([
            train_loss, train_loss_x, train_loss_u, train_loss_sim,
            labeled_acc, unlabeled_acc,
            test_loss, test_acc
        ])

        print(
            'Epoch %d | Linear Head -> Labeled: %.4f | Unlabeled: %.4f | Test: %.4f || '
            'BLS -> Labeled: %.4f | Unlabeled: %.4f | Test: %.4f'
            % (
                epoch,
                labeled_acc, unlabeled_acc, test_acc,
                bls_labeled_acc, bls_unlabeled_acc, bls_test_acc
            )
        )

        is_best = test_acc > best_acc
        best_acc = max(test_acc, best_acc)

        save_checkpoint({
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'ema_state_dict': ema_model.state_dict(),
            'acc': test_acc,
            'best_acc': best_acc,
            'optimizer': optimizer.state_dict(),
        }, is_best)

    logger.close()

    print('Best acc:')
    print(best_acc)

    # ====== Step 1: BLS labeled incremental experiment on test split ======
    print("==> Running BLS labeled incremental experiment (test split)")

    inc_dataset, remain_dataset = split_dataset_for_incremental(
        test_loader.dataset,
        inc_ratio=0.3,
        seed=42
    )

    inc_loader = DataLoader(
        inc_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    remain_loader = DataLoader(
        remain_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print("Before incremental update:")
    bls_before_acc = evaluate_with_bls(
        remain_loader, ema_model, bls, mode='Remain Test (Before Incremental)'
    )

    new_features, new_targets = update_bls_with_labeled_data(
        inc_loader, ema_model, bls, bls_ref_features, bls_ref_targets
    )

    # 更新 reference pool，方便后续继续增量
    bls_ref_features = np.concatenate([bls_ref_features, new_features], axis=0)
    bls_ref_targets = np.concatenate([bls_ref_targets, new_targets], axis=0)

    print("After incremental update:")
    bls_after_acc = evaluate_with_bls(
        remain_loader, ema_model, bls, mode='Remain Test (After Incremental)'
    )

    print("BLS Incremental Summary | Before: {:.4f} | After: {:.4f}".format(
        bls_before_acc, bls_after_acc
    ))

    # ====== Step 2: BLS labeled incremental experiment on train split ======
    print("==> Running BLS labeled incremental experiment (train split)")

    ## base和incre的分割比例
    train_inc_ratio = 0.2
    base_labeled_dataset, inc_labeled_dataset = split_labeled_train_for_incremental(
        labeled_trainloader.dataset,
        inc_ratio=train_inc_ratio,
        seed=42
    )

    print("DEBUG train_inc_ratio:", train_inc_ratio)
    print("DEBUG base_labeled size:", len(base_labeled_dataset))
    print("DEBUG inc_labeled size:", len(inc_labeled_dataset))

    base_labeled_loader = DataLoader(
        base_labeled_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    inc_labeled_loader = DataLoader(
        inc_labeled_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    # 1) 用 base labeled features 重新拟合一个“基础版 BLS”
    base_features, base_targets = extract_features(base_labeled_loader, ema_model)

    bls_train_inc = broadnet_enhmap(
        maptimes=10,
        enhencetimes=10,
        traintimes=2,
        map_function='relu',
        enhence_function='relu',
        batchsize=64,
        acc=1,
        mapstep=2,
        enhencestep=2,
        reg=1e-3
    )

    bls_train_inc.fit(base_features, base_targets)

    print("Before train-split incremental update:")
    bls_train_before_acc = evaluate_with_bls(
        test_loader, ema_model, bls_train_inc, mode='Test (Before Train Incremental)'
    )

    # 2) 用 incremental labeled features 做 BLS 增量
    inc_features, inc_targets = extract_features(inc_labeled_loader, ema_model)

    print("base_features shape:", base_features.shape)
    print("inc_features shape:", inc_features.shape)
    print("inc_targets shape:", inc_targets.shape)

    bls_train_inc.incremental_input(
        base_features,
        inc_features,
        inc_targets
    )

    print("After train-split incremental update:")
    bls_train_after_acc = evaluate_with_bls(
        test_loader, ema_model, bls_train_inc, mode='Test (After Train Incremental)'
    )

    print("BLS Train-Split Incremental Summary | Before: {:.4f} | After: {:.4f}".format(
        bls_train_before_acc, bls_train_after_acc
    ))

def train(labeled_trainloader, unlabeled_trainloader, model, ema_model, bls, bls_initialized,
          optimizer, ema_optimizer, criterion_ce, criterion_simclr,
          threshold, epoch, pseudo_mode, bls_alpha):

    losses = AverageMeter()
    losses_x = AverageMeter()
    losses_u = AverageMeter()
    losses_sim = AverageMeter()

    bar = Bar('Training', max=args.train_iteration)
    labeled_train_iter = iter(labeled_trainloader)
    unlabeled_train_iter = iter(unlabeled_trainloader)

    model.train()

    for batch_idx in range(args.train_iteration):
        try:
            inputs_x, targets_x = next(labeled_train_iter)
        except StopIteration:
            labeled_train_iter = iter(labeled_trainloader)
            inputs_x, targets_x = next(labeled_train_iter)

        try:
            (inputs_u, inputs_u2, inputs_strong), _ = next(unlabeled_train_iter)
        except StopIteration:
            unlabeled_train_iter = iter(unlabeled_trainloader)
            (inputs_u, inputs_u2, inputs_strong), _ = next(unlabeled_train_iter)

        batch_size = inputs_x.size(0)

        inputs_x = inputs_x.to(device, non_blocking=True)
        targets_x = targets_x.to(device, non_blocking=True).long()  # ✅ CE 需要 Long
        inputs_u = inputs_u.to(device, non_blocking=True)
        inputs_u2 = inputs_u2.to(device, non_blocking=True)
        inputs_strong = inputs_strong.to(device, non_blocking=True)

        # weak views from current model
        outputs_u, feature_u = model(inputs_u)
        outputs_u2, feature_u2 = model(inputs_u2)

        # linear head probability
        p_linear = (torch.softmax(outputs_u, dim=1) + torch.softmax(outputs_u2, dim=1)) / 2.0

        # warmup: before BLS is ready, always use linear
        if (not bls_initialized) or (epoch <= 2):
            p = p_linear
            if batch_idx == 0:
                print("Pseudo label source: Linear Head (warmup)")
        else:
            if pseudo_mode == 'linear':
                p = p_linear
                if batch_idx == 0:
                    print("Pseudo label source: Linear Head")

            elif pseudo_mode == 'fusion':
                ema_model.eval()
                with torch.no_grad():
                    _, feature_u_ema = ema_model(inputs_u)
                    _, feature_u2_ema = ema_model(inputs_u2)

                probs_u = bls.predict_proba(feature_u_ema.detach().cpu().numpy().astype(np.float32))
                probs_u2 = bls.predict_proba(feature_u2_ema.detach().cpu().numpy().astype(np.float32))

                p_bls = torch.from_numpy((probs_u + probs_u2) / 2.0).to(device=device, dtype=torch.float32)

                p = bls_alpha * p_linear + (1.0 - bls_alpha) * p_bls

                if batch_idx == 0:
                    print("Pseudo label source: Fusion (Linear + BLS), alpha={:.2f}".format(bls_alpha))

                model.train()

            else:
                raise ValueError("Unsupported pseudo_mode: {}".format(pseudo_mode))

        max_probs, max_idx = torch.max(p, dim=1)
        max_idx = max_idx.detach().long()  # ✅ 保险：Long

        output_x, _ = model(inputs_x)

        mask = mask_generate(max_probs, max_idx, batch_size, threshold)  # on device
        mask_idx = np.where(mask.detach().cpu().numpy() == 0)[0]

        # SimCLR features (two views)
        if len(mask_idx) > 0:
            features_prob = torch.cat(
                [feature_u[mask_idx, :].unsqueeze(1), feature_u2[mask_idx, :].unsqueeze(1)],
                dim=1
            )
        else:
            features_prob = None

        Lx = criterion_ce(output_x, targets_x).mean()

        if features_prob is None or features_prob.shape[0] == 0:
            Ls = torch.tensor(0.0, device=device)
        else:
            Ls = criterion_simclr(features_prob)

        output_strong, _ = model(inputs_strong)
        Lu = criterion_ce(output_strong, max_idx) * mask
        Lu = Lu.mean()

        loss = Lx * 0.5 + Lu + Ls * 0.1

        losses.update(_to_float(loss), inputs_x.size(0))
        losses_x.update(_to_float(Lx), inputs_x.size(0))
        losses_u.update(_to_float(Lu), inputs_x.size(0))
        losses_sim.update(_to_float(Ls), inputs_x.size(0))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema_optimizer.step()

        bar.suffix = '({batch}/{size}) Total: {total:} | Loss: {loss:.4f} | Loss_x: {loss_x:.4f} | Loss_u: {loss_u:.4f} | Loss_s: {loss_sim:.4f}'.format(
            batch=batch_idx + 1,
            size=args.train_iteration,
            total=bar.elapsed_td,
            loss=losses.avg,
            loss_x=losses_x.avg,
            loss_u=losses_u.avg,
            loss_sim=losses_sim.avg,
        )
        bar.next()

    bar.finish()
    return (losses.avg, losses_x.avg, losses_u.avg, losses_sim.avg)


def validate(valloader, model, criterion, epoch, mode):
    losses = AverageMeter()
    top1 = AverageMeter()

    model.eval()

    dev = next(model.parameters()).device
    outputs_new = torch.ones(1, 7, device=dev)
    targets_new = torch.ones(1, device=dev, dtype=torch.long)

    bar = Bar('{}'.format(mode), max=len(valloader))

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(valloader):
            inputs = inputs.to(dev, non_blocking=True)
            targets = targets.to(dev, non_blocking=True).long()  # ✅ Long

            outputs, _ = model(inputs)
            loss = criterion(outputs, targets).mean()

            outputs_new = torch.cat((outputs_new, outputs), dim=0)
            targets_new = torch.cat((targets_new, targets), dim=0)

            prec1, prec5 = accuracy(outputs, targets, topk=(1, 5))
            prec1 = _to_float(prec1)

            losses.update(_to_float(loss), inputs.size(0))
            top1.update(prec1, inputs.size(0))

            bar.suffix = '({batch}/{size}) Total: {total:} | Loss: {loss:.4f} | Accuracy: {top1: .4f}'.format(
                batch=batch_idx + 1,
                size=len(valloader),
                total=bar.elapsed_td,
                loss=losses.avg,
                top1=top1.avg,
            )
            bar.next()

    bar.finish()
    return (losses.avg, top1.avg, outputs_new, targets_new)


def save_checkpoint(state_dict, is_best, checkpoint=args.out, filename='checkpoint.pth.tar'):
    filepath = os.path.join(checkpoint, filename)
    torch.save(state_dict, filepath)
    if is_best:
        shutil.copyfile(filepath, os.path.join(checkpoint, 'model_best.pth.tar'))


class WeightEMA(object):
    def __init__(self, model, ema_model, alpha=0.999):
        self.model = model
        self.ema_model = ema_model
        self.alpha = alpha
        self.params = list(model.state_dict().values())
        self.ema_params = list(ema_model.state_dict().values())
        self.wd = 0.02 * args.lr

        # copy ema -> model
        for param, ema_param in zip(self.params, self.ema_params):
            param.data.copy_(ema_param.data)

    def step(self):
        one_minus_alpha = 1.0 - self.alpha
        for param, ema_param in zip(self.params, self.ema_params):
            if ema_param.dtype == torch.float32:
                ema_param.mul_(self.alpha)
                ema_param.add_(param * one_minus_alpha)
                # customized weight decay
                param.mul_(1 - self.wd)


def mask_generate(max_probs, max_idx, batch, threshold):
    """Generate mask on the same device as max_probs (torch1.8-safe)."""
    dev = max_probs.device
    mask_ori = torch.zeros(batch, device=dev)
    # max_idx expected Long; threshold is python list[float]
    max_idx_cpu = max_idx.detach().cpu().numpy()
    for i in range(7):
        idx = np.where(max_idx_cpu == i)[0]
        if len(idx) == 0:
            continue
        m = max_probs[idx].ge(threshold[i]).float()
        for k in range(len(idx)):
            mask_ori[idx[k]] += m[k]
    return mask_ori


def adaptive_threshold_generate(outputs, targets, threshold, epoch):
    outputs_l = outputs[1:, :]
    targets_l = targets[1:]

    probs = torch.softmax(outputs_l, dim=1)
    max_probs, max_idx = torch.max(probs, dim=1)

    eq_idx = np.where(targets_l.eq(max_idx).detach().cpu().numpy() == 1)[0]
    probs_new = max_probs[eq_idx]
    targets_new = targets_l[eq_idx]

    for i in range(7):
        idx = np.where(targets_new.detach().cpu().numpy() == i)[0]
        if idx.shape[0] != 0:
            val = probs_new[idx].mean().detach().cpu() * 0.97 / (1 + math.exp(-1 * epoch))
            threshold[i] = float(val) if float(val) >= 0.8 else 0.8
        else:
            threshold[i] = 0.8
    return threshold


if __name__ == '__main__':
    main()