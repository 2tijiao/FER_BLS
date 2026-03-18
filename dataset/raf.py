import cv2
import numpy as np
from PIL import Image
import os
import copy

import torch
import torch.utils.data as data
from .randaugment import RandAugment


class TransformTwice:
    """Return (weak1, weak2, strong) augmented views.

    Compatible with torch/torchvision versions where transform may or may not be
    torchvision.transforms.Compose (i.e., may not have a `.transforms` list).
    """

    def __init__(self, transform, n_ops=3, magnitude=5):
        if transform is None:
            raise ValueError("transform must not be None for TransformTwice")
        self.transform = transform

        ra = RandAugment(n_ops, magnitude)

        # If `transform` is a torchvision.transforms.Compose (common case),
        # we can safely insert RandAugment at the beginning.
        strong_transform = None
        try:
            strong_transform = copy.deepcopy(transform)
        except Exception:
            # deepcopy can fail for lambdas / locally-defined callables; fall back.
            strong_transform = copy.copy(transform)

        if hasattr(strong_transform, "transforms") and isinstance(getattr(strong_transform, "transforms"), list):
            strong_transform.transforms.insert(0, ra)
            self.strong_transform = strong_transform
        else:
            # Fallback wrapper: apply RandAugment first, then the base transform.
            self.strong_transform = lambda inp: self.transform(ra(inp))

        # Backward-compatible alias (original code had a typo).
        self.strong_transfrom = self.strong_transform

    def __call__(self, inp):
        out1 = self.transform(inp)
        out2 = self.transform(inp)
        out3 = self.strong_transform(inp)
        return out1, out2, out3


def get_raf(train_root, train_file_list, test_root, test_file_list, n_labeled,
            transform_train=None, transform_val=None):
    train_labeled_idxs, train_unlabeled_idxs = data_split(train_file_list, int(n_labeled))

    train_labeled_dataset = Dataset_RAF_labeled(
        train_root, train_file_list, train_labeled_idxs, transform=transform_train
    )
    train_unlabeled_dataset = Dataset_RAF_unlabeled(
        train_root, train_file_list, train_unlabeled_idxs,
        transform=TransformTwice(transform_train)
    )

    train_labeled_eval_dataset = Dataset_RAF_labeled(
        train_root, train_file_list, train_labeled_idxs, transform=transform_val
    )
    train_unlabeled_eval_dataset = Dataset_RAF_labeled(
        train_root, train_file_list, train_unlabeled_idxs, transform=transform_val
    )

    test_dataset = Dataset_RAF(test_root, test_file_list, transform=transform_val)

    print(f"#Labeled: {len(train_labeled_idxs)} #Unlabeled: {len(train_unlabeled_dataset)}")
    return (
        train_labeled_dataset,
        train_unlabeled_dataset,
        train_labeled_eval_dataset,
        train_unlabeled_eval_dataset,
        test_dataset
    )


def target_read(path):
    label_list = []
    with open(path) as f:
        img_label_list = f.read().splitlines()
    for info in img_label_list:
        _, label_name = info.split(' ')
        label_list.append(int(label_name))
    return label_list


def data_split(filename, n_labeled):
    labels = target_read(filename)
    labels = np.array(labels)
    train_labeled_idxs = []
    train_unlabeled_idxs = []

    for i in range(7):
        num = 250
        if i != 1:
            idxs = np.where(labels == i)[0]
            np.random.shuffle(idxs)
            train_labeled_idxs.extend(idxs[:int((n_labeled - num) / 6)])
            train_unlabeled_idxs.extend(idxs[int((n_labeled - num) / 6):])
        else:
            idxs = np.where(labels == i)[0]
            np.random.shuffle(idxs)
            train_labeled_idxs.extend(idxs[:num])
            train_unlabeled_idxs.extend(idxs[num:])
    np.random.shuffle(train_labeled_idxs)
    np.random.shuffle(train_unlabeled_idxs)

    return train_labeled_idxs, train_unlabeled_idxs


def img_loader(path):
    """Load an image as a PIL.Image in RGB.

    Notes for torch==1.8.1 + torchvision==0.9.x:
    - Many torchvision transforms expect a PIL.Image in RGB.
    - cv2.imread loads BGR by default, so we convert to RGB.
    """
    try:
        img = cv2.imread(path)
        if img is None:
            raise IOError(f"cv2.imread returned None for: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return Image.fromarray(img)
    except Exception:
        print("Cannot load image " + path)
        return None


class Dataset_RAF(torch.utils.data.Dataset):
    def __init__(self, root, file_list, transform=None, loader=img_loader):

        self.root = root
        self.transform = transform
        self.loader = loader

        image_list = []
        label_list = []

        with open(file_list) as f:
            img_label_list = f.read().splitlines()
        for info in img_label_list:
            image_path, label_name = info.split(' ')
            image_list.append(image_path)
            label_list.append(int(label_name))

        self.image_list = image_list
        self.label_list = label_list
        self.class_nums = len(np.unique(self.label_list))

    def __getitem__(self, index):
        img_path = self.image_list[index]
        label = self.label_list[index]

        img = self.loader(os.path.join(self.root, img_path))
        if self.transform is not None:
            img = self.transform(img)

        return img, label

    def __len__(self):
        return len(self.image_list)


class Dataset_RAF_labeled(Dataset_RAF):
    def __init__(self, root, file_list, indexs, transform=None):
        super(Dataset_RAF_labeled, self).__init__(root, file_list, transform=transform)

        if indexs is not None:
            self.image_list = np.array(self.image_list)[indexs]
            self.label_list = np.array(self.label_list)[indexs]

    def __getitem__(self, index):
        img_path = self.image_list[index]
        label = self.label_list[index]

        img = self.loader(os.path.join(self.root, img_path))
        if self.transform is not None:
            img = self.transform(img)

        return img, label


class Dataset_RAF_unlabeled(Dataset_RAF_labeled):
    def __init__(self, root, file_list, indexs, transform=None):
        super(Dataset_RAF_unlabeled, self).__init__(root, file_list, indexs, transform=transform)
        self.label_list = np.array([-1 for i in range(len(self.label_list))])