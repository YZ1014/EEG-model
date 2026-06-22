# -*- coding: utf-8 -*-
import os
import random
import numpy as np
import torch
import torch.optim as optimlab
import scipy.io as sio
from sklearn.metrics import accuracy_score

from model_cdc2 import Model

# ==============================================================
# 全局配置（LOSO 正确训练版 + 修复归一化）
# ==============================================================
SEED = 42
BATCH_SIZE = 32
EPOCHS = 120
LR = 1e-4
WEIGHT_DECAY = 6e-4
GRAD_CLIP = 1.0


def set_deterministic(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)


# ==============================================================
# 每个样本独立做通道维 Z-score
# ==============================================================
def normalize_sample(x):
    mean = np.mean(x, axis=2, keepdims=True)
    std = np.std(x, axis=2, keepdims=True) + 1e-8
    return (x - mean) / std


# ==============================================================
# 主流程
# ==============================================================
def run():
    set_deterministic(SEED)

    filename = "dataset.mat"
    if not os.path.exists(filename):
        raise FileNotFoundError("未找到 dataset.mat，请确保与 train.py 同级目录！")

    tmp = sio.loadmat(filename)
    xdata = np.array(tmp['EEGsample'], dtype=np.float32)
    label = np.array(tmp['substate']).astype(int).reshape(-1)
    subIdx = np.array(tmp['subindex']).astype(int).reshape(-1)

    channelnum = 30
    subjnum = 11
    samplelength = 3
    sf = 128

    results = np.zeros(subjnum)

    print("\n=========== 正式开始 LOSO 训练（含 loss 打印） ===========\n")

    for test_sub in range(1, subjnum + 1):
        print(f"\n========== 被试 {test_sub} ==========")

        set_deterministic(SEED + test_sub)

        # Train / Test 划分
        train_idx = np.where(subIdx != test_sub)[0]
        test_idx  = np.where(subIdx == test_sub)[0]

        x_train = xdata[train_idx]
        y_train = label[train_idx]
        x_test = xdata[test_idx]
        y_test = label[test_idx]

        x_train = x_train.reshape(-1, 1, channelnum, samplelength * sf)
        x_test  = x_test.reshape(-1, 1, channelnum, samplelength * sf)

        # 归一化
        x_train = np.array([normalize_sample(x) for x in x_train])
        x_test  = np.array([normalize_sample(x) for x in x_test])

        # DataLoader
        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.from_numpy(x_train).float(),
                torch.from_numpy(y_train).long()
            ),
            batch_size=BATCH_SIZE,
            shuffle=True,
            pin_memory=True
        )

        # 模型初始化
        model = Model().cuda()

        optimizer = torch.optim.Adam(
            model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
        )
        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

        # ======================================================
        # ⭐ 输出每轮 loss 的训练过程
        # ======================================================
        for epoch in range(EPOCHS):
            model.train()

            total_correct = 0
            total_samples = 0
            total_loss = 0.0

            for bx, by in train_loader:
                bx = bx.cuda()
                by = by.cuda()

                optimizer.zero_grad()
                out = model(bx)
                loss = loss_fn(out, by)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

                total_loss += loss.item() * by.size(0)
                total_correct += (out.argmax(1) == by).sum().item()
                total_samples += by.size(0)

            avg_loss = total_loss / total_samples
            train_acc = total_correct / total_samples

            print(f"[Sub {test_sub} | Epoch {epoch+1}/{EPOCHS}] "
                  f"Loss={avg_loss:.4f} | TrainAcc={train_acc:.4f}")

        # 测试
        model.eval()
        xt = torch.tensor(x_test).float().cuda()
        with torch.no_grad():
            pred = model(xt).argmax(dim=1).cpu().numpy()

        acc = accuracy_score(y_test, pred)
        print(f"*** 被试 {test_sub} 测试准确率：{acc:.4f}")
        results[test_sub - 1] = acc

    print("\n========== LOSO 训练完成 ==========")
    print(f"最终平均准确率：{np.mean(results):.4f}")


if __name__ == "__main__":
    run()
