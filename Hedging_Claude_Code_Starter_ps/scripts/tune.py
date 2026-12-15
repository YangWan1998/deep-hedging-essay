"""B7a hyperparameter search: 6 models x 6 combos (lr x batch) x up to 20 epochs."""
import json
import sys
import time

import numpy as np
import torch

from hedging import market, policies, train, evaluate

LRS = [0.0001, 0.0003, 0.001]
BATCHES = [256, 1024]
MODELS = ["A", "B", "C", "D", "E", "B_noHV"]
MAX_EPOCHS = 20
PATIENCE = 5
TUNING_SEED = 0


def load_data():
    tr = np.load("data/simulated/gbm/train_20pct.npz") #测试集
    va = np.load("data/simulated/gbm/val_20pct.npz") #验证集
    return (tr["prices"], market.log_returns(tr["prices"]),
            va["prices"], market.log_returns(va["prices"]))

'''
val_prices	(100, 51)	每个 epoch 结束后验证用的股价
val_returns	(100, 50)	同一批验证路径的对数收益率
'''
#batch = batch_size 一个batch 里面放多少路径
def tune_one_combo(model_type, lr, batch, train_prices, train_returns,
                   val_prices, val_returns, fs, premium, K):
    torch.manual_seed(TUNING_SEED)   # reproducible network init
    np.random.seed(TUNING_SEED)

    model = policies.make_model(model_type)
    w_c = train.make_w_c(train.FEES_BPS, init=0.0)
    opt = torch.optim.Adam(list(model.parameters()) + list(w_c), lr=lr)
    #创建优化器 opt 是负责更新参数的对象。


    rng = np.random.default_rng(TUNING_SEED)  # created ONCE, advanced across epochs

    best = float("inf")
    best_epoch = 0
    patience = 0
    history = [] #	每个epoch结束往里面放一条验证记录
    is_c = (model_type == "C")
    pretrain_epochs = 5 if is_c else 0

    for epoch in range(1, MAX_EPOCHS + 1):
        if is_c and epoch <= pretrain_epochs: #模型c 前五轮先学模仿BS
            train.pretrain_c_epoch(model, opt, train_prices, train_returns,
                                   train.FEES_BPS, batch, fs, K, rng)
            phase = "pretrain"
        else:
            train.train_epoch(model, w_c, opt, train_prices, train_returns,
                              train.FEES_BPS, batch, fs, K, premium, rng,
                              epoch=epoch)
            phase = "cvar"

        mean_cvar, cvars = evaluate.validate_4fee(model, val_prices, val_returns,
                                                  train.FEES_BPS, fs, K, premium)
        history.append({"epoch": epoch, "phase": phase,
                        "mean_cvar": mean_cvar, "cvars": cvars})

        if mean_cvar < best - 1e-12:
            best = mean_cvar
            best_epoch = epoch
            patience = 0
        elif epoch > pretrain_epochs:   # early stopping only during CVaR phase
            patience += 1
        if patience >= PATIENCE:
            break

    return {"lr": lr, "batch": batch, "best_cvar": best,
            "best_epoch": best_epoch, "stopped_epoch": epoch,
            "phase": history[best_epoch - 1]["phase"] if history else "cvar",
            "history": history}


def main():
    train_prices, train_returns, val_prices, val_returns = load_data()
    fs = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")
    premium = train.common_premium()
    K = 100.0

    results = {} #用来保存 A、B、C、D、E、B_noHV 的结果
    for model_type in MODELS:
        t0 = time.time()
        combos = []
        for lr in LRS:
            for batch in BATCHES:
                r = tune_one_combo(model_type, lr, batch, train_prices, train_returns,
                                   val_prices, val_returns, fs, premium, K)
                combos.append(r) 
                
                '''
                best_cvar 里的“最好”，指的是这次训练中表现最好的那个 epoch。四档手续费都参与打分，每档占 25%。
                拿你选中的这一行举例。固定 model_type="C"、lr=0.0001、batch=256。假设这次训练中有两轮的验证结果如下，其他轮的平均分都更高。
                哪一轮的模型 C	0 bps 的 CVaR	1 bps 的 CVaR	5 bps 的 CVaR	10 bps 的 CVaR	四档平均 mean_cvar
                第 3 个 epoch	0.0100	0.0140	0.0200	0.0240	0.0170
                第 4 个 epoch	0.0120	0.0150	0.0170	0.0208	0.0162
                第 3 轮在零手续费下拿到了表里最低的单项分数 0.0100。但代码比较的是最右边一列。第 4 轮在 5 和 10 bps 下的亏损更低，四档平均下来，0.0162 < 0.0170。所以这次训练返回 best_epoch=4、best_cvar=0.0162。
                '''
                
                
                
                print(f"[{model_type}] lr={lr} batch={batch} -> best_cvar={r['best_cvar']:.6f} "
                      f"at epoch {r['best_epoch']} (stopped {r['stopped_epoch']})", flush=True)
        best = min(combos, key=lambda x: x["best_cvar"])
        results[model_type] = {"best_combo": best, "all_combos": combos}
        print(f"==> {model_type}: best lr={best['lr']} batch={best['batch']} "
              f"cvar={best['best_cvar']:.6f}  ({time.time()-t0:.0f}s)", flush=True)

    json.dump(results, open("runs/tuning/selection.json", "w"), indent=2, default=str)
    print("saved runs/tuning/selection.json")


if __name__ == "__main__":
    main()
