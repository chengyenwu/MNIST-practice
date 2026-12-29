# ============================================================
# train10.1_gesture.py
#
# BASE: train10.0_batch_optimized.py  (cifar10 / mnist branches behave exactly as before)
# NEW in 10.1  -> search "[10.1]" to jump to every change
#   1. USER_CFG["type"] = "gesture": MediaPipe hand-landmark gesture recognition
#        input : 63 values (21 hand landmarks x xyz) made by gesture_prepare_dataset.py
#        model : small Linear-ReLU MLP; every weight is an OECT synapse updated with the
#                same LTP/LTD wage_quantizer.QG rule used for MNIST
#   2. Confusion matrix / per-class accuracy now work for any number of classes (was fixed at 10)
#   3. Gesture artifacts: hand-skeleton sample grid, per-class verification, and a
#      landmark-saliency map (the landmark version of Grad-CAM)
#   4. "ideal" mode fixed: NL = 0 gives GetParamA() -> A = 0 (one pulse = full swing, 0 pulse = NaN).
#      It now uses NeuroSim's own near-linear default, LTP = +0.01 / LTD = -0.01
#   5. wage_quantizer.SR() made device-agnostic (same maths) so this also runs without CUDA
#   6. GESTURE_CFG overrides epochs / batch_size / grad_scale for gesture runs (grad_scale 1 makes
#      the small landmark MLP collapse to chance -- see the note in GESTURE_CFG)
#
# BASE: 9.7 (Batch Run + Visuals)
# IMPROVED:
# 大家好,我是李文亞實驗室專用儀器工程師,書偉。下面是我個人跑神經元最基本的圖像辨識用的結構
# 本檔案使用喬治亞理工的NeuroSim 3.1 Github版本進行修改,該檔案針對硬體訓練DNN系統做出最佳化,並且加入LTP/LTD非理想特性模擬,以及各種繪圖輸出功能，方便你在Meeting前一秒跑完貼在PPT上面給老師。
# 未來如果有做到音階、和弦、人臉、文字辨識等等,可以用這個框架去改(換一個資料庫其實就可以了,但是建議Data Base不要太大,不然你電腦會有點吃不消)
# 有問題寫Mail給我: o200842134@gmail.com,我通常會回信
# ============================================================

import argparse
import os
import time
from datetime import datetime
import tempfile
import csv
import shutil 
import socket 
import random 

import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.autograd import Variable

import matplotlib.pyplot as plt

# NeuroSim 官方模組(很多人卡在這邊,拜託去Github下載NeuroSim 3.1版放在同一個目錄底下,然後先按照他們說明書建立Linux環境,這樣子才不會有問題)
from utee import misc
from utee import make_path
from cifar import dataset
from cifar import model
from utee import wage_util
from utee import wage_quantizer
from utee import hook
from subprocess import call
from modules.quantization_cpu_np_infer import QConv2d, QLinear

import json                        # [10.1]
import gesture_landmarks as GL     # [10.1] landmark helpers + MLP builder (shared with gesture_live_demo.py)

# [10.1] Every relative path below ("./data/...", "NeuroSim_Output.csv", "./layer_record", ...) is meant
#        relative to THIS file's folder. VS Code's "Run Python File" starts Python in the workspace root
#        instead, which gave "No such file or directory: './data/gesture/..._landmarks.npz'".
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# [10.1] wage_quantizer.SR() is written with torch.cuda.FloatTensor, so QG() crashes on a
#        machine without CUDA. Same maths -- floor(x + U[0,1)) -- on whatever device x is on.
def _SR_any_device(x):
    return torch.floor(x + torch.rand_like(x))
wage_quantizer.SR = _SR_any_device

# ============================================================
# 【A】參數修改區 (USER_CFG) - 詳細註解(我打很久 請務必看好之後再跑)
# ============================================================

USER_CFG = {
    # ------------------------------------------------------------
    # 1. 實驗資料庫設定 (決定跑什麼、跑多久)
    # ------------------------------------------------------------
    "type": "gesture", # 選擇資料集：(歡迎大家新增自己想跑的資料庫在這裡,但是後面model的code要自己加)
                         # "gesture" [10.1] MediaPipe hand landmarks -> set GESTURE_CFG below first
                         # "cifar10" (彩色圖，難度高，跑比較久)
                         # "mnist"   (黑白手寫字，簡單，適合快速測試 code 有沒有寫錯)
                         # "both"    (兩個都跑)

    "epochs": 10,        # 訓練總輪數：
                         # 設 1~5：快速看 code 會不會崩潰 (Debug 用)。
                         # 設 30~50：可以看初步趨勢。
                         # 設 100+：如果要發 Paper 或追求最高準確率，通常需要跑多一點。

    "batch_size": 250,    # 一次塞多少張圖進去算：
                         # 越大 (e.g., 500)：跑得比較快，但顯卡記憶體要夠大。
                         # 越小 (e.g., 64)：收斂比較細緻，但跑得慢。
                         # 原本編輯者建議維持 100~200，個人跑250~300就還不錯。

    "seed": 100,         # 隨機種子：你結果如果想跟我近一點就用一樣的(你可以用麥塊遊戲的種子碼來理解)
                         # 固定這個數字，保證每次跑出來的「隨機」結果都一模一樣。
                         # 如果你想測試這組參數不是「運氣好」才跑高分，可以改這個數字重測。

    # ------------------------------------------------------------
    # 2. 檔案儲存與路徑
    # ------------------------------------------------------------
    "SAVING": {
        # "root_dir": "/home/user/DNN_NeuroSim_V2.1-master_/DNN_NeuroSim_V2.1-master/Training_pytorch/log", # 設為 None 程式會自動在當前目錄建 log 資料夾。(怕你會跑不動找不到路徑)
        "root_dir": "/home/samwu/DNN_NeuroSim_V2.1-master/Training_pytorch/log/20260929", # 設為 None 程式會自動在當前目錄建 log 資料夾。(怕你會跑不動找不到路徑)
                          # 如果你想存到別顆硬碟，可以填絕對路徑 (e.g., "D:/Research/Logs")
        
        "exp_name": "Run_Gesture_V10.1_standard device",    # 資料夾的主名稱，方便你自己辨識,你可以自己改 & [10.1] was "Run_Optimized_V9.8"
    },

    # ------------------------------------------------------------
    # 3. LTP/LTD 硬體特性模擬 
    # ------------------------------------------------------------
    "CUSTOM_LTPLTD": {
        "enable": True,          # 是否啟用自定義參數 (True=用下面的數值, False=用預設,預設就是斜率1的值)
        
        # "group1" ~ "group5"：只跑單一組實驗。
        # "all"：一次跑完 group1 到 group5 (適合睡覺前開著跑,這時候你可以享受你筆電起飛的感覺入睡XD)。
        "active_set": "group1",  
        
        # 這裡定義不同的「元件特性」，你可以根據你的量測數據來修改
        "sets": {
            # LTP/LTD 數值解釋：(下面放我的數據示範，你可以根據你的量測數據來修改)
            # 數值越接近 0：越理想，越接近線性 (Linear)，準確度通常越高。
            # 數值越大 (e.g. 3.0)：非線性越嚴重 (Non-linear)，準確度會掉,書偉本人這邊建議大於3.0別做了,重測比較快。
            "group1": { "LTP": 1.056, "LTD": 1.073 }, # 標準
            # "group2": { "LTP": 0.89, "LTD": 1.95 }, # 標準
            # "group3": { "LTP": 1.27, "LTD": 2.24 }, # 稍微不對稱
            # "group4": { "LTP": 1.75, "LTD": 2.59 }, # 高非線性 (較差的元件)
            # "group5": { "LTP": 2.59, "LTD": 3.03 }, # LTD 變化很大(高機率很醜那種)
        }
    },

    # ------------------------------------------------------------
    # 4. 硬體規格與量化參數 (NeuroSim 核心)
    # ------------------------------------------------------------
    # --- 位元數 (Bits) ---
    "wl_weight": 5,      # 權重位元數：5 bit 代表權重只有 32 (2^5) 種變化。
                         # 越低代表硬體越省電，但精度越差。通常設 4~8。
    "wl_grad": 5,        # 梯度的位元數 (訓練時的反向傳播精度)。
    "wl_activate": 8,    # 神經元輸出 (Activation) 的位元數。
    "wl_error": 8,       # 誤差訊號的位元數。
    
    # --- 元件非理想特性 (Non-idealities) ---
    "onoffratio": 130,    # 開關比 (R_high / R_low)：(這邊拜託,不要代一般元件的開關比,這邊是你神經元的On/Off比,太大會不真實,爾且你會跑超級久!!!!!!!)(喬治亞理工他們有paper是代入PPF,供參考)
                         # 數值越大 (e.g. 100) 代表元件 0 和 1 分得越開，越好訓練。
                         # 數值越小 (e.g. 10) 代表雜訊容忍度低，準確率會下降。
    
    "c2cVari": 0.001,    # Cycle-to-Cycle Variation (每一次讀寫的浮動)：
                         # 模擬元件不穩定性，數值越大代表元件越飄。
    "d2dVari": 0.0,      # Device-to-Device Variation (元件之間的製程變異),假設你是涵宇,你發現Shearing 250 跟某一天 Shearing 250差很多,調這個來讓他接近(至於怎麼調,我個人坦白說很像作弊,你就自己看著辦吧)

    # --- 電路架構參數--- (通常不用動,你要動也可以,但記得後面有東西有用到這邊定義的,如果圖的比例被拉扯到之類的問題要做好心理準備) 
    "inference": 0,      # 0=訓練模式, 1=推理模式 (只讀不寫)。
    "subArray": 128,     # 陣列大小 (128x128)。
    "ADCprecision": 5,   # ADC 解析度：影響讀出數據的精細度。
    "cellBit": 5,        # 每個記憶體單元能存幾個 bit (通常跟 wl_weight 一樣)。
    "max_level": 32,     # 電導最大階數 (通常是 2^wl_weight)。

    # --- NeuroSim 內部參數 (除非懂原理否則別動,爾且這個是套用Arrray測量或是模擬長期狀況等等在使用的,這邊可以跳過) ---
    "vari": 0,    # [Write Noise / Variation] 寫入變異 (Sigma)
                  # 物理意義：物理意義：即使你想把電導設為 100uS，實際上寫進去可能是 98uS 或 102uS。這個參數通常控制那個誤差分佈的標準差。
                  # 實驗用途：測試神經網路對「寫入雜訊」的容忍度。
                  # 數值建議：0 (理想), 0.01~0.05 (模擬真實類比電路雜訊)。

    "t": 0,       # [Retention Time] 保存時間 (秒)用來模擬 電阻隨時間的漂移 (Conductance Drift)。
                  #                  # 公式概念：G(t) = G0 * (t/t0)^(-v)(我知道妳各位這樣應該看不懂,反正就是我之前教的電導度公式的變體)
                  # 物理意義：模擬晶片訓練好後，放置了多久時間（例如 1年 = 3.15e7 秒）。
                  # 實驗用途：配合下面的 'v' 參數，測試權重隨時間衰退後，準確率還剩多少。
                  # 數值建議：0 (當日), 1e+5 (一天後), 3e+7 (一年後)。

    "v": 0,       # [Drift Coefficient] 電導漂移速率 (Drift Nu)
                  # 物理意義：決定電導衰退快慢的物理常數 (取決於材料，如 PCM 或 RRAM)。
                  # 實驗用途：評估該材料是否適合長期儲存權重。
                  # 數值建議：0 (不漂移), 0.05~0.1 (常見 PCM 漂移率)。

    "detect": 0,  # [SAF Detection] 壞點偵測開關 (0=關, 1=開)(這是測完Array,我帶入很多組數據後再用的)
                  # 物理意義：模擬電路是否有能力偵測出「壞掉卡死 (Stuck-at-Fault)」的單元。
                  # 實驗用途：如果有開，演算法可能會避開壞點；沒開就是硬算，誤差會變大。

    "target": 0,  # [SAF Error Rate] 壞點比例 / 故障率(同上,這是測完Array,我帶入很多組數據後再用的)
                  # 物理意義：模擬晶片上有多少比例的 Cell 是壞掉的 (卡在最高阻態或最低阻態)。
                  # 實驗用途：評估「良率 (Yield)」對準確率的影響。
                  # 數值建議：0 (良率 100%), 0.05 (5% 壞點), 0.1 (10% 壞點)。

    # ------------------------------------------------------------
    # 5. 訓練演算法微調
    # ------------------------------------------------------------
    "ltpltd_mode": "device", # 模式：
                             # "device": 使用真實元件模型 (會用到上面的 LTP/LTD 參數)。
                             # "ideal": 忽略硬體缺陷，純跑演算法 (當作對照組)。
                             #   [10.1] ideal now = NL +0.01/-0.01 (NeuroSim default, practically linear).
                             #          Do NOT use NL = 0: GetParamA(0) = 0 -> step-function update / NaN.
                             
    "nonlinearityLTP": 1.00, # (備用) 如果沒開 CUSTOM_LTPLTD，會用這個預設值。(這邊是給大家第一次跑的時候練習用的,之後把這邊調整成0再跑就是最ideal的值,請注意你跑模擬出來的效果不能高過這個)
    "nonlinearityLTD": 1.00, 

    "gamma": 0.9, "alpha": 0.1, # 優化器 (Momentum) 相關參數。
    "grad_scale_init": 1,       # 梯度縮放初始值。
    "decreasing_lr": "200,250", # 在第 200 和 250 epoch 時將學習率除以 8 (模擬收斂過程)。
    "log_interval": 100,      # 每跑 100 個 batch 印一次訓練進度
    "test_interval": 1,       # 每跑 1 個 epoch 就做一次測試

    # ------------------------------------------------------------
    # 6. 視覺化與輸出開關 (想看什麼圖就開 True)
    # ------------------------------------------------------------
    "export_artifacts": True,                # 總開關：是否存圖表。
    "export_curves": True,                   # 存 Loss/Accuracy 曲線圖。
    "export_confusion_matrix_final": True,   # 存混淆矩陣 (看哪些類別容易搞混)。
    "export_per_class_accuracy_final": True, # 存每一個類別的準確率 (Excel 表)。
    "export_sample_images_final": True,      # 存一些預測範例圖 (看預測結果)。
    "export_weight_histogram_final": True,   # 存權重分佈圖 (看有沒有梯度消失或飽和)。
    "export_verification_per_class": True,   # 每個類別抽一張圖出來驗證。
    "export_cam_final": True,                # 存熱力圖 (Grad-CAM)，看模型在看圖片的哪裡。
    
    # --- 視覺化細節設定 ---
    "cam_sample_count": 12,                  # Grad-CAM 畫幾張圖。
    "cam_target": "pred",                    # 熱力圖依照什麼畫？"pred"(預測結果) 或 "true"(真實標籤)。
    "sample_image_count": 36,                # 範例圖畫幾張 (6x6)。
    "confusion_normalize": False,            # 混淆矩陣要不要歸一化 (變成百分比)。
    
    # 資料集標準化參數 (CIFAR-10 標準數值，不要改)
    "cifar_mean": (0.4914, 0.4822, 0.4465), 
    "cifar_std":  (0.2470, 0.2435, 0.2616),
    
    "eta_print_every_batches": 1,            # 每幾個 batch 印一次剩餘時間,方便知道還要跑大概多久 (太頻繁會洗版，可設 10 或 50)。
}

# ============================================================
# [10.1]【A2】Gesture settings (only used when USER_CFG["type"] == "gesture")
# ============================================================
GESTURE_CFG = {
    # Output of gesture_prepare_dataset.py (STEP 1)
    # "npz_path": "./data/gesture/rps_data_sample_landmarks.npz",   # MediaPipe sample only (none/paper/rock/scissors, photos)
    # MediaPipe sample + Laurence Moroney's CGI Rock Paper Scissors set (his own train/test split kept):
    #   python gesture_prepare_dataset.py --download --download-moroney --out ./data/gesture/rps_combined_landmarks.npz
    "npz_path": "./data/gesture/rps_combined_landmarks.npz",

    # MLP hidden widths. 63 -> 128 -> 64 -> N classes = 3 weight matrices,
    # each fits inside ONE 128x128 subArray (vs ~420k weights for the MNIST CNN).
    "hidden": (128, 64),

    # Small rotation (+/-15 deg) / x-y stretch / jitter on the TRAIN split only.
    # Rotation is kept small on purpose: Thumb_Up and Thumb_Down differ only by rotation.
    "augment": True,

    # These override USER_CFG["epochs"] / ["batch_size"] / ["grad_scale_init"] for gesture runs only.
    "epochs": 100,          # gesture sets are small -> one epoch takes seconds
    "batch_size": 32,

    # IMPORTANT. QG() normalises every gradient tensor to max = 1, so each update is
    # "grad_scale x 16 pulses" on the weight with the largest gradient, whatever the loss is.
    # MNIST survives grad_scale = 1 (sparse pixels, huge fan-in). The 63-input landmark MLP
    # does not: in tests it collapsed to chance (dead ReLUs) at 1 and 0.5 even with a linear
    # device, and trained reliably at 0.125 (= 2 pulses max per update).
    # If a run sits at chance level, halve this first.
    "grad_scale": 0.125,
}

# CIFAR10 class names
CIFAR10_NAMES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]


# ============================================================
# 【B】視覺化與工具箱(這邊都繪圖區域,不用動,你想改尺寸那些再來調這邊
#  比較進階可以在這邊調整成輸出Origin圖檔,方便編輯使用,但因為我電腦相容性跟盜版軟體不合的問題我就沒有測試這個功能)
# ============================================================

class ETA:
    def __init__(self):
        self.t0 = time.time(); self.batch_times = []
    def tick_batch(self, dt, max_keep=50):
        self.batch_times.append(dt)
        if len(self.batch_times) > max_keep: self.batch_times.pop(0)
    def eta_for(self, remaining_steps):
        if not self.batch_times: return None
        avg = float(np.mean(self.batch_times))
        s = avg * remaining_steps
        h = int(s // 3600); m = int((s % 3600) // 60); sec = int(s % 60)
        if h > 0: return f"{h}h {m}m {sec}s"
        return f"{m}m {sec}s" if m > 0 else f"{sec}s"

def compute_confusion_matrix(y_true, y_pred, num_classes):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred): cm[int(t), int(p)] += 1
    return cm

def per_class_accuracy_from_cm(cm):
    out = {}
    for k in range(cm.shape[0]):
        denom = cm[k, :].sum()
        out[k] = (cm[k, k] / denom) if denom > 0 else 0.0
    return out

def save_confusion_matrix(cm, out_png, out_csv, normalize=False, class_names=None, cmap='Blues', vmax=1000):
    cm_to_save = cm.copy()
    if normalize:
        row_sum = cm_to_save.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1
        cm_to_save = cm_to_save.astype(np.float64) / row_sum
        fmt, text_fmt = "%.2f", lambda v: f"{v:.2f}"
        vmax = 1.0 
    else:
        fmt, text_fmt = "%d", lambda v: str(int(v))
    np.savetxt(out_csv, cm_to_save, delimiter=",", fmt=fmt)
    fig = plt.figure(figsize=(10, 9)) 
    ax = fig.add_subplot(111)
    im = ax.imshow(cm_to_save, interpolation='nearest', cmap=cmap, vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Confusion Matrix", fontsize=14, pad=20)
    ax.set_xlabel("Predicted Label", fontsize=12); ax.set_ylabel("True Label", fontsize=12)
    n = cm_to_save.shape[0]
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    if class_names is None: class_names = [str(i) for i in range(n)]
    ax.set_xticklabels(class_names, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticklabels(class_names)
    thresh = (vmax if vmax else cm_to_save.max()) / 2.0
    for i in range(n):
        for j in range(n):
            val = cm_to_save[i, j]
            color = "white" if val > thresh else "black"
            ax.text(j, i, text_fmt(val), ha="center", va="center", color=color, fontsize=9)
    fig.tight_layout(); fig.savefig(out_png, dpi=300); plt.close(fig)

def _denorm_cifar(imgs, mean, std):
    mean_t = torch.tensor(mean).view(1, 3, 1, 1)
    std_t = torch.tensor(std).view(1, 3, 1, 1)
    return torch.clamp(imgs * std_t + mean_t, 0, 1)

def save_cifar_grid(images, y_true, y_pred, out_png, class_names=None, n=36, mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)):
    n = min(n, images.size(0))
    side = int(np.ceil(np.sqrt(n)))
    imgs = _denorm_cifar(images.detach().cpu(), mean, std)
    fig = plt.figure(figsize=(side * 2.2, side * 2.2))
    for i in range(n):
        ax = fig.add_subplot(side, side, i + 1)
        ax.imshow(imgs[i].permute(1, 2, 0).numpy())
        t, p = int(y_true[i]), int(y_pred[i])
        title = f"T:{class_names[t] if class_names else t}\nP:{class_names[p] if class_names else p}"
        ax.set_title(title, fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=300); plt.close(fig)

def save_mnist_grid(images, y_true, y_pred, out_png, n=36):
    n = min(n, images.size(0))
    side = int(np.ceil(np.sqrt(n)))
    imgs = images.detach().cpu()
    fig = plt.figure(figsize=(side * 2.0, side * 2.0))
    for i in range(n):
        ax = fig.add_subplot(side, side, i + 1)
        ax.imshow(imgs[i, 0].numpy(), cmap="gray")
        ax.set_title(f"T:{int(y_true[i])}/P:{int(y_pred[i])}", fontsize=8); ax.axis("off")
    fig.tight_layout(); fig.savefig(out_png, dpi=300); plt.close(fig)

def save_per_class_verification(model_obj, test_loader, out_png, class_names, mean, std, use_cuda, dataset_type):
    model_obj.eval()
    samples_found = {} 
    num_classes = len(class_names)
    for data, target in test_loader:
        if len(samples_found) >= num_classes: break
        if use_cuda: data, target = data.cuda(), target.cuda()
        with torch.no_grad():
            output = model_obj(data)
            probs = F.softmax(output, dim=1)
            preds = output.max(1)[1]
        for i in range(data.size(0)):
            label = int(target[i].item())
            if label not in samples_found:
                confidence = probs[i][preds[i]].item() * 100.0
                samples_found[label] = (data[i].detach().cpu(), int(preds[i].item()), confidence)
    fig = plt.figure(figsize=(15, 6))
    cols = 5; rows = int(np.ceil(num_classes / cols))
    sorted_classes = sorted(samples_found.keys())
    for idx, cls_idx in enumerate(sorted_classes):
        img_t, pred, conf = samples_found[cls_idx]
        ax = fig.add_subplot(rows, cols, idx + 1)
        if dataset_type == "cifar10":
            img_np = _denorm_cifar(img_t.unsqueeze(0), mean, std)[0].permute(1, 2, 0).numpy()
            ax.imshow(img_np)
        elif dataset_type == "gesture":   # [10.1] draw the hand skeleton instead of an image
            GL.plot_skeleton(ax, img_t.numpy())
        else:
            img_np = img_t[0].numpy()
            ax.imshow(img_np, cmap="gray")
        true_name = class_names[cls_idx]
        pred_name = class_names[pred]
        color = "green" if cls_idx == pred else "red"
        title = f"True: {true_name}\nPred: {pred_name} ({conf:.1f}%)"
        ax.set_title(title, fontsize=10, color=color, fontweight='bold'); ax.axis("off")
    fig.suptitle(f"{dataset_type.upper()} Verification: One Sample Per Class", fontsize=16)
    fig.tight_layout(); fig.savefig(out_png, dpi=300); plt.close(fig)

def save_weight_histograms(model_obj, out_png, bins=60):
    layers = []
    for name, p in model_obj.named_parameters():
        if "weight" in name.lower() and p.ndim >= 2:
            w = p.detach().cpu().flatten().numpy()
            desc = f"(Conv {p.shape[1]}->{p.shape[0]})" if p.ndim == 4 else f"(Linear {p.shape[1]}->{p.shape[0]})" if p.ndim == 2 else ""
            layers.append((f"{name}\n{desc}", w))
    if not layers: return
    layers = layers[:12]
    n = len(layers); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(cols * 4.5, rows * 4.0))
    for i, (title, w) in enumerate(layers):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.hist(w, bins=bins)
        ax.set_title(f"{i+1}. {title}", fontsize=8)
        ax.tick_params(axis='both', which='major', labelsize=7)
    fig.suptitle("Weight Distributions & Layer Shapes", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(out_png, dpi=300); plt.close(fig)

def save_curves_plot(curve_csv, out_png):
    try: arr = np.loadtxt(curve_csv, delimiter=",", skiprows=1)
    except: return
    if arr.ndim == 1: arr = arr.reshape(1, -1)
    if arr.shape[0] == 0: return
    epoch, train_acc, test_acc = arr[:, 0], arr[:, 2], arr[:, 4]
    train_loss, test_loss = arr[:, 1], arr[:, 3]
    fig = plt.figure(figsize=(9.5, 5.8))
    ax1 = fig.add_subplot(111); ax2 = ax1.twinx()
    ax1.plot(epoch, train_acc, "o-", label="Train Acc (%)"); ax1.plot(epoch, test_acc, "o-", label="Test Acc (%)")
    ax1.set_ylim(0, 100); ax1.set_xlabel("Epoch"); ax1.set_ylabel("Accuracy (%)")
    ax2.plot(epoch, train_loss, "o--", label="Train Loss"); ax2.plot(epoch, test_loss, "o--", label="Test Loss")
    ax2.set_ylabel("Loss")
    lines1, labels1 = ax1.get_legend_handles_labels(); lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best"); ax1.grid(True, linestyle="--", alpha=0.7)
    fig.tight_layout(); fig.savefig(out_png, dpi=300); plt.close(fig)

# ============================================================
# 【C】Grad-CAM(通常你硬體訓練完,在圖像辨識會有不錯的效果,你可以用這個來看你的模型判斷他有沒有在辨識重點區域/深色區域)
# ============================================================

class GradCAM:
    def __init__(self, model_obj, target_layer):
        self.model = model_obj; self.target_layer = target_layer
        self.activations = None; self.gradients = None
        self.handles = []
    def _hook_f(self, m, i, o): self.activations = o.detach()
    def _hook_b(self, m, gi, go): self.gradients = go[0].detach()
    def install(self):
        self.handles.append(self.target_layer.register_forward_hook(self._hook_f))
        try: self.handles.append(self.target_layer.register_full_backward_hook(self._hook_b))
        except: self.handles.append(self.target_layer.register_backward_hook(self._hook_b))
    def remove(self):
        for h in self.handles: h.remove()
    def generate(self, x, class_idx):
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        out[0, class_idx].backward(retain_graph=True)
        if self.activations is None or self.gradients is None: return None
        weights = torch.mean(self.gradients[0], dim=(1, 2))
        cam = (weights[:, None, None] * self.activations[0]).sum(0)
        cam = torch.relu(cam); cam -= cam.min()
        if cam.max() > 0: cam /= cam.max()
        return cam.cpu().numpy()

def save_cam_images(model_obj, dataset_type, test_loader, artifacts_dir, cifar_mean, cifar_std, class_names, cam_count=12, cam_target="pred", use_cuda=False):
    model_obj.eval()
    if dataset_type == "cifar10": target_layer = next((m for m in model_obj.modules() if isinstance(m, QConv2d)), None)
    elif dataset_type == "mnist": target_layer = next((m for m in model_obj.modules() if isinstance(m, torch.nn.Conv2d)), None)
    else: return
    if target_layer is None: return
    cam = GradCAM(model_obj, target_layer); cam.install()
    saved = 0; fig = plt.figure(figsize=(12, 8))
    cols = 4; rows = int(np.ceil(cam_count / cols))
    for data, target in test_loader:
        if use_cuda: data, target = data.cuda(), target.cuda()
        for i in range(data.size(0)):
            if saved >= cam_count: break
            x = data[i:i+1].requires_grad_(True)
            y_true = int(target[i].item()); pred = int(model_obj(x).max(1)[1].item())
            cam_map = cam.generate(x, y_true if cam_target == "true" else pred)
            if cam_map is None: continue
            if dataset_type == "cifar10":
                img = _denorm_cifar(x.detach().cpu(), cifar_mean, cifar_std)[0].permute(1, 2, 0).numpy()
                cam_up = torch.nn.functional.interpolate(torch.tensor(cam_map)[None,None,:,:], size=img.shape[:2], mode="bilinear", align_corners=False)[0,0].numpy()
                heat = plt.get_cmap("jet")(cam_up)[:,:,:3]
                overlay = np.clip(0.55 * img + 0.45 * heat, 0, 1)
            else:
                img = x.detach().cpu()[0,0].numpy()
                img = (img - img.min()) / (img.max() - img.min() + 1e-8)
                base = np.stack([img]*3, axis=-1)
                cam_up = torch.nn.functional.interpolate(torch.tensor(cam_map)[None,None,:,:], size=img.shape, mode="bilinear", align_corners=False)[0,0].numpy()
                heat = plt.get_cmap("jet")(cam_up)[:,:,:3]
                overlay = np.clip(0.55 * base + 0.45 * heat, 0, 1)
            ax = fig.add_subplot(rows, cols, saved + 1)
            ax.imshow(overlay)
            ax.set_title(f"T:{class_names[y_true] if class_names else y_true}\nP:{class_names[pred] if class_names else pred}", fontsize=9)
            ax.axis("off"); saved += 1
        if saved >= cam_count: break
    cam.remove(); fig.tight_layout(); fig.savefig(os.path.join(artifacts_dir, "gradcam_final.png"), dpi=300); plt.close(fig)


# ============================================================
# [10.1]【C2】Gesture visualisations (landmark input has no pixels to draw)
# ============================================================

def save_gesture_grid(features, y_true, y_pred, out_png, class_names, n=36):
    n = min(n, features.size(0))
    side = int(np.ceil(np.sqrt(n)))
    fig = plt.figure(figsize=(side * 2.0, side * 2.0))
    for i in range(n):
        ax = fig.add_subplot(side, side, i + 1)
        t, p = int(y_true[i]), int(y_pred[i])
        GL.plot_skeleton(ax, features[i].numpy(), title=f"T:{class_names[t]}\nP:{class_names[p]}",
                         title_color=("green" if t == p else "red"))
    fig.tight_layout(); fig.savefig(out_png, dpi=300); plt.close(fig)

def save_landmark_saliency(model_obj, test_loader, artifacts_dir, class_names, use_cuda):
    """Landmark version of Grad-CAM: |d output[true class] / d input|, summed over x,y,z,
    averaged per class and drawn on that class's mean hand. Also saved as CSV."""
    model_obj.eval()
    n_cls = len(class_names)
    sal = np.zeros((n_cls, GL.N_LANDMARKS)); mean_feat = np.zeros((n_cls, GL.FEATURE_DIM)); cnt = np.zeros(n_cls)
    for data, target in test_loader:
        if use_cuda: data, target = data.cuda(), target.cuda()
        x = data.clone().requires_grad_(True)
        model_obj(x).gather(1, target.view(-1, 1)).sum().backward()
        g = x.grad.detach().abs().view(-1, GL.N_LANDMARKS, 3).sum(-1).cpu().numpy()
        for k in range(data.size(0)):
            c = int(target[k]); sal[c] += g[k]; mean_feat[c] += data[k].detach().cpu().numpy(); cnt[c] += 1
    model_obj.zero_grad(set_to_none=True)
    cnt[cnt == 0] = 1
    sal /= cnt[:, None]; mean_feat /= cnt[:, None]
    sal[:, 0] = 0.0   # wrist is the reference point (its input is always 0), so it carries no information
    sal_norm = sal / np.maximum(sal.max(axis=1, keepdims=True), 1e-12)
    with open(os.path.join(artifacts_dir, "landmark_saliency_final.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["landmark"] + list(class_names))
        for j, nm in enumerate(GL.LANDMARK_NAMES): w.writerow([nm] + [f"{sal_norm[c, j]:.4f}" for c in range(n_cls)])
    cols = min(4, n_cls); rows = int(np.ceil(n_cls / cols))
    fig = plt.figure(figsize=(cols * 3.2, rows * 3.4))
    for c in range(n_cls):
        ax = fig.add_subplot(rows, cols, c + 1)
        GL.plot_skeleton(ax, mean_feat[c], title=f"{class_names[c]}", point_values=sal_norm[c])
    fig.suptitle("Landmark saliency (bigger / redder = the crossbar relies on it more)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(artifacts_dir, "landmark_saliency_final.png"), dpi=300); plt.close(fig)


# ============================================================
# 【D】Args Processing(把你前面設定的東西,轉成 NeuroSim 核心Code看得懂的格式)
# ============================================================

parser = argparse.ArgumentParser(description='PyTorch CIFAR-X Example')
parser.add_argument('--type', default='cifar10')
parser.add_argument('--batch_size', type=int, default=200)
parser.add_argument('--epochs', type=int, default=32)
parser.add_argument('--grad_scale', type=float, default=1)
parser.add_argument('--seed', type=int, default=117)
parser.add_argument('--log_interval', type=int, default=100)
parser.add_argument('--test_interval', type=int, default=1)
parser.add_argument('--logdir', default='log/default')
parser.add_argument('--decreasing_lr', default='200,250')
parser.add_argument('--wl_weight', type=int, default=2)
parser.add_argument('--wl_grad', type=int, default=8)
parser.add_argument('--wl_activate', type=int, default=8)
parser.add_argument('--wl_error', type=int, default=8)
parser.add_argument('--inference', default=0)
parser.add_argument('--onoffratio', default=10)
parser.add_argument('--cellBit', default=1)
parser.add_argument('--subArray', default=128)
parser.add_argument('--ADCprecision', default=5)
parser.add_argument('--vari', default=0)
parser.add_argument('--t', default=0)
parser.add_argument('--v', default=0)
parser.add_argument('--detect', default=0)
parser.add_argument('--target', default=0)
parser.add_argument('--nonlinearityLTP', default=0.01)
parser.add_argument('--nonlinearityLTD', default=-0.01)
parser.add_argument('--max_level', default=100)
parser.add_argument('--d2dVari', default=0)
parser.add_argument('--c2cVari', default=0)

args = parser.parse_args()
current_time = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')


def _apply_user_cfg_to_args(args):
    args.type = USER_CFG["type"]
    args.epochs = USER_CFG["epochs"]
    args.batch_size = USER_CFG["batch_size"]
    args.seed = USER_CFG["seed"]
    args.grad_scale = USER_CFG["grad_scale_init"]
    args.log_interval = USER_CFG["log_interval"]
    args.test_interval = USER_CFG["test_interval"]
    args.decreasing_lr = USER_CFG["decreasing_lr"]
    if USER_CFG["type"] == "gesture":   # [10.1] gesture-specific epochs / batch size
        if GESTURE_CFG.get("epochs"): args.epochs = GESTURE_CFG["epochs"]
        if GESTURE_CFG.get("batch_size"): args.batch_size = GESTURE_CFG["batch_size"]
        if GESTURE_CFG.get("grad_scale"): args.grad_scale = GESTURE_CFG["grad_scale"]
    
    ltp_ltd_suffix = ""
    if USER_CFG["CUSTOM_LTPLTD"]["enable"]:
        active_set_name = USER_CFG["CUSTOM_LTPLTD"]["active_set"]
        sets = USER_CFG["CUSTOM_LTPLTD"]["sets"]
        if active_set_name in sets:
            selected = sets[active_set_name]
            args.nonlinearityLTP = selected["LTP"]
            args.nonlinearityLTD = selected["LTD"]
            print(f"⚠️ [Config] Using Custom LTP/LTD Set '{active_set_name}': LTP={args.nonlinearityLTP}, LTD={args.nonlinearityLTD}")
            ltp_ltd_suffix = f"_{active_set_name}"
        else:
            if active_set_name != "all":
                print(f"❌ [Config] Set '{active_set_name}' not found! Using default.")
                args.nonlinearityLTP = USER_CFG["nonlinearityLTP"]
                args.nonlinearityLTD = USER_CFG["nonlinearityLTD"]
    else:
        args.nonlinearityLTP = USER_CFG["nonlinearityLTP"]
        args.nonlinearityLTD = USER_CFG["nonlinearityLTD"]

    if args.type == "cifar10":
        dataset_suffix = "_cifar10"
    elif args.type == "mnist":
        dataset_suffix = "_mnist"
    elif args.type == "gesture":        # [10.1]
        dataset_suffix = "_gesture"
    else: 
        dataset_suffix = "" 

    exp_name_with_suffix = USER_CFG["SAVING"]["exp_name"] + ltp_ltd_suffix + dataset_suffix
    
    #  [Improved] 智能路徑偵測
    if USER_CFG["SAVING"]["root_dir"]:
        args.logdir = os.path.join(USER_CFG["SAVING"]["root_dir"], exp_name_with_suffix)
    else:
        # 如果 user 沒設 root_dir，自動用當前腳本的目錄
        base_dir = os.path.dirname(os.path.abspath(__file__))
        args.logdir = os.path.join(base_dir, "log", exp_name_with_suffix)

    args.wl_activate = USER_CFG["wl_activate"]
    args.wl_error = USER_CFG["wl_error"]
    args.inference = USER_CFG["inference"]
    args.onoffratio = USER_CFG["onoffratio"]
    args.subArray = USER_CFG["subArray"]
    args.ADCprecision = USER_CFG["ADCprecision"]
    args.vari = USER_CFG["vari"]
    args.t = USER_CFG["t"]
    args.v = USER_CFG["v"]
    args.detect = USER_CFG["detect"]
    args.target = USER_CFG["target"]
    args.wl_weight = USER_CFG["wl_weight"]
    args.wl_grad = USER_CFG["wl_grad"]
    args.cellBit = USER_CFG["cellBit"]
    args.max_level = USER_CFG["max_level"]
    args.c2cVari = USER_CFG["c2cVari"]
    args.d2dVari = USER_CFG["d2dVari"]
    
    return args


# ============================================================
# 【E】實驗核心 (Modular Functions)
# ============================================================

def train_one_epoch(model_obj, train_loader, optimizer, epoch, args, logger, velocity, paramALTP, paramALTD, grad_scale, gamma, alpha, eta_tool):
    """ ✅ [Improved] 獨立的訓練函式 """
    model_obj.train()
    n_batches = len(train_loader)
    train_loss_sum = 0.0; train_correct = 0; train_total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        batch_t0 = time.time()
        indx_target = target.clone()
        if args.cuda: data, target = data.cuda(), target.cuda()
        data, target = Variable(data), Variable(target)
        optimizer.zero_grad()
        output = model_obj(data)
        loss = wage_util.SSE(output, target)
        loss.backward()

        j = 0
        for name, param in list(model_obj.named_parameters())[::-1]:
            velocity[j] = gamma * velocity[j] + alpha * param.grad.data
            param.grad.data = velocity[j]
            if param.grad.data.abs().max() > 0:
                param.grad.data = wage_quantizer.QG(
                    param.data, args.wl_weight, param.grad.data, args.wl_grad, grad_scale,
                    torch.from_numpy(paramALTP[j]).cuda() if args.cuda else torch.from_numpy(paramALTP[j]),
                    torch.from_numpy(paramALTD[j]).cuda() if args.cuda else torch.from_numpy(paramALTD[j]),
                    args.max_level, args.max_level
                )
            j += 1

        optimizer.step()
        for name, param in list(model_obj.named_parameters())[::-1]:
            param.data = wage_quantizer.W(param.data, param.grad.data, args.wl_weight, args.c2cVari)

        pred = output.data.max(1)[1]
        correct = pred.cpu().eq(indx_target).sum()
        train_correct += int(correct); train_total += int(len(data)); train_loss_sum += float(loss.data)

        if batch_idx % args.log_interval == 0 and batch_idx > 0:
            acc_b = float(correct) * 1.0 / len(data)
            logger('Train Epoch: {} [{}/{}] Loss: {:.6f} Acc: {:.4f} lr: {:.2e}'.format(epoch, batch_idx * len(data), len(train_loader.dataset), loss.data, acc_b, optimizer.param_groups[0]['lr']))
        
        eta_tool.tick_batch(time.time() - batch_t0)
        if USER_CFG["eta_print_every_batches"] > 0 and ((batch_idx + 1) % USER_CFG["eta_print_every_batches"] == 0):
            logger(f"[ETA] Left: {eta_tool.eta_for((n_batches - (batch_idx + 1)) + (args.epochs - epoch - 1) * n_batches)}")
            
    return train_loss_sum, train_correct, train_total


def test_one_epoch(model_obj, test_loader, epoch, args, logger, exp_type):
    """ ✅ [Improved] 獨立的測試函式 """
    model_obj.eval()
    test_loss = 0; correct = 0
    y_true_all = []; y_pred_all = []; s_img, s_true, s_pred = None, None, None

    # Hook logic for CIFAR10
    if exp_type == "cifar10": 
        hook_handle_list = hook.hardware_evaluation(model_obj, args.wl_weight, args.wl_activate, epoch)
    
    for i, (data, target) in enumerate(test_loader):
        if args.cuda: data, target = data.cuda(), target.cuda()
        with torch.no_grad():
            data, target = Variable(data), Variable(target)
            output = model_obj(data)
            test_loss += wage_util.SSE(output, target).data
            pred = output.data.max(1)[1]
            correct += pred.cpu().eq(target.cpu()).sum()
            
            # 收集最後一輪的資料做視覺化
            if USER_CFG["export_artifacts"] and epoch == args.epochs - 1:
                y_true_all.extend(target.cpu().numpy().tolist()); y_pred_all.extend(pred.cpu().numpy().tolist())
                if USER_CFG["export_sample_images_final"] and (s_img is None or s_img.size(0) < USER_CFG["sample_image_count"]):
                    # [10.1] keep collecting until the grid is full (gesture batches are small; MNIST/CIFAR unchanged)
                    if s_img is None:
                        s_img, s_true, s_pred = data.detach().cpu(), target.detach().cpu().numpy(), pred.detach().cpu().numpy()
                    else:
                        s_img = torch.cat([s_img, data.detach().cpu()])
                        s_true = np.concatenate([s_true, target.detach().cpu().numpy()]); s_pred = np.concatenate([s_pred, pred.detach().cpu().numpy()])

    if exp_type == "cifar10": 
        hook.remove_hook_list(hook_handle_list)

    test_loss /= len(test_loader)
    acc = 100. * correct / len(test_loader.dataset)
    logger('\tEpoch {} Test set: Avg loss: {:.4f}, Acc: {}/{} ({:.0f}%)'.format(epoch, test_loss, correct, len(test_loader.dataset), acc))
    
    return test_loss, acc, y_true_all, y_pred_all, (s_img, s_true, s_pred)


def run_one_experiment(args, exp_type):
    # 初始化 CSV
    NeuroSim_Out = np.array([["L_forward (s)", "L_activation gradient (s)", "L_weight gradient (s)", "L_weight update (s)", 
                              "E_forward (J)", "E_activation gradient (J)", "E_weight gradient (J)", "E_weight update (J)",
                              "L_forward_Peak (s)", "L_activation gradient_Peak (s)", "L_weight gradient_Peak (s)", "L_weight update_Peak (s)", 
                              "E_forward_Peak (J)", "E_activation gradient_Peak (J)", "E_weight gradient_Peak (J)", "E_weight update_Peak (J)",
                              "TOPS/W", "TOPS", "Peak TOPS/W", "Peak TOPS"]])
    np.savetxt("NeuroSim_Output.csv", NeuroSim_Out, delimiter=",", fmt='%s')
    if not os.path.exists('./NeuroSim_Results_Each_Epoch'): os.makedirs('./NeuroSim_Results_Each_Epoch')
    with open("PythonWrapper_Output.csv", 'w') as f: f.write("epoch,average loss,accuracy\n")
    with open("delta_dist.csv",'w') as f: f.write("1_mean,2_mean,3_mean,4_mean,5_mean,6_mean,7_mean,8_mean,1_std,2_std,3_std,4_std,5_std,6_std,7_std,8_std\n")
    with open("weight_dist.csv",'w') as f: f.write("1_mean,2_mean,3_mean,4_mean,5_mean,6_mean,7_mean,8_mean,1_std,2_std,3_std,4_std,5_std,6_std,7_std,8_std\n")

    args.type = exp_type
    
    # 路徑修正
    current_suffix = f"_{exp_type}"
    if not args.logdir.endswith(current_suffix): args.logdir = args.logdir + current_suffix

    misc.logger.init(args.logdir, 'train_log_' + current_time + f"_{exp_type}")
    logger = misc.logger.info
    misc.ensure_dir(args.logdir)
    logger("=================FLAGS==================")
    for k, v in args.__dict__.items(): logger('{}: {}'.format(k, v))
    logger("========================================")

    #  [Improved] 種子完全固定
    args.cuda = torch.cuda.is_available()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if args.cuda: torch.cuda.manual_seed(args.seed)

    # 載入 Dataset
    class_names = None
    if exp_type == "cifar10":
        train_loader, test_loader = dataset.get10(batch_size=args.batch_size, num_workers=1, data_root=os.path.join(tempfile.gettempdir(), os.path.join('public_dataset', 'pytorch')))
        model_obj = model.cifar10(args=args, logger=logger)
        class_names = CIFAR10_NAMES
    elif exp_type == "mnist":
        from torchvision import datasets as tv_datasets, transforms
        transform = transforms.Compose([transforms.ToTensor()])
        train_loader = torch.utils.data.DataLoader(tv_datasets.MNIST('./data', train=True, download=True, transform=transform), batch_size=args.batch_size, shuffle=True, num_workers=1)
        test_loader = torch.utils.data.DataLoader(tv_datasets.MNIST('./data', train=False, download=True, transform=transform), batch_size=args.batch_size, shuffle=False, num_workers=1)
        class_names = [str(i) for i in range(10)]
        model_obj = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, 1, 1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, 1, 1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Flatten(), torch.nn.Linear(64 * 7 * 7, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)
        )
    elif exp_type == "gesture":   # [10.1] MediaPipe hand landmarks (run gesture_prepare_dataset.py first)
        d = np.load(GESTURE_CFG["npz_path"], allow_pickle=False)
        class_names = [str(c) for c in d["class_names"]]
        train_set = GL.make_torch_dataset(d["X_train"], d["y_train"], augment=GESTURE_CFG["augment"])
        test_set = GL.make_torch_dataset(d["X_test"], d["y_test"], augment=False)
        g_loader = torch.Generator(); g_loader.manual_seed(args.seed)
        train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, generator=g_loader)
        test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=0)
        in_dim = int(d["X_train"].shape[1])
        model_obj = GL.build_gesture_mlp(in_dim, tuple(GESTURE_CFG["hidden"]), len(class_names))
        logger(f"[Gesture] {GESTURE_CFG['npz_path']}  train={len(train_set)}  test={len(test_set)}  classes={class_names}")
        for (lname, n_in, n_out, n_w, tiles) in GL.crossbar_footprint(model_obj, int(args.subArray)):
            logger(f"[Crossbar] layer {lname}: {n_in} x {n_out} = {n_w} synapses -> {tiles} subArray tile(s)")
        # everything the live demo needs to rebuild this exact network
        with open(os.path.join(args.logdir, "gesture_meta.json"), "w") as f:
            json.dump({"class_names": class_names, "in_dim": in_dim, "hidden": list(GESTURE_CFG["hidden"]),
                       "npz_path": os.path.abspath(GESTURE_CFG["npz_path"]),
                       "feature_spec": json.loads(str(d["feature_spec"])),
                       "ltpltd_mode": USER_CFG["ltpltd_mode"],
                       "nonlinearityLTP": float(args.nonlinearityLTP), "nonlinearityLTD": float(args.nonlinearityLTD),
                       "wl_weight": int(args.wl_weight), "c2cVari": float(args.c2cVari), "d2dVari": float(args.d2dVari),
                       "grad_scale": float(args.grad_scale), "batch_size": int(args.batch_size), "epochs": int(args.epochs)}, f, indent=2)
    else: raise ValueError("exp_type not supported")
    if args.cuda: model_obj.cuda()

    optimizer = optim.SGD(model_obj.parameters(), lr=1)
    decreasing_lr = list(map(int, args.decreasing_lr.split(',')))
    best_acc, old_file = 0, None
    t_begin = time.time()
    grad_scale = args.grad_scale
    gamma = USER_CFG["gamma"]; alpha = USER_CFG["alpha"]

    # Artifacts 設定
    artifacts_dir = args.logdir 
    if USER_CFG["export_artifacts"]: os.makedirs(artifacts_dir, exist_ok=True)
    curves_csv = os.path.join(artifacts_dir, "curves.csv")
    if USER_CFG["export_artifacts"] and USER_CFG["export_curves"]:
        with open(curves_csv, "w", newline="") as f: csv.writer(f).writerow(["epoch", "train_loss", "train_acc(%)", "test_loss", "test_acc(%)"])

    # 參數初始化
    paramALTP = {}; paramALTD = {}
    k = 0
    for layer in list(model_obj.parameters())[::-1]:
        if USER_CFG["ltpltd_mode"] == "ideal":
            # [10.1] was torch.zeros_like(): NL = 0 -> A = 0 -> NonlinearWeight() is a step function
            #        (1 pulse = full swing to +/-1, 0 pulses = 0/0 = NaN). Use NeuroSim's near-linear default.
            NL_LTP = torch.ones_like(layer) * 0.01; NL_LTD = torch.ones_like(layer) * -0.01
        else: # device or symmetric
            d2dVariation = torch.normal(torch.zeros_like(layer), args.d2dVari * torch.ones_like(layer))
            NL_LTP = torch.ones_like(layer) * args.nonlinearityLTP + d2dVariation
            NL_LTD = torch.ones_like(layer) * args.nonlinearityLTD + d2dVariation
            
        paramALTP[k] = wage_quantizer.GetParamA(NL_LTP.cpu().numpy()) * args.max_level
        paramALTD[k] = wage_quantizer.GetParamA(NL_LTD.cpu().numpy()) * args.max_level
        k += 1

    eta_tool = ETA()

    try:
        if args.cellBit != args.wl_weight: print("Warning: Weight precision should be the same as the cell precison !")
        
        # 建立 Velocity Dictionary (必須在 Loop 外面)
        velocity = {}; i = 0
        for layer in list(model_obj.parameters())[::-1]: velocity[i] = torch.zeros_like(layer); i += 1

        for epoch in range(args.epochs):
            if epoch in decreasing_lr: grad_scale = grad_scale / 8.0
            logger("training phase")
            
            # 1. 執行 Training Step
            train_loss_sum, train_correct, train_total = train_one_epoch(
                model_obj, train_loader, optimizer, epoch, args, logger, 
                velocity, paramALTP, paramALTD, grad_scale, gamma, alpha, eta_tool
            )

            elapse_time = time.time() - t_begin
            logger("Elapsed {:.2f}s, {:.2f} s/epoch".format(elapse_time, elapse_time / (epoch + 1)))
            misc.model_save(model_obj, os.path.join(args.logdir, 'latest.pth'))

            # 記錄權重分佈
            if not os.path.exists('./layer_record'): os.makedirs('./layer_record')
            if os.path.exists('./layer_record/trace_command.sh'): os.remove('./layer_record/trace_command.sh')
            delta_std = []; delta_mean = []; w_std = []; w_mean = []; oldWeight = {}; k = 0
            for name, param in list(model_obj.named_parameters()):
                oldWeight[k] = param.data + param.grad.data; k += 1
                delta_std.append(torch.std(param.grad.data).item()); delta_mean.append(torch.mean(param.grad.data).item())
                w_std.append(torch.std(param.data).item()); w_mean.append(torch.mean(param.data).item())
            with open("delta_dist.csv", 'ab') as f: np.savetxt(f, [np.array(delta_mean + delta_std)], delimiter=",", fmt='%f')
            with open("weight_dist.csv", 'ab') as f: np.savetxt(f, [np.array(w_mean + w_std)], delimiter=",", fmt='%f')
            if exp_type == "cifar10":
                h = 0
                for m in model_obj.features.modules():
                    if isinstance(m, (QConv2d, QLinear)): hook.write_matrix_weight((oldWeight[h]).cpu().data.numpy(), f'./layer_record/weightOld{m.name}.csv'); h += 1
                for m in model_obj.classifier.modules():
                    if isinstance(m, QLinear): hook.write_matrix_weight((oldWeight[h]).cpu().data.numpy(), f'./layer_record/weightOld{m.name}.csv'); h += 1

            # 2. 執行 Testing Step
            if epoch % args.test_interval == 0:
                logger("testing phase")
                test_loss, acc, y_true_all, y_pred_all, samples_data = test_one_epoch(
                    model_obj, test_loader, epoch, args, logger, exp_type
                )
                
                with open("PythonWrapper_Output.csv", "ab") as f: np.savetxt(f, [[epoch, test_loss.cpu().item(), acc.cpu().item()]], delimiter=",", fmt='%f')
                if acc > best_acc:
                    new_file = os.path.join(args.logdir, 'best-{}.pth'.format(epoch))
                    misc.model_save(model_obj, new_file, old_file=old_file, verbose=True)
                    best_acc = acc; old_file = new_file
                if exp_type == "cifar10": call(["/bin/bash", "./layer_record/trace_command.sh"])
                if USER_CFG["export_artifacts"] and USER_CFG["export_curves"]:
                    n_batches = len(train_loader)
                    with open(curves_csv, "a", newline="") as f: csv.writer(f).writerow([epoch, train_loss_sum/max(n_batches,1), (train_correct/max(train_total,1))*100, test_loss.item(), acc.item()])

            # 3. 輸出最終 Artifacts
            if USER_CFG["export_artifacts"] and epoch == args.epochs - 1:
                if USER_CFG["export_confusion_matrix_final"]:
                    cm = compute_confusion_matrix(y_true_all, y_pred_all, len(class_names))   # [10.1] was fixed at 10
                    my_cmap = 'Greens' if exp_type == 'cifar10' else 'Blues'
                    save_confusion_matrix(cm, os.path.join(artifacts_dir, "confusion_final.png"), os.path.join(artifacts_dir, "confusion_final.csv"), 
                                          USER_CFG["confusion_normalize"], class_names, cmap=my_cmap,
                                          vmax=(None if exp_type == "gesture" else 1000))   # [10.1] auto colour scale for small test sets
                if USER_CFG["export_per_class_accuracy_final"]:
                    cm = compute_confusion_matrix(y_true_all, y_pred_all, len(class_names))   # [10.1]
                    with open(os.path.join(artifacts_dir, "per_class_accuracy_final.csv"), "w", newline="") as f:
                        w = csv.writer(f); w.writerow(["class", "name", "accuracy(%)"])
                        for k, v in per_class_accuracy_from_cm(cm).items(): w.writerow([k, class_names[k] if class_names else str(k), v * 100.0])
                if USER_CFG["export_sample_images_final"] and samples_data[0] is not None:
                    s_img, s_true, s_pred = samples_data
                    out_png = os.path.join(artifacts_dir, "samples_final.png")
                    if exp_type == "cifar10": save_cifar_grid(s_img[:USER_CFG["sample_image_count"]], s_true[:USER_CFG["sample_image_count"]], s_pred[:USER_CFG["sample_image_count"]], out_png, class_names, USER_CFG["sample_image_count"], USER_CFG["cifar_mean"], USER_CFG["cifar_std"])
                    elif exp_type == "gesture": save_gesture_grid(s_img, s_true, s_pred, out_png, class_names, USER_CFG["sample_image_count"])   # [10.1]
                    else: save_mnist_grid(s_img[:USER_CFG["sample_image_count"]], s_true[:USER_CFG["sample_image_count"]], s_pred[:USER_CFG["sample_image_count"]], out_png, USER_CFG["sample_image_count"])
                if USER_CFG["export_weight_histogram_final"]: 
                    save_weight_histograms(model_obj, os.path.join(artifacts_dir, "weight_hist_final.png"))
                if USER_CFG["export_curves"]: 
                    save_curves_plot(curves_csv, os.path.join(artifacts_dir, "curves.png"))
                if USER_CFG["export_cam_final"]: 
                    save_cam_images(model_obj, exp_type, test_loader, artifacts_dir, USER_CFG["cifar_mean"], USER_CFG["cifar_std"], class_names, USER_CFG["cam_sample_count"], USER_CFG["cam_target"], args.cuda)
                    if exp_type == "gesture":   # [10.1] Grad-CAM needs a conv layer; landmarks get a saliency map instead
                        save_landmark_saliency(model_obj, test_loader, artifacts_dir, class_names, args.cuda)
                if USER_CFG.get("export_verification_per_class", True):
                     out_v_png = os.path.join(artifacts_dir, "verification_per_class.png")
                     save_per_class_verification(model_obj, test_loader, out_v_png, class_names, USER_CFG["cifar_mean"], USER_CFG["cifar_std"], args.cuda, exp_type)

                logger(f"[Artifacts] saved to: {artifacts_dir}")

    except Exception as e: import traceback; traceback.print_exc()
    finally: 
        logger("Total Elapse: {:.2f}, Best Result: {:.3f}%".format(time.time() - t_begin, best_acc))
        
        final_path = os.path.abspath(artifacts_dir)
        print(f"\033[92m✅ [{exp_type.upper()}] Experiment Finished! Saved to: {final_path}\033[0m") 
        #  放個可愛的綠色勾勾有助於提升心情,他存完會跳出路徑大家點一下就會自動跳過去了

        #  [Improved] GPU 記憶體清理(書偉擔心大家的 GPU 記憶體會被吃光,這邊放一個清理的動作，不喜歡可以刪掉)
        del model_obj, optimizer, train_loader, test_loader
        if args.cuda: 
            torch.cuda.empty_cache()
            print("🧹 GPU Memory Cleaned.")


# ============================================================
# 【F】Main Loop
# ============================================================

if __name__ == "__main__":
    
    # 1. 決定要跑哪些 Group
    groups_to_run = []
    if USER_CFG["CUSTOM_LTPLTD"]["enable"] and USER_CFG["CUSTOM_LTPLTD"]["active_set"] == "all":
        groups_to_run = list(USER_CFG["CUSTOM_LTPLTD"]["sets"].keys())
    else:
        groups_to_run = [USER_CFG["CUSTOM_LTPLTD"]["active_set"]]

    # 2. 開始批次執行
    for g_name in groups_to_run:
        print(f"\n\n{'#'*60}")
        print(f" STARTING BATCH: {g_name}")
        print(f"{'#'*60}\n")
        
        # 切換到當前 Group
        if USER_CFG["CUSTOM_LTPLTD"]["enable"]:
            USER_CFG["CUSTOM_LTPLTD"]["active_set"] = g_name
        
        # 重新初始化參數
        curr_args = parser.parse_args()
        curr_args = _apply_user_cfg_to_args(curr_args)

        # 執行實驗
        if USER_CFG["type"] == "both":
            run_one_experiment(curr_args, "cifar10")
            run_one_experiment(curr_args, "mnist")
        else:
            run_one_experiment(curr_args, USER_CFG["type"])
            
    print("\n\n ALL TASKS FINISHED! ")