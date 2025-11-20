from __future__ import print_function
import argparse
import os
import sys
import warnings
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.utils.class_weight import compute_class_weight
from utils.file_utils import save_pkl, load_pkl
from utils.utils import *
from utils.core_utils import train
from dataset_modules.dataset_generic import Generic_MIL_Dataset

# 彻底过滤警告
warnings.filterwarnings("ignore")

class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "w")
        
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        
    def flush(self):
        pass

def seed_torch(seed=7):
    import random
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main(args):
    # 初始化日志
    if not os.path.isdir(args.results_dir):
        os.makedirs(args.results_dir)
    log_path = os.path.join(args.results_dir, f'training_log_{args.exp_code}.txt')
    sys.stdout = Logger(log_path)

    seed_torch(args.seed)

    # 加载数据集
    print("\nLoading Dataset...")
    dataset = Generic_MIL_Dataset(
        csv_path=args.csv_path,
        data_dir=os.path.join(args.data_root_dir, 'tumor_subtyping_resnet_features'),
        shuffle=False,
        seed=args.seed,
        print_info=True,
        label_dict={0:0, 1:1, 2:2},
        label_col='label',
        patient_strat=True,
        ignore=[]
    )

    # 设置关键参数
    args.n_classes = len(np.unique(dataset.slide_data['label'].values))
    print(f"\nNumber of classes: {args.n_classes}")

    # 计算增强权重
    labels = dataset.slide_data['label'].values
    classes, counts = np.unique(labels, return_counts=True)
    base_weights = compute_class_weight('balanced', classes=classes, y=labels)
    enhanced_weights = base_weights.copy()
    enhanced_weights[1] *= 3.0  # 增强类别1权重
    
    print(f"Class Distribution: {dict(zip(classes, counts))}")
    print(f"Enhanced Weights: {dict(zip(classes, enhanced_weights))}")
    
    args.class_weights = torch.tensor(enhanced_weights, dtype=torch.float32).to(device)

    # 交叉验证
    print("\nStarting Training...")
    all_test_auc, all_val_auc = [], []
    all_test_acc, all_val_acc = [], []
    
    for fold in range(args.k):
        print(f"\n{'='*50}")
        print(f"Training Fold {fold}")
        print(f"{'='*50}")
        
        # 数据分割
        split_path = os.path.join(args.split_dir, f'splits_{fold}.csv')
        train_dataset, val_dataset, test_dataset = dataset.return_splits(
            from_id=False,
            csv_path=split_path
        )

        # 加权采样器
        train_labels = train_dataset.slide_data['label'].values
        sample_weights = args.class_weights[train_labels]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )

        # 数据加载器
        train_loader = DataLoader(
            train_dataset, batch_size=1, sampler=sampler,
            num_workers=args.num_workers, collate_fn=collate_features
        )
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

        # 训练模型
        results, test_auc, val_auc, test_acc, val_acc = train(
            datasets=(train_dataset, val_dataset, test_dataset),
            cur=fold,
            args=args
        )

        # 记录结果
        all_test_auc.append(test_auc)
        all_val_auc.append(val_auc)
        all_test_acc.append(test_acc)
        all_val_acc.append(val_acc)

        # 保存结果
        save_pkl(os.path.join(args.results_dir, f'fold_{fold}_results.pkl'), results)
        print(f"\nFold {fold} Results:")
        print(f"Val Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")

    # 生成最终报告
    final_df = pd.DataFrame({
        'folds': range(args.k),
        'test_auc': all_test_auc,
        'val_auc': all_val_auc,
        'test_acc': all_test_acc,
        'val_acc': all_val_acc
    })
    
    # 添加平均值行
    mean_row = pd.DataFrame({
        'folds': ['mean'],
        'test_auc': [np.mean(all_test_auc)],
        'val_auc': [np.mean(all_val_auc)],
        'test_acc': [np.mean(all_test_acc)],
        'val_acc': [np.mean(all_val_acc)]
    })
    final_df = pd.concat([final_df, mean_row])
    
    csv_path = os.path.join(args.results_dir, 'summary.csv')
    final_df.to_csv(csv_path, index=False)
    
    print("\nTraining Completed!")
    print(f"Results saved to: {csv_path}")
    print(f"Log saved to: {log_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Breast Cancer Recurrence Risk Prediction')
    
    # 必需参数
    parser.add_argument('--data_root_dir', type=str, required=True)
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--exp_code', type=str, required=True)
    
    # 可选参数
    parser.add_argument('--split_dir', type=str, default='splits')
    parser.add_argument('--model_type', choices=['clam_sb', 'clam_mb'], default='clam_sb')
    parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small')  # 新增model_size参数
    parser.add_argument('--bag_loss', choices=['svm', 'ce', 'focal'], default='focal')
    parser.add_argument('--B', type=int, default=10)
    parser.add_argument('--embed_dim', type=int, default=1024)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--reg', type=float, default=1e-4)
    parser.add_argument('--drop_out', type=float, default=0.5)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--k', type=int, default=10)
    parser.add_argument('--results_dir', type=str, default='./results')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--inst_loss', choices=['svm', 'ce'], default='svm')
    parser.add_argument('--opt', type=str, choices=['adam', 'sgd'], default='adam')
    parser.add_argument('--bag_weight', type=float, default=0.7)
    parser.add_argument('--testing', action='store_true', default=False, help='Enable testing mode (no training)')
    parser.add_argument('--weighted_sample', action='store_true', default=False, help='enable weighted sampling')
    parser.add_argument('--no_inst_cluster', action='store_true', default=False, help='disable instance-level clustering')
    
    # 新增log_data参数
    parser.add_argument('--log_data', action='store_true', help='Enable tensorboard logging')
    parser.add_argument('--subtyping', action='store_true')
    parser.add_argument('--early_stopping', action='store_true')
    parser.add_argument('--warmup_epochs', type=int, default=5)
    parser.add_argument('--label_smoothing', type=float, default=0.0)
    parser.add_argument('--patience', type=int, default=20)
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    main(args)