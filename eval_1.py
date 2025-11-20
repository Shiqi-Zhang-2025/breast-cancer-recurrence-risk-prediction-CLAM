from __future__ import print_function
import argparse
import torch
import os
import pandas as pd
from types import SimpleNamespace
from utils.utils import *
from dataset_modules.dataset_generic import Generic_MIL_Dataset
from utils.eval_utils import *

parser = argparse.ArgumentParser(description='CLAM Evaluation Script')
parser.add_argument('--data_root_dir', type=str, required=True)
parser.add_argument('--ckpt_path', type=str, required=True)
parser.add_argument('--split_csv', type=str, required=True)
parser.add_argument('--output_csv', type=str, required=True)
parser.add_argument('--model_type', type=str, default='clam_sb')
parser.add_argument('--model_size', type=str, default='small')
parser.add_argument('--drop_out', type=float, default=0.25)
parser.add_argument('--embed_dim', type=int, default=1024)

args = parser.parse_args()

def load_test_set():
    dataset = Generic_MIL_Dataset(
        csv_path='dataset_csv/tumor_subtyping_dummy_clean.csv',
        data_dir=os.path.join(args.data_root_dir, 'tumor_subtyping_resnet_features'),
        shuffle=False,
        print_info=True,
        label_dict={0:0, 1:1, 2:2},
        patient_strat=False,
        ignore=[]
    )
    return dataset.return_splits(from_id=False, csv_path=args.split_csv)[2]

def save_simple_results(df):
    result_df = df[['slide_id', 'Y', 'Y_hat']].copy()
    result_df.columns = ['slide_id', 'true_label', 'pred_label']
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    result_df.to_csv(args.output_csv, index=False)
    print(f"Results saved to {args.output_csv}")

if __name__ == "__main__":
    model_args = SimpleNamespace(
        model_type=args.model_type,
        model_size=args.model_size,
        drop_out=args.drop_out,
        n_classes=3,
        embed_dim=args.embed_dim,
        micro_average=False
    )
    
    test_dataset = load_test_set()
    
    model, _, _, _, df = eval(
        test_dataset,
        args=model_args,
        ckpt_path=args.ckpt_path
    )
    
    save_simple_results(df)