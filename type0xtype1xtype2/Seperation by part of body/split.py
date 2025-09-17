# Goal: Prepare Train, Validation and Test datasets
# How: Split them into Train/Test and then Train/Validation
import pandas as pd
import random
import statistics
import numpy as np 
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
random.seed(42)
type_tree = "Tree"
# df = pd.read_csv('average_tmlen.csv')

# # split into train / test data
# train,test = train_test_split(df, shuffle=True, random_state=42,
#                               test_size=0.1)

# # split train data into train / validation data
# train,val = train_test_split(train,shuffle=True,random_state=42,
#                              test_size=0.1)

# train.to_csv('train.csv',encoding='utf-8',index=False)
# val.to_csv('val.csv',encoding='utf-8',index=False)
# test.to_csv('test_2.csv',encoding='utf-8',index=False)

def train_data(input_file_name, type_tree):
    
    # split into train / test data
    train,test = train_test_split(input_file_name, shuffle=True, random_state=42,
                                test_size=0.1)

    # split train data into train validation data
    train,val = train_test_split(input_file_name,shuffle=True,random_state=42,
                                test_size=0.1)

    train.to_csv(f'Output/Multiclass/{type_tree}/split/train.csv',encoding='utf-8',index=False)
    val.to_csv(f'Output/Multiclass/{type_tree}/split/val.csv',encoding='utf-8',index=False)
    test.to_csv(f'Output/Multiclass/{type_tree}/split/test.csv',encoding='utf-8',index=False)


def train_binary_data(input_file_name, train_path):
    df = pd.read_csv(f'Training/Training_files/output/training/{input_file_name}.csv')

    # First split: train+val vs test
    train_val, test = train_test_split(
        df, test_size=0.1, random_state=42, shuffle=True, stratify=df['Surface']
    )

    # Second split: train vs val
    train, val = train_test_split(
        train_val, test_size=0.1, random_state=42, shuffle=True, stratify=train_val['Surface']
    )

    # Save the splits
    pd.DataFrame(train).to_csv(f'Output/{train_path}/{input_file_name}/split/train.csv', encoding='utf-8', index=False)
    pd.DataFrame(val).to_csv(f'Output/{train_path}/{input_file_name}/split/val.csv', encoding='utf-8', index=False)
    pd.DataFrame(test).to_csv(f'Output/{train_path}/{input_file_name}/split/test.csv', encoding='utf-8', index=False)
