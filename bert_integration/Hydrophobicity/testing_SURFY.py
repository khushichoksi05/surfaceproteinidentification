# Goal: Assess the metrics of SURFY
# How: Fit the RandomForest classifier of SURFY on the datasets and report metrics
import pandas as pd
import random
import statistics
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score,precision_score,recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from split import *
import os

# random.seed(42)
# train = pd.read_csv('train.csv')
# val = pd.read_csv('val.csv')
# test = pd.read_csv('test_2.csv')
# y = train.surface
# X = train.drop(['surface'],axis=1)
# X = X.drop(['accession','name'],axis=1)
# yt = val.surface
# Xt = val.drop(['surface'],axis=1)
# Xt = Xt.drop(['accession','name'],axis=1)

# # random forest classifier
# rf = RandomForestClassifier(n_estimators=501,criterion='gini',random_state=42)
# # evaluate through cross-validation
# cmetrics=[]
# cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='accuracy').mean())
# cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='precision_macro').mean())
# cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='recall_macro').mean())
# cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='roc_auc_ovr').mean())

# # Fit and predict on validation set
# rf.fit(X,y)
# pred=rf.predict(Xt)
# yt_bin = label_binarize(yt, classes=[0, 1, 2])
# pred_proba = rf.predict_proba(Xt)
# print("validation here")
# # plotting ROC-Curve
# for i in range(3):
#     print("validation ", i)
#     fpr, tpr, _ = roc_curve(yt_bin[:, i], pred_proba[:, i])
#     roc_auc = auc(fpr, tpr)
#     plt.title(f'ROC Curve (Class {i} vs Rest) - Validation')
#     plt.plot(fpr, tpr, 'b', label=f'AUC (Class 0) = {roc_auc:.2f}')
#     plt.legend(loc='lower right')
#     plt.plot([0, 1], [0, 1.2], 'r--')
#     plt.xlim([0, 1])
#     plt.ylim([0, 1.2])
#     plt.ylabel('True Positive Rate')
#     plt.xlabel('False Positive Rate')
#     plt.savefig(f'output_figures/hydro/average/ROC_curve_val_SURFY_class{i}.png', bbox_inches='tight')
#     plt.clf()

# # evaluate on the validation set
# metrics=[]
# print("validation")
# metrics.append(accuracy_score(yt,pred))
# metrics.append(precision_score(yt,pred, average = "macro"))
# metrics.append(recall_score(yt,pred, average = "macro"), )
# yt_bin = label_binarize(yt, classes=[0, 1, 2])
# metrics.append(roc_auc_score(yt_bin, pred_proba, multi_class="ovr", average="macro"))
# names=['Accuracy','Precision','Recall','Area under ROC curve']

# # Merge train + val for final training
# train_combined = pd.concat([train, val], axis=0)
# y = train_combined['surface']
# X = train_combined.drop(['surface', 'accession', 'name'], axis=1)
# yt = test['surface']
# Xt = test.drop(['surface', 'accession', 'name'], axis=1)

# # evaluate cross-validation after training on (training+validation) data
# ctmetrics=[]
# print("training")
# ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='accuracy').mean())
# ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='precision_macro').mean())
# ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='recall_macro').mean())
# ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='roc_auc_ovr').mean())

# # Train and Evaluate on the test set
# rf.fit(X,y)
# pred=rf.predict(Xt)
# yt_prob = rf.predict_proba(Xt)
# yt_bin = label_binarize(yt, classes=[0, 1, 2])

# # plotting ROC-Curve for the test sets
# for i in range(3):
#     print(f'Test ROC {i}')
#     fpr, tpr, threshold = roc_curve(yt_bin[:,i], yt_prob[:,i])
#     roc_auc=auc(fpr,tpr)
#     plt.figure()
#     plt.title(f'ROC Curve (Class {i} vs Rest) - Test')
#     plt.plot(fpr, tpr, 'b', label = 'AUC = %0.2f' % roc_auc)
#     plt.legend(loc = 'lower right')
#     plt.plot([0, 1], [0, 1.2],'r--')
#     plt.xlim([0, 1])
#     plt.ylim([0, 1.2])
#     plt.ylabel('True Positive Rate')
#     plt.xlabel('False Positive Rate')
#     plt.savefig(f'output_figures/hydro/average/ROC_curve_test_SURFY_class{i}.png',bbox_inches='tight')
#     plt.clf()

# # evaluate on the test set
# tmetrics=[]
# print("metrics")
# tmetrics.append(accuracy_score(yt,pred))
# tmetrics.append(precision_score(yt, pred, average='macro'))
# tmetrics.append(recall_score(yt, pred, average='macro'))
# tmetrics.append(roc_auc_score(yt_bin, yt_prob, multi_class='ovr', average='macro'))

# # Compile results into a table
# names = ['Accuracy', 'Precision', 'Recall', 'Area under ROC curve']
# results = np.column_stack((names, cmetrics, metrics, ctmetrics, tmetrics))
# results_df = pd.DataFrame(results, columns=[
#     'Metrics', 'Crossval_Validation', 'Validation',
#     'Crossval_Testset', 'Testset'
# ])

# results_df.to_csv('output_figures/hydro/average/performance_estimates_SURFY.csv',encoding='utf-8',index=False)
# print(confusion_matrix(yt,pred))

# names = X.columns.tolist()
# rf_fi = rf.feature_importances_.tolist()

# importances_df = pd.DataFrame({
#     'Feature': names,
#     'Importance': rf_fi
# })

# importances_df.to_csv('output_figures/hydro/average/feature_importances.csv', encoding='utf-8', index=False)

# test['predicted'] = pred

# # Extract false positives, false negatives, and true negatives
# false_positives = []
# false_negatives = []
# true_negatives = []

# for i in range(3):
#     # False Positives: predicted == i but actual != i
#     fp = test[(test['predicted'] == i) & (test['surface'] != i)].copy()
#     fp['error_type'] = f'Class_{i}_FalsePositive'
#     false_positives.append(fp)

#     # False Negatives: predicted != i but actual == i
#     fn = test[(test['predicted'] != i) & (test['surface'] == i)].copy()
#     fn['error_type'] = f'Class_{i}_FalseNegative'
#     false_negatives.append(fn)

#     # True Negatives: predicted != i and actual != i
#     tn = test[(test['predicted'] != i) & (test['surface'] != i)].copy()
#     tn['error_type'] = f'Class_{i}_TrueNegative'
#     true_negatives.append(tn)

# # Combine all into one DataFrame
# error_df = pd.concat(false_positives + false_negatives + true_negatives, ignore_index=True)
# error_df = error_df[['accession', 'name', 'surface', 'predicted', 'error_type']]
# error_df = pd.DataFrame(error_df)
# error_df.to_csv("output_figures/hydro/false_values/false_values.csv")


files = os.listdir("DataSets/hydrophobicity/Chosen_Data_Set")

true_positives = []

# Only files (excluding directories)
file_names = [f for f in files if os.path.isfile(os.path.join("DataSets/hydrophobicity/Chosen_Data_Set", f))]
# This is the .DS_Store File
file_names.pop(1)
print(file_names)
random.seed(42)
for file_val in file_names:
    train_data(file_val)
    print(f"trained: {file_val[:-4]}")
    train = pd.read_csv('train.csv')
    val = pd.read_csv('val.csv')
    test = pd.read_csv('test_2.csv')
    y = train.surface
    X = train.drop(['surface'],axis=1)
    X = X.drop(['accession','name'],axis=1)
    yt = val.surface
    Xt = val.drop(['surface'],axis=1)
    Xt = Xt.drop(['accession','name'],axis=1)

    # random forest classifier
    rf = RandomForestClassifier(n_estimators=501,criterion='gini',random_state=42)
    # evaluate through cross-validation
    cmetrics=[]
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='accuracy').mean())
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='precision_macro').mean())
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='recall_macro').mean())
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='roc_auc_ovr').mean())

    # Fit and predict on validation set
    rf.fit(X,y)
    pred=rf.predict(Xt)
    yt_bin = label_binarize(yt, classes=[0, 1, 2])
    pred_proba = rf.predict_proba(Xt)
    print("validation here")
    # plotting ROC-Curve
    # for i in range(3):
    #     print("validation ", i)
    #     fpr, tpr, _ = roc_curve(yt_bin[:, i], pred_proba[:, i])
    #     roc_auc = auc(fpr, tpr)
    #     plt.title(f'ROC Curve (Class {i} vs Rest) - Validation')
    #     plt.plot(fpr, tpr, 'b', label=f'AUC (Class 0) = {roc_auc:.2f}')
    #     plt.legend(loc='lower right')
    #     plt.plot([0, 1], [0, 1.2], 'r--')
    #     plt.xlim([0, 1])
    #     plt.ylim([0, 1.2])
    #     plt.ylabel('True Positive Rate')
    #     plt.xlabel('False Positive Rate')
    #     plt.savefig(f'output_figures/hydro/average/ROC_curve_val_SURFY_class{i}.png', bbox_inches='tight')
    #     plt.clf()

    # evaluate on the validation set
    metrics=[]
    print("validation")
    metrics.append(accuracy_score(yt,pred))
    metrics.append(precision_score(yt,pred, average = "macro"))
    metrics.append(recall_score(yt,pred, average = "macro"), )
    yt_bin = label_binarize(yt, classes=[0, 1, 2])
    metrics.append(roc_auc_score(yt_bin, pred_proba, multi_class="ovr", average="macro"))
    names=['Accuracy','Precision','Recall','Area under ROC curve']

    # Merge train + val for final training
    train_combined = pd.concat([train, val], axis=0)
    y = train_combined['surface']
    X = train_combined.drop(['surface', 'accession', 'name'], axis=1)
    yt = test['surface']
    Xt = test.drop(['surface', 'accession', 'name'], axis=1)

    # evaluate cross-validation after training on (training+validation) data
    ctmetrics=[]
    print("training")
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='accuracy').mean())
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='precision_macro').mean())
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='recall_macro').mean())
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='roc_auc_ovr').mean())

    # Train and Evaluate on the test set
    rf.fit(X,y)
    pred=rf.predict(Xt)
    yt_prob = rf.predict_proba(Xt)
    yt_bin = label_binarize(yt, classes=[0, 1, 2])

    # plotting ROC-Curve for the test sets
    # for i in range(3):
    #     print(f'Test ROC {i}')
    #     fpr, tpr, threshold = roc_curve(yt_bin[:,i], yt_prob[:,i])
    #     roc_auc=auc(fpr,tpr)
    #     plt.figure()
    #     plt.title(f'ROC Curve (Class {i} vs Rest) - Test')
    #     plt.plot(fpr, tpr, 'b', label = 'AUC = %0.2f' % roc_auc)
    #     plt.legend(loc = 'lower right')
    #     plt.plot([0, 1], [0, 1.2],'r--')
    #     plt.xlim([0, 1])
    #     plt.ylim([0, 1.2])
    #     plt.ylabel('True Positive Rate')
    #     plt.xlabel('False Positive Rate')
    #     plt.savefig(f'output_figures/hydro/average/ROC_curve_test_SURFY_class{i}.png',bbox_inches='tight')
    #     plt.clf()

    # evaluate on the test set
    tmetrics=[]
    print("metrics")
    tmetrics.append(accuracy_score(yt,pred))
    tmetrics.append(precision_score(yt, pred, average='macro'))
    tmetrics.append(recall_score(yt, pred, average='macro'))
    tmetrics.append(roc_auc_score(yt_bin, yt_prob, multi_class='ovr', average='macro'))

    # Compile results into a table
    names = ['Accuracy', 'Precision', 'Recall', 'Area under ROC curve']
    results = np.column_stack((names, cmetrics, metrics, ctmetrics, tmetrics))
    results_df = pd.DataFrame(results, columns=[
        'Metrics', 'Crossval_Validation', 'Validation',
        'Crossval_Testset', 'Testset'
    ])

    # results_df.to_csv('output_figures/hydro/average/performance_estimates_SURFY.csv',encoding='utf-8',index=False)
    # print(confusion_matrix(yt,pred))

    names = X.columns.tolist()
    rf_fi = rf.feature_importances_.tolist()

    importances_df = pd.DataFrame({
        'Feature': names,
        'Importance': rf_fi
    })

    # importances_df.to_csv('output_figures/hydro/average/feature_importances.csv', encoding='utf-8', index=False)

    test['predicted'] = pred

    # Extract false positives, false negatives, and true negatives
    false_positives = []
    false_negatives = []
    true_negatives = []

    for i in range(3):
        # False Positives: predicted == i but actual != i
        fp = test[(test['predicted'] == i) & (test['surface'] != i)].copy()
        fp['error_type'] = f'Class_{i}_FalsePositive'
        false_positives.append(fp)

        # False Negatives: predicted != i but actual == i
        fn = test[(test['predicted'] != i) & (test['surface'] == i)].copy()
        fn['error_type'] = f'Class_{i}_FalseNegative'
        false_negatives.append(fn)

        # True Negatives: predicted != i and actual != i
        tn = test[(test['predicted'] != i) & (test['surface'] != i)].copy()
        tn['error_type'] = f'Class_{i}_TrueNegative'
        true_negatives.append(tn)
        
        # True Positives
        tp = test[(test['predicted'] == i) & (test['surface'] == i)][['accession', 'name', 'surface', 'predicted']]
        true_positives.append(tp)

    print(true_positives)
    # Combine all into one DataFrame
    error_df = pd.concat(false_positives + false_negatives + true_negatives, ignore_index=True)
    error_df = error_df[['accession', 'name', 'surface', 'predicted', 'error_type']]
    error_df = pd.DataFrame(error_df)
    error_df.to_csv(f"output_figures/hydro/false_values/{file_val[:-4]}.csv")

true_positives = pd.concat(true_positives, ignore_index=True)
true_positives = true_positives.drop_duplicates(subset=['accession'])
pd.DataFrame(true_positives).to_csv("output_figures/hydro/trueval.csv",  index=False)
