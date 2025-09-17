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
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from mpl_toolkits.mplot3d import Axes3D
import plotly.express as px
import plotly.io as pio
from sklearn import tree
import graphviz 
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import cross_validate
from sklearn.ensemble import StackingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt


pio.renderers.default = "browser"  # Open in web browser instead of inline
type_of_decision = "stacked"

    
training_data = pd.read_csv("Training/Multiclass_Training/output/multiclass.csv")
true_positives = []


random.seed(42)
train_data(training_data, type_of_decision)

train = pd.read_csv(f'Output/Multiclass/{type_of_decision}/split/train.csv')
val = pd.read_csv(f'Output/Multiclass/{type_of_decision}/split/val.csv')
test = pd.read_csv(f'Output/Multiclass/{type_of_decision}/split/test.csv')

# train['Surface'] -= 1
# val['Surface'] -= 1
# test['Surface'] -= 1

y = train.Surface
X = train.drop(['Surface'],axis=1)
X = X.drop(['Protein','Name'],axis=1)
yt = val.Surface
Xt = val.drop(['Surface'],axis=1)
Xt = Xt.drop(['Protein','Name'],axis=1)

# random forest classifier
estimators = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, criterion="gini")),
    ('dt', tree.DecisionTreeClassifier(criterion="gini", random_state=42)),
    ('xgb', XGBClassifier(eval_metric='mlogloss', random_state=42))
]
# meta model: 
meta_model = LogisticRegression(max_iter=1000, multi_class='multinomial', solver='lbfgs')

# Stacking classifier:
stacked_model = StackingClassifier(
    estimators=estimators,
    final_estimator=meta_model,
    cv=5,
    stack_method='predict_proba',  # important for multi-class
    passthrough=False
)

# evaluate through cross-validation
cmetrics=[]
cmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='accuracy').mean())
cmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='precision_macro').mean())
cmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='recall_macro').mean())
cmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='roc_auc_ovr').mean())

# Fit and predict on validation set
stacked_model.fit(X, y)
pred_stacked = stacked_model.predict(Xt)
prob_stacked = stacked_model.predict_proba(Xt)
yt_bin = label_binarize(yt, classes=[1, 2, 3, 4, 5, 6, 7, 8])

n_classes = yt_bin.shape[1]  # should be 8
# plotting ROC-Curve
for i in range(n_classes):
    print("validation ", i + 1)
    fpr, tpr, _ = roc_curve(yt_bin[:, i], prob_stacked[:, i])
    roc_auc = auc(fpr, tpr)
    plt.title(f'ROC Curve (Class {i + 1} vs Rest) - Validation')
    plt.plot(fpr, tpr, 'b', label=f'AUC (Class 0) = {roc_auc:.2f}')
    plt.legend(loc='lower right')
    plt.plot([0, 1], [0, 1.2], 'r--')
    plt.xlim([0, 1])
    plt.ylim([0, 1.2])
    plt.ylabel('True Positive Rate')
    plt.xlabel('False Positive Rate')
    plt.savefig(f'Output/Multiclass/{type_of_decision}/graph/ROC_curve_val_SURFY_class{i + 1}.png', bbox_inches='tight')
    plt.clf()

# evaluate on the validation set
metrics=[]
print("validation")
metrics.append(accuracy_score(yt,pred_stacked))
metrics.append(precision_score(yt,pred_stacked, average = "macro"))
metrics.append(recall_score(yt,pred_stacked, average = "macro"), )
classes = sorted(y.unique())  # e.g., [0, 1, 2]
yt_bin = label_binarize(yt, classes=classes)
yt_prob = stacked_model.predict_proba(Xt)

roc_auc = roc_auc_score(yt_bin, yt_prob, average="macro", multi_class="ovr")
metrics.append(roc_auc_score(yt_bin, prob_stacked, average='macro', multi_class='ovr'))

scoring = ['accuracy', 'precision_macro', 'recall_macro', 'roc_auc_ovr']
scores = cross_validate(stacked_model, X, y, scoring=scoring, cv=5)
cmetrics = [scores['test_' + metric].mean() for metric in scoring]

# Merge train + val for final training
train_combined = pd.concat([train, val], axis=0)
y = train_combined['Surface']
X = train_combined.drop(['Surface', 'Protein', 'Name'], axis=1)
yt = test['Surface']
Xt = test.drop(['Surface', 'Protein', 'Name'], axis=1)

# evaluate cross-validation after training on (training+validation) data
ctmetrics=[]
print("training")
ctmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='accuracy').mean())
ctmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='precision_macro').mean())
ctmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='recall_macro').mean())
ctmetrics.append(cross_val_score(stacked_model,X,y,cv=5,scoring='roc_auc_ovr_weighted').mean())

# Train and Evaluate on the test set
stacked_model.fit(X,y)
pred=stacked_model.predict(Xt)
yt_prob = stacked_model.predict_proba(Xt)
classes = sorted(y.unique())  # e.g., [0, 1, 2]
yt_bin = label_binarize(yt, classes=classes)
yt_prob = stacked_model.predict_proba(Xt)
roc_auc = roc_auc_score(yt_bin, yt_prob, average="macro", multi_class="ovr")

# plotting ROC-Curve for the test sets
# Plot ROC curve for each class
# plotting ROC-Curve for the test sets
for i in range(n_classes):
    print(f'Test ROC {i + 1}')
    fpr, tpr, threshold = roc_curve(yt_bin[:,i], yt_prob[:,i])
    roc_auc=auc(fpr,tpr)
    plt.figure()
    plt.title(f'ROC Curve (Class {i + 1} vs Rest) - Test')
    plt.plot(fpr, tpr, 'b', label = 'AUC = %0.2f' % roc_auc)
    plt.legend(loc = 'lower right')
    plt.plot([0, 1], [0, 1.2],'r--')
    plt.xlim([0, 1])
    plt.ylim([0, 1.2])
    plt.ylabel('True Positive Rate')
    plt.xlabel('False Positive Rate')
    plt.savefig(f'Output/Multiclass/{type_of_decision}/graph/ROC_curve_test_SURFY_class{i}.png',bbox_inches='tight')
    plt.clf()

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

results_df.to_csv(f'Output/Multiclass/{type_of_decision}/graph/performance_estimates_SURFY.csv',encoding='utf-8',index=False)
print(confusion_matrix(yt,pred))
pd.DataFrame(confusion_matrix(yt,pred)).to_csv(f'Output/Multiclass/{type_of_decision}/graph/Confusion_Matrix.csv')

names = X.columns.tolist()
# Get feature names
feature_names = X.columns.tolist()

# Extract base estimators
rf_model = estimators[0][1]
dt_model = estimators[1][1]
xgb_model = estimators[2][1]

# Fit them individually if not already fit
y_xg= y - 1

rf_model.fit(X, y)
dt_model.fit(X, y)
xgb_model.fit(X, y_xg)

# Extract importances
rf_importance = rf_model.feature_importances_
dt_importance = dt_model.feature_importances_
xgb_importance = xgb_model.feature_importances_

# Combine into a single DataFrame
importances_df = pd.DataFrame({
    'Feature': feature_names,
    'RandomForest': rf_importance,
    'DecisionTree': dt_importance,
    'XGBoost': xgb_importance
})

# Normalize for comparison (optional but helps)
for model in ['RandomForest', 'DecisionTree', 'XGBoost']:
    importances_df[model + '_norm'] = importances_df[model] / importances_df[model].sum()


importances_df.to_csv(f'Output/Multiclass/{type_of_decision}/graph/feature_importances.csv', encoding='utf-8', index=False)

# Extract top 15 features based on combined normalized importance
top_all = importances_df[['Feature', 'RandomForest_norm', 'DecisionTree_norm', 'XGBoost_norm']].copy()
top_all.set_index('Feature', inplace=True)

# Plot heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(top_all, annot=False, cmap="YlGnBu", cbar_kws={'label': 'Normalized Importance'})
plt.title("Feature Importances Across Models")
plt.tight_layout()
plt.savefig(f'Output/Multiclass/{type_of_decision}/graph/feature_importance_heatmap.png')

test['predicted'] = pred

# Extract false positives, false negatives, and true negatives
false_positives = []
false_negatives = []
true_negatives = []
n_classes = yt_bin.shape[1]  # should be 8
for i in range(n_classes):
    # False Positives: predicted == i but actual != i
    fp = test[(test['predicted'] == i) & (test['Surface'] != i)].copy()
    fp['error_type'] = f'Class_{i +1}_FalsePositive'
    false_positives.append(fp)

    # False Negatives: predicted != i but actual == i
    fn = test[(test['predicted'] != i + 1) & (test['Surface'] == i + 1)].copy()
    fn['error_type'] = f'Class_{i + 1}_FalseNegative'
    false_negatives.append(fn)

    # True Negatives: predicted != i and actual != i
    tn = test[(test['predicted'] != i + 1) & (test['Surface'] != i + 1)].copy()
    tn['error_type'] = f'Class_{i + 1}_TrueNegative'
    true_negatives.append(tn)

    # True Positives
    tp = test[(test['predicted'] == i + 1) & (test['Surface'] == i + 1)][['Protein', 'Name', 'Surface', 'predicted']]
    true_positives.append(tp)

# Combine all into one DataFrame
error_df = pd.concat(false_positives + false_negatives + true_negatives, ignore_index=True)
error_df = error_df[['Protein', 'Name', 'Surface', 'predicted', 'error_type']]
error_df = pd.DataFrame(error_df)
error_df.to_csv(f"Output/Multiclass/{type_of_decision}/graph/multiclass_val.csv")

tp_combined = pd.concat(true_positives, ignore_index=True)
tp_combined.to_csv(f"Output/Multiclass/{type_of_decision}/graph/trueval.csv", index=False)

dt_model = estimators[1][1]
dt_model.fit(X, y)

dot_data = tree.export_graphviz(
    dt_model,
    out_file=None,
    feature_names=X.columns,
    class_names=[str(cls) for cls in sorted(y.unique())],
    filled=True,
    rounded=True,
    special_characters=True
)

graph = graphviz.Source(dot_data)
graph.render(filename="multiclass_tree", directory=f"Output/Multiclass/{type_of_decision}/Tree", format='pdf')