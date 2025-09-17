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


pio.renderers.default = "browser"  # Open in web browser instead of inline
type_of_decision = "Tree"

    
files = os.listdir("Training/Binary")

true_positives = []

# Only files (excluding directories)
file_names = [f for f in files if os.path.isfile(os.path.join("Training/Binary", f))]
# This is the .DS_Store File
file_names = [
    f for f in files
    if os.path.isfile(os.path.join("Training/Binary", f)) and not f.startswith(".")
]
print(file_names)
random.seed(42)
for file_val in file_names:
    train_binary_data(file_val, type_of_decision)
    print(f"trained: {file_val[:-4]}")
    train = pd.read_csv(f'Output/{type_of_decision}/{file_val[:-4]}/split/train.csv')
    val = pd.read_csv(f'Output/{type_of_decision}/{file_val[:-4]}/split/val.csv')
    test = pd.read_csv(f'Output/{type_of_decision}/{file_val[:-4]}/split/test.csv')
    y = train.surface
    X = train.drop(['surface'],axis=1)
    X = X.drop(['accession','name'],axis=1)
    yt = val.surface
    Xt = val.drop(['surface'],axis=1)
    Xt = Xt.drop(['accession','name'],axis=1)

    # random forest classifier
    #TODO: Change this to Decision Tree Classifier
    #rf = RandomForestClassifier(n_estimators=501,criterion='gini',random_state=42)
    rf = tree.DecisionTreeClassifier(criterion="log_loss", random_state=42)

    # evaluate through cross-validation
    cmetrics=[]
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='accuracy').mean())
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='precision').mean())
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='recall').mean())
    cmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='roc_auc').mean())

    # Fit and predict on validation set
    rf.fit(X,y)
    pred=rf.predict(Xt)
    yt_bin = label_binarize(yt, classes=[0, 1]).ravel()
    pred_proba = rf.predict_proba(Xt)
    # plotting ROC-Curve
    fpr, tpr, _ = roc_curve(yt_bin, pred_proba[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.title(f'ROC Curve - Validation')
    plt.plot(fpr, tpr, 'b', label=f'AUC = {roc_auc:.2f}')
    plt.legend(loc='lower right')
    plt.plot([0, 1], [0, 1.2], 'r--')
    plt.xlim([0, 1])
    plt.ylim([0, 1.2])
    plt.ylabel('True Positive Rate')
    plt.xlabel('False Positive Rate')
    plt.savefig(f'Output/{type_of_decision}/{file_val[:-4]}/graph/ROC_curve_val_SURFY.png', bbox_inches='tight')
    plt.clf()

    # evaluate on the validation set
    metrics=[]
    print("validation")
    metrics.append(accuracy_score(yt,pred))
    metrics.append(precision_score(yt,pred, average = "binary"))
    metrics.append(recall_score(yt,pred, average = "binary"), )
    yt_bin = label_binarize(yt, classes=[0, 1]).ravel()
    metrics.append(roc_auc_score(yt_bin, pred_proba[:, 1]))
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
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='precision').mean())
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='recall').mean())
    ctmetrics.append(cross_val_score(rf,X,y,cv=5,scoring='roc_auc').mean())

    # Train and Evaluate on the test set
    rf.fit(X,y)
    pred=rf.predict(Xt)
    yt_prob = rf.predict_proba(Xt)
    yt_bin = label_binarize(yt, classes=[0, 1]).ravel()

    # plotting ROC-Curve for the test sets
    fpr, tpr, threshold = roc_curve(yt_bin, yt_prob[:,1])
    roc_auc=auc(fpr,tpr)
    plt.figure()
    plt.title(f'ROC Curve (Class 1 vs Rest) - Test')
    plt.plot(fpr, tpr, 'b', label = 'AUC = %0.2f' % roc_auc)
    plt.legend(loc = 'lower right')
    plt.plot([0, 1], [0, 1.2],'r--')
    plt.xlim([0, 1])
    plt.ylim([0, 1.2])
    plt.ylabel('True Positive Rate')
    plt.xlabel('False Positive Rate')
    plt.savefig(f'Output/{type_of_decision}/{file_val[:-4]}/graph/ROC_curve_test_SURFY.png',bbox_inches='tight')
    plt.clf()

    # evaluate on the test set
    tmetrics=[]
    print("metrics")
    tmetrics.append(accuracy_score(yt,pred))
    tmetrics.append(precision_score(yt, pred, average='binary'))
    tmetrics.append(recall_score(yt, pred, average='binary'))
    tmetrics.append(roc_auc_score(yt_bin, yt_prob[:, 1]))

    # Compile results into a table
    names = ['Accuracy', 'Precision', 'Recall', 'Area under ROC curve']
    results = np.column_stack((names, cmetrics, metrics, ctmetrics, tmetrics))
    results_df = pd.DataFrame(results, columns=[
        'Metrics', 'Crossval_Validation', 'Validation',
        'Crossval_Testset', 'Testset'
    ])

    results_df.to_csv(f'Output/{type_of_decision}/{file_val[:-4]}/graph/performance_estimates_SURFY.csv',encoding='utf-8',index=False)
    print(confusion_matrix(yt,pred))
    pd.DataFrame(confusion_matrix(yt,pred)).to_csv(f'Output/{type_of_decision}/{file_val[:-4]}/graph/Confusion_Matrix.csv')
    

    names = X.columns.tolist()
    rf_fi = rf.feature_importances_.tolist()

    importances_df = pd.DataFrame({
        'Feature': names,
        'Importance': rf_fi
    })

    importances_df.to_csv(f'Output/{type_of_decision}/{file_val[:-4]}/graph/feature_importances.csv', encoding='utf-8', index=False)

    test['predicted'] = pred

    # Extract false positives, false negatives, and true negatives
    false_positives = []
    false_negatives = []
    true_negatives = []

    for i in range(2):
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

    # print(true_positives)
    # Combine all into one DataFrame
    error_df = pd.concat(false_positives + false_negatives + true_negatives, ignore_index=True)
    error_df = error_df[['accession', 'name', 'surface', 'predicted', 'error_type']]
    error_df = pd.DataFrame(error_df)
    error_df.to_csv(f"Output/{type_of_decision}/{file_val[:-4]}/graph/{file_val[:-4]}.csv")

    tp_combined = pd.concat(true_positives, ignore_index=True)
    tp_combined = tp_combined.drop_duplicates(subset=['accession'])
    tp_combined.to_csv(f"Output/{type_of_decision}/{file_val[:-4]}/graph/trueval.csv", index=False)
    
    #################### -------------- Now applying to the Unlabled Dataset -------------- #######################
    
    # Train final model on labeled data
    train_combined = pd.concat([train, val], axis=0)
    X_final = train_combined.drop(['surface', 'accession', 'name'], axis=1)
    y_final = train_combined['surface']

    #rf_final = RandomForestClassifier(n_estimators=501, criterion='gini', random_state=42)
    rf_final = tree.DecisionTreeClassifier(criterion="log_loss", random_state=42)
    rf_final.fit(X_final, y_final)
    tree.plot_tree(rf_final)
    dot_data = tree.export_graphviz(
    rf_final,
    out_file=None,
    feature_names=X_final.columns,
    class_names=y_final.unique().astype(str),
    filled=True,
    rounded=True,
    special_characters=True
)

    # Render and save the graph
    graph = graphviz.Source(dot_data)
    graph.render(filename="tree_diagram", directory = f"Output/Tree/{file_val[:-4]}")
    # Load and clean unlabeled dataset
    unlabled_dataset = pd.read_csv(f"Apply_Data/{file_val}")
    features = unlabled_dataset.drop(['Protein', 'Name'], axis=1)
    features_clean = features.dropna()
    used_indices = features_clean.index

    # Predict only on clean rows
    preds_clean = rf_final.predict(features_clean)
    probs_clean = rf_final.predict_proba(features_clean)

    # Assign predictions to those clean rows
    unlabled_dataset.loc[used_indices, 'predicted_surface'] = preds_clean
    unlabled_dataset.loc[used_indices, f'prob_class_1'] = probs_clean[:, 1]

    # Save cleaned output
    print(f"Saved file {file_val[:-4]}")
    unlabled_dataset.to_csv(f"Output/{type_of_decision}/{file_val[:-4]}/unlabeled_predictions_clean.csv", index=False)

    # Check against another data set-->
    #load dataset, there are 5 datasets which we need to check whether the values match...
    # these files have a column called surface... similar to the training files.
    # the aim is to check whether the model predicts if its a 1 or 0 and matches the surface column
    # Check against a separate labeled dataset
    check_against = pd.read_csv(f"check_against/{file_val}")

    # Prepare features for prediction
    X_check = check_against.drop(columns=["accession", "name", "surface"], errors='ignore')
    X_check = X_check.dropna()  # Ensure no NaNs
    used_idx = X_check.index

    # Extract true labels
    y_true_check = check_against.loc[used_idx, "surface"]

    # Predict
    y_pred_check = rf_final.predict(X_check)
    y_prob_check = rf_final.predict_proba(X_check)[:, 1]

    # Create result DataFrame
    comparison_df = check_against.loc[used_idx, ["accession", "name"]].copy()
    comparison_df["true_surface"] = y_true_check
    comparison_df["predicted_surface"] = y_pred_check
    comparison_df["prob_class_1"] = y_prob_check
    comparison_df["match"] = (y_true_check == y_pred_check).astype(int)

    # Accuracy
    match_accuracy = comparison_df["match"].mean()
    print(f"Check-against accuracy for {file_val}: {match_accuracy:.2%}")

    # Save output
    comparison_df.to_csv(f"Output/{type_of_decision}/{file_val[:-4]}/graph/check_against_comparison.csv", index=False)

# # # === PCA ANALYSIS ===

# # Step 1: Gather all processed output files (use any consistent source)
# output_paths = []
# base_dir = "Training/Binary"
# for file in os.listdir(base_dir):
#     clean_path = os.path.join(base_dir, file)
#     if os.path.exists(clean_path):
#         output_paths.append(clean_path)
# output_paths.pop(1)
# # Step 2: Concatenate data
# all_data = pd.concat([pd.read_csv(path) for path in output_paths], ignore_index=True)

# # Step 3: Prepare features
# features = ["NxST_frequency", "ncd_cys_frequency", "tmd_count", "GRAVY"]
# X = all_data[features].dropna()
# y = all_data.loc[X.index, "surface"] if "surface" in all_data.columns else None

# # Step 4: Standardize
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)

# # Step 5: PCA
# pca = PCA(n_components=3)
# X_pca = pca.fit_transform(X_scaled)

# # # Step 6: Visualize
# # pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2", "PC3"])
# # if y is not None:
# #     pca_df["predicted_surface"] = y.values
# #     sns.scatterplot(data=pca_df, x="PC1", y="PC2", z = "PC3", hue="predicted_surface", palette="Set2")
# # else:
# #     sns.scatterplot(data=pca_df, x="PC1", y="PC2")
# # plt.title("PCA of Protein Features")
# # plt.grid(True)
# # plt.tight_layout()
# # plt.savefig("PCA_surface_plot.png")
# # plt.show()

# # # Step 7: Explained Variance
# # print("Explained variance ratio:", pca.explained_variance_ratio_)
# pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2", "PC3"])
# if y is not None:
#     pca_df["predicted_surface"] = y.values
    
# # fig = plt.figure()
# # ax = fig.add_subplot(111, projection='3d')

# # if y is not None:
# #     scatter = ax.scatter(
# #         pca_df["PC1"], pca_df["PC2"], pca_df["PC3"],
# #         c=pca_df["predicted_surface"],
# #         cmap="Set2", edgecolor='k', s=40
# #     )
# #     legend = ax.legend(*scatter.legend_elements(), title="Predicted Surface")
# #     ax.add_artist(legend)
# # else:
# #     ax.scatter(pca_df["PC1"], pca_df["PC2"], pca_df["PC3"], color="gray")

# # ax.set_xlabel("PC1")
# # ax.set_ylabel("PC2")
# # ax.set_zlabel("PC3")
# # ax.set_title("3D PCA of Protein Features")
# # plt.tight_layout()
# # # plt.savefig("PCA_3D_surface_plot.png")
# # plt.show()

# # Interactive 3D scatter plot
# fig = px.scatter_3d(
#     pca_df,
#     x="PC1", y="PC2", z="PC3",
#     color="predicted_surface" if y is not None else None,
#     title="Interactive 3D PCA of Protein Features",
#     labels={"predicted_surface": "Predicted Surface"},
#     opacity=0.7
# )

# fig.update_traces(marker=dict(size=4, line=dict(width=0.5, color='DarkSlateGrey')))
# fig.update_layout(margin=dict(l=0, r=0, b=0, t=30))
# fig.show()