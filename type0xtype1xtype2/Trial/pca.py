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
pio.renderers.default = "browser"  # Open in web browser instead of inline

# # === PCA ANALYSIS ===

# Step 1: Gather all processed output files (use any consistent source)
output_paths = []
# base_dir = "pca/Binary"
# for file in os.listdir(base_dir):
#     clean_path = os.path.join(base_dir, file)
#     if os.path.exists(clean_path):
#         output_paths.append(clean_path)
# output_paths.pop(1)
# Step 2: Concatenate data
# all_data = pd.concat([pd.read_csv(path) for path in output_paths], ignore_index=True)
all_data = pd.read_excel("pca/surfy.xlsx")

# Step 3: Prepare features
# features = ["NxST_frequency", "ncd_cys_frequency", "tmd_count", "GRAVY"]
features = ["TM domains", "length", "noncyt. nxst count"]
X = all_data[features].dropna()
y = all_data.loc[X.index, "surface"] if "surface" in all_data.columns else None

# Step 4: Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 5: PCA
pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)

# # Step 6: Visualize
# pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2", "PC3"])
# if y is not None:
#     pca_df["predicted_surface"] = y.values
#     sns.scatterplot(data=pca_df, x="PC1", y="PC2", z = "PC3", hue="predicted_surface", palette="Set2")
# else:
#     sns.scatterplot(data=pca_df, x="PC1", y="PC2")
# plt.title("PCA of Protein Features")
# plt.grid(True)
# plt.tight_layout()
# plt.savefig("PCA_surface_plot.png")
# plt.show()

# # Step 7: Explained Variance
# print("Explained variance ratio:", pca.explained_variance_ratio_)
pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2", "PC3"])
if y is not None:
    pca_df["predicted_surface"] = y.values
    
# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')

# if y is not None:
#     scatter = ax.scatter(
#         pca_df["PC1"], pca_df["PC2"], pca_df["PC3"],
#         c=pca_df["predicted_surface"],
#         cmap="Set2", edgecolor='k', s=40
#     )
#     legend = ax.legend(*scatter.legend_elements(), title="Predicted Surface")
#     ax.add_artist(legend)
# else:
#     ax.scatter(pca_df["PC1"], pca_df["PC2"], pca_df["PC3"], color="gray")

# ax.set_xlabel("PC1")
# ax.set_ylabel("PC2")
# ax.set_zlabel("PC3")
# ax.set_title("3D PCA of Protein Features")
# plt.tight_layout()
# # plt.savefig("PCA_3D_surface_plot.png")
# plt.show()

# Interactive 3D scatter plot
fig = px.scatter_3d(
    pca_df,
    x="PC1", y="PC2", z="PC3",
    color="predicted_surface" if y is not None else None,
    title="Interactive 3D PCA of Protein Features",
    labels={"predicted_surface": "Predicted Surface"},
    opacity=0.7
)

fig.update_traces(marker=dict(size=4, line=dict(width=0.5, color='DarkSlateGrey')))
fig.update_layout(margin=dict(l=0, r=0, b=0, t=30))
fig.show()