import pandas as pd
from sklearn.model_selection import train_test_split


## importing the dataset 
columns = ["cultivar", "alcohol", "malic_acid", "ash", "alcalinity_of_ash",
           "magnesium", "total_phenols", "flavanoids", "nonflavanoid_phenols",
           "proanthocyanins", "color_intensity", "hue",
           "od280/od315_of_diluted_wines", "proline"]

df = pd.read_csv("wine.data", header=None, names=columns)
X = df.drop(columns="cultivar")
y = df["cultivar"] - 1   #since it's 1,2,3 in the document instead of 0,1,2         


## Making the scatterplot (everything with # so this doesn't happen everytime program is runned. Delete all the # if you want the scatterplot)

# import holoviews as hv
# hv.extension('matplotlib')

# df = X.copy()                    
# df["cultivar"] = y.map({0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"})

#  scatter = hv.Scatter(df,
#                     kdims=["flavanoids"],
#                    vdims=["color_intensity", "cultivar"]
    #                   ).groupby("cultivar").overlay().opts(hv.opts.Scatter(s=30),
    #  hv.opts.Overlay(fig_size=150, show_legend=True))

# hv.save(scatter, "scatter.pdf", backend="matplotlib")

## Making the train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


## importing the models 
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

models = { "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gaussian Naive Bayes": GaussianNB(),}



##Using Kfold to do the 5-fold cross validation
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score, precision_score, recall_score


kf = KFold(n_splits=5, shuffle=True, random_state=42)

X_train_np = X_train.to_numpy()     
y_train_np = y_train.to_numpy()

for name, model in models.items():
    acc_scores = []
    prec_scores = []
    rec_scores = []

    for i, (train_index, validation_index) in enumerate(kf.split(X_train_np)):
        model.fit(X_train_np[train_index], y_train_np[train_index])
        y_pred = model.predict(X_train_np[validation_index])
        y_validation = y_train_np[validation_index]
    
        acc_scores.append(accuracy_score(y_validation, y_pred))
        prec_scores.append(precision_score(y_validation, y_pred, average="macro"))
        rec_scores.append(recall_score(y_validation, y_pred, average="macro"))

    print(name)

    mean_acc = np.mean(acc_scores)
    std_acc = np.std(acc_scores)
    print("Accuracy mean:", mean_acc)
    print("Accuracy std:", std_acc)

    mean_prec = np.mean(prec_scores)
    std_prec = np.std(prec_scores)
    print("Precision mean:", mean_prec)
    print("Precision std:", std_prec)

    mean_rec = np.mean(rec_scores)
    std_rec = np.std(rec_scores)
    print("Recall mean:", mean_rec)
    print("Recall std:", std_rec)

#training the models on all the trainingdata and testing the trained models on the test_data
for name, model in models.items():
    model.fit(X_train, y_train)          
    y_pred = model.predict(X_test)       

    print(name)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, average="macro"))
    print("Recall:", recall_score(y_test, y_pred, average="macro"))