import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy as sp
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, KBinsDiscretizer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE

path_to_file = 'data/bank-additional/bank-additional-full.csv'


def bank(keep_duration=False):

    X = pd.read_csv(path_to_file, sep=';')
    X = X.rename(columns={'y': 'class'})
    X.columns = X.columns.str.replace('.', '_')
    X = X.drop_duplicates().reset_index(drop=True)

    # duration is only known after the call (benchmark only).
    if (keep_duration == False):
        X = X.drop(columns=['duration'])

    categorical_features = X.select_dtypes('object').columns.drop('class')
    X[categorical_features] = X[categorical_features].astype('category')

    return X


def ce_based_ranked_predictors(df):

    def xlog2x(x):
        indices = (x <= 0)|(x >= 1)
        x[indices] = 0
        x[~indices] = -(x[~indices]) * np.log2(x[~indices])
        return x

    def predictor_cond_entropy(df, feature_name):
        prob_X = df[feature_name].value_counts(normalize=True) # prob. of X
        cond_entropies = pd.crosstab(columns=df['class'], index=df[feature_name], normalize=0)\
            .transform(xlog2x).sum(axis=1) # Conditional entropies given X
        return (prob_X * cond_entropies).sum()

    feature_names = df.columns.drop('class')
    cond_entropy_df = pd.DataFrame({feature_name: [predictor_cond_entropy(df, feature_name)] for feature_name in feature_names}).T
    cond_entropy_df.columns = ['conditional_entropy']
    cond_entropy_df = cond_entropy_df.sort_values(by=['conditional_entropy'])

    return cond_entropy_df


def chi2_based_ranked_predictors(df):

    def chi_square_test(df, feature_name):
        cross_tab = pd.crosstab(columns=df['class'], index=df[feature_name])
        test_result = sp.stats.chi2_contingency(observed=cross_tab, correction=True)
        return test_result.statistic, test_result.pvalue, cross_tab.shape[0] - 1

    feature_names = df.columns.drop('class')
    chi_square_stats_df = pd.DataFrame({feature_name: list(chi_square_test(df, feature_name)) for feature_name in feature_names}).T
    chi_square_stats_df.columns = ['chi2_statistic', 'p_value', 'dof']
    chi_square_stats_df = chi_square_stats_df.sort_values(by=['chi2_statistic'], ascending=False)

    return chi_square_stats_df


def data_preprocessing(X_train,
                       X_test,
                       y_train,
                       y_test,
                       selected_predictors=[],
                       one_hot_encoding=True,
                       drop_first=True,
                       bin_numeric=False,
                       n_bins=5,
                       full_preprocessing=True,
                       use_smote=False,
                       use_pca=False,
                       pcs=[],
                       dataframe_format=False):

    # "class" encoding: 1 is yes (subscribed); 0 is no.
    y_train = y_train.map({'no': 0, 'yes': 1})
    y_test = y_test.map({'no': 0, 'yes': 1})

    # Feature selection.
    if (selected_predictors != []):
        slicing = X_train.columns.isin(selected_predictors).tolist()
        if (X_train.loc[:, slicing].shape[1] > 0): # Want to avoid getting an empty dataset.
            X_train = X_train.loc[:, slicing]
            X_test = X_test.loc[:, slicing]

    predictors = X_train.columns.to_list()
    categorical_features = X_train.select_dtypes('category').columns.to_list()
    numeric_features = X_train.select_dtypes('number').columns.to_list()

    # Ordinal encoding of numeric features (k-means bins).
    if ((bin_numeric == True) & (numeric_features != [])):
        binning_enc = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='kmeans')
        binning_enc.fit(X_train[numeric_features])
        X_train = X_train.assign(**dict(zip(numeric_features, binning_enc.transform(X_train[numeric_features]).T)))
        X_test = X_test.assign(**dict(zip(numeric_features, binning_enc.transform(X_test[numeric_features]).T)))
        categorical_features = categorical_features + numeric_features
        numeric_features = []

    # Numerical encoding of categorical predictors (all levels known in advance).
    categories = [X_train[name].cat.categories.tolist() if (X_train[name].dtype == 'category')
                  else np.arange(0, n_bins).tolist() for name in categorical_features]
    if (one_hot_encoding == True):
        drop = 'first' if (drop_first == True) else None
        categorical_enc = OneHotEncoder(categories=categories, sparse_output=False, handle_unknown='ignore', drop=drop, dtype='int8')
    else:
        categorical_enc = OrdinalEncoder(categories=categories, dtype='int16')

    if (categorical_features != []):
        categorical_enc.fit(X_train[categorical_features])
        X_train_cat = categorical_enc.transform(X_train[categorical_features])
        X_test_cat = categorical_enc.transform(X_test[categorical_features])
        cat_names = categorical_enc.get_feature_names_out().tolist()
    else:
        X_train_cat = np.empty((X_train.shape[0], 0))
        X_test_cat = np.empty((X_test.shape[0], 0))
        cat_names = []

    X_train = np.hstack([X_train_cat, X_train[numeric_features].to_numpy(dtype='float64')])
    X_test = np.hstack([X_test_cat, X_test[numeric_features].to_numpy(dtype='float64')])
    extended_predictors = cat_names + numeric_features

    # Removing zero-variance columns.
    slicing = (np.var(X_train, axis=0) > 0)
    X_train = X_train[:, slicing]
    X_test = X_test[:, slicing]
    extended_predictors = np.array(extended_predictors)[slicing].tolist()

    if (full_preprocessing == True):

        # Rescaling the data based on the data in the train dataset.
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_train = scaler.transform(X_train)
        X_test = scaler.transform(X_test)

        if (use_pca == True):
            condition = (pcs != []) & ((np.array(pcs + [0]).max()) < len(extended_predictors))
            nbr_pcs = np.array(pcs).max() + 1 if (condition == True) else None
            pca = PCA(n_components=nbr_pcs)
            pca.fit(X_train)
            X_train = pca.transform(X_train)
            X_test = pca.transform(X_test)
            extended_predictors = np.arange(0, X_train.shape[1]).tolist()

            if (condition == True):
                X_train = X_train[:, pcs]
                X_test = X_test[:, pcs]
                extended_predictors = pcs

    # Oversampling the minority class (train data only).
    if (use_smote == True):
        smote = SMOTE(random_state=123)
        X_train, y_train = smote.fit_resample(X_train, y_train)

    if (dataframe_format == True):
        X_train = pd.DataFrame(X_train, columns=extended_predictors)
        X_test = pd.DataFrame(X_test, columns=extended_predictors, index=y_test.index)

    return X_train, X_test, y_train, y_test, predictors, extended_predictors


def predictive_algo(X_train, X_test, y_train, y_test,
                    learner=LogisticRegression(max_iter=10000),
                    selected_predictors=[],
                    one_hot_encoding=True,
                    drop_first=True,
                    bin_numeric=False,
                    n_bins=5,
                    full_preprocessing=True,
                    use_smote=False,
                    use_pca=False,
                    pcs=[]):

    # Data preprocessing.
    processed_data = data_preprocessing(
        X_train,
        X_test,
        y_train,
        y_test,
        selected_predictors=selected_predictors,
        one_hot_encoding=one_hot_encoding,
        drop_first=drop_first,
        bin_numeric=bin_numeric,
        n_bins=n_bins,
        full_preprocessing=full_preprocessing,
        use_smote=use_smote,
        use_pca=use_pca,
        pcs=pcs,
        dataframe_format=False
    )

    X_train, X_test, y_train, y_test, predictors, extended_predictors = processed_data

    # Training the model and calculating performance scores.
    learner.fit(X=X_train, y=y_train)
    y_test_pred = learner.predict(X_test)

    # Scores for the ROC curve (LinearSVC and Ridge have no predict_proba).
    if hasattr(learner, 'predict_proba'):
        y_test_score = learner.predict_proba(X_test)[:, 1]
        test_logloss = log_loss(y_true=y_test, y_pred=y_test_score)
    else:
        y_test_score = learner.decision_function(X_test)
        test_logloss = np.nan

    scores_dct = {
        'predictors': predictors,
        'extended_predictors': extended_predictors,
        'test_acc': accuracy_score(y_true=y_test, y_pred=y_test_pred),
        'test_bal_acc': balanced_accuracy_score(y_true=y_test, y_pred=y_test_pred),
        'test_auc': roc_auc_score(y_true=y_test, y_score=y_test_score),
        'test_ll': test_logloss,
        'test_conf_mat': confusion_matrix(y_true=y_test, y_pred=y_test_pred, labels=[0, 1]),
        'test_rate_conf_mat': confusion_matrix(y_true=y_test, y_pred=y_test_pred, normalize='true', labels=[0, 1]),
        'y_test': y_test,
        'y_test_score': y_test_score
    }

    return scores_dct


def model_validation(learner=LogisticRegression(max_iter=10000),
                     test_size=.33,
                     split_seed=12345,
                     k=3,
                     nbr_loops=1,
                     selected_predictors=[],
                     one_hot_encoding=True,
                     drop_first=True,
                     bin_numeric=False,
                     n_bins=5,
                     full_preprocessing=True,
                     use_smote=False,
                     use_pca=False,
                     pcs=[],
                     scores_only=False):

    # Loading the dataset.
    X = bank()
    y = X['class']
    X = X.drop(columns=['class'])

    # Splitting the data into train and test datasets (stratified on y).
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=split_seed, stratify=y)

    # Stratified k-fold cross-validation (only 11% of the clients said yes).
    cv = RepeatedStratifiedKFold(n_splits=k, random_state=347, n_repeats=nbr_loops)
    splitting = cv.split(X=X_train, y=y_train)

    test_accuracies = []
    test_bal_accuracies = []
    test_aucs = []
    test_loglosses = []
    test_rate_confusion_matrices = []

    for train_index, test_index in splitting:

        X_subtrain = X_train.iloc[train_index, :].copy()
        X_subtest = X_train.iloc[test_index, :].copy()
        y_subtrain = y_train.iloc[train_index].copy()
        y_subtest = y_train.iloc[test_index].copy()

        results = predictive_algo(
            X_train=X_subtrain,
            X_test=X_subtest,
            y_train=y_subtrain,
            y_test=y_subtest,
            learner=learner,
            selected_predictors=selected_predictors,
            one_hot_encoding=one_hot_encoding,
            drop_first=drop_first,
            bin_numeric=bin_numeric,
            n_bins=n_bins,
            full_preprocessing=full_preprocessing,
            use_smote=use_smote,
            use_pca=use_pca,
            pcs=pcs
        )

        test_accuracies.append(results['test_acc'])
        test_bal_accuracies.append(results['test_bal_acc'])
        test_aucs.append(results['test_auc'])
        test_loglosses.append(results['test_ll'])
        test_rate_confusion_matrices.append(results['test_rate_conf_mat'])

    cv_test_rate_confusion_matrix = np.round(np.mean(test_rate_confusion_matrices, axis=0), decimals=4)

    # Evaluation on the X_test dataset.
    results = predictive_algo(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        learner=learner,
        selected_predictors=selected_predictors,
        one_hot_encoding=one_hot_encoding,
        drop_first=drop_first,
        bin_numeric=bin_numeric,
        n_bins=n_bins,
        full_preprocessing=full_preprocessing,
        use_smote=use_smote,
        use_pca=use_pca,
        pcs=pcs
    )

    scores_dct = {
        'predictors': results['predictors'],
        'nbr_features': len(results['extended_predictors']),
        'cv_test_acc': np.mean(test_accuracies),
        'cv_test_bal_acc': np.mean(test_bal_accuracies),
        'cv_test_bal_acc_sd': np.std(test_bal_accuracies, ddof=1),
        'cv_test_auc': np.mean(test_aucs),
        'cv_test_ll': np.mean(test_loglosses),
        'cv_fpr': cv_test_rate_confusion_matrix[0, 1],
        'cv_fnr': cv_test_rate_confusion_matrix[1, 0],
        'cv_test_rate_conf_mat': cv_test_rate_confusion_matrix,
        'test_acc': results['test_acc'],
        'test_bal_acc': results['test_bal_acc'],
        'test_auc': results['test_auc'],
        'test_ll': results['test_ll'],
        'test_conf_mat': results['test_conf_mat'],
        'test_rate_conf_mat': np.round(results['test_rate_conf_mat'], decimals=4),
        'y_test': results['y_test'],
        'y_test_score': results['y_test_score']
    }

    if (scores_only == True):
        return scores_dct

    else:
        print(f"""predictors: {scores_dct['predictors']}
cv_test_accuracy: {scores_dct['cv_test_acc']:.4f}
cv_test_balanced_accuracy: {scores_dct['cv_test_bal_acc']:.4f}
cv_test_auc: {scores_dct['cv_test_auc']:.4f}
cv_test_rate_confusion_matrix:\n{cv_test_rate_confusion_matrix}
test_acc: {scores_dct['test_acc']:.4f}
test_balanced_accuracy: {scores_dct['test_bal_acc']:.4f}
test_auc: {scores_dct['test_auc']:.4f}
test_confusion_matrix:\n{scores_dct['test_conf_mat']}
""")

        fig, axes = plt.subplots(1, 2, figsize=[7, 3])
        ConfusionMatrixDisplay(cv_test_rate_confusion_matrix, display_labels=['no', 'yes']).plot(ax=axes[0], colorbar=False)
        ConfusionMatrixDisplay(scores_dct['test_conf_mat'], display_labels=['no', 'yes']).plot(ax=axes[1], colorbar=False)
        axes[0].set_title('cv rate confusion matrix')
        axes[1].set_title('test confusion matrix')

        return scores_dct, fig
