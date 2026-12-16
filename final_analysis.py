import warnings
warnings.filterwarnings('ignore')

import os
import sys
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import roc_curve, auc
from bank_functions import *

os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
plt.rcParams["figure.autolayout"] = True
stage = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else None


def save(obj, file):
    pickle.dump(obj, open('results/' + file + '.pkl', 'wb'))


def load(file):
    return pickle.load(open('results/' + file + '.pkl', 'rb'))


def run(settings):
    # model_validation returning a small row (no y_test arrays).
    r = model_validation(scores_only=True, **settings)
    return {key: value for key, value in r.items() if key not in ['y_test', 'y_test_score']}


def balanced(learner):
    # Reweighting the classes inside the learner (alternative to SMOTE).
    if isinstance(learner, StackingClassifier):
        estimators = [(n, clone(e).set_params(class_weight='balanced')) for n, e in learner.estimators]
        return clone(learner).set_params(estimators=estimators, final_estimator=LogisticRegression(max_iter=10000, class_weight='balanced'))
    return clone(learner).set_params(class_weight='balanced')


def stacking(lr_C=1, svc_C=1, ridge_alpha=1, n_jobs=1):
    learners = [
        ('lreg', LogisticRegression(max_iter=10000, C=lr_C)),
        ('svm', LinearSVC(max_iter=100000, random_state=123, C=svc_C)),
        ('ridge', RidgeClassifier(fit_intercept=False, alpha=ridge_alpha))
    ]
    return StackingClassifier(estimators=learners, cv=3, n_jobs=n_jobs, final_estimator=LogisticRegression(max_iter=10000))


base_learners = {
    'lr': LogisticRegression(max_iter=10000),
    'svc': LinearSVC(max_iter=100000, random_state=123),
    'ridge': RidgeClassifier(fit_intercept=False),
    'nb': CategoricalNB(min_categories=12)
}


#### Task 1: ranking the predictors ####
if (stage == 'rank'):

    X = bank()
    y = X['class']
    X = X.drop(columns=['class'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.33, random_state=12345, stratify=y)

    # Ordinal encoding of every feature (numeric ones binned) with data_preprocessing.
    X_train, X_test, y_train, y_test = data_preprocessing(
        X_train, X_test, y_train, y_test,
        one_hot_encoding=False,
        bin_numeric=True,
        n_bins=5,
        full_preprocessing=False,
        dataframe_format=True
    )[:4]
    X_train['class'] = y_train.to_numpy()

    ce_df = ce_based_ranked_predictors(X_train)
    chi2_df = chi2_based_ranked_predictors(X_train)
    print(ce_df.round(4)); print(chi2_df.round(2))
    save({'ce': ce_df, 'chi2': chi2_df}, 'rank')

    fig, ax = plt.subplots(1, 2, figsize=[10, 4])
    sns.barplot(x=ce_df['conditional_entropy'], y=ce_df.index, ax=ax[0], color='#4285F4')
    ax[0].axvline(x=ce_based_ranked_predictors(X_train.assign(const=0)).loc['const'].iloc[0], color='black', ls='--')
    ax[0].set_xlim(.38, .51)
    sns.barplot(x=chi2_df['chi2_statistic'], y=chi2_df.index, ax=ax[1], color='#EA4335')
    ax[0].set_title('conditional entropy H(y | X) (lower = stronger)')
    ax[1].set_title('chi-squared statistic (higher = stronger)')
    ax[0].set_ylabel(''); ax[1].set_ylabel('')
    fig.savefig('figures/ranking.pdf')

    # Benchmark: duration (known only after the call).
    X = bank(keep_duration=True)
    y = X['class']
    X = X.drop(columns=['class'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.33, random_state=12345, stratify=y)
    r = predictive_algo(X_train, X_test, y_train, y_test, learner=LogisticRegression(max_iter=10000, class_weight='balanced'))
    print('with duration: test bal acc', round(r['test_bal_acc'], 4), 'auc', round(r['test_auc'], 4))
    save(r['test_bal_acc'], 'duration_benchmark')


#### Task 2: preprocessing study (all predictors) ####
if (stage == 'prep'):

    rows = []
    for learner_name in ['lr', 'svc', 'ridge']:
        for one_hot_encoding in [True, False]:
            for bin_numeric in [False, True]:
                for rebalancing in ['none', 'smote', 'class_weight']:
                    learner = balanced(base_learners[learner_name]) if (rebalancing == 'class_weight') else clone(base_learners[learner_name])
                    settings = dict(learner=learner, k=3, nbr_loops=3,
                                    one_hot_encoding=one_hot_encoding, bin_numeric=bin_numeric,
                                    use_smote=(rebalancing == 'smote'))
                    rows.append(dict(learner=learner_name, one_hot=one_hot_encoding, binned=bin_numeric, rebalancing=rebalancing, settings=settings))

    for n_bins in [3, 5, 8, 10, 15]:
        for fit_prior in [True, False]:
            settings = dict(learner=CategoricalNB(min_categories=15, fit_prior=fit_prior), k=3, nbr_loops=3,
                            one_hot_encoding=False, bin_numeric=True, n_bins=n_bins, full_preprocessing=False)
            rows.append(dict(learner='nb', one_hot=False, binned=n_bins, rebalancing='none' if fit_prior else 'flat prior', settings=settings))

    results = Parallel(n_jobs=10)(delayed(run)(row['settings']) for row in rows)
    prep_df = pd.DataFrame([{**{k: v for k, v in row.items() if k != 'settings'}, **res} for row, res in zip(rows, results)])
    save(prep_df, 'prep')
    print(prep_df[['learner', 'one_hot', 'binned', 'rebalancing', 'nbr_features', 'cv_test_acc', 'cv_test_bal_acc', 'cv_test_auc', 'cv_fnr', 'cv_fpr']].round(4).to_string())


#### Task 2: regularization (best preprocessing) ####
if (stage == 'reg'):

    grids = {
        'lr': ('C', [.001, .01, .1, 1, 10]),
        'svc': ('C', [.0001, .001, .01, .1, 1]),
        'ridge': ('alpha', [.1, 1, 10, 100, 1000, 10000]),
        'nb': ('alpha', [.1, .5, 1, 2, 5])
    }
    prep = {
        'lr': dict(one_hot_encoding=True, bin_numeric=True),
        'svc': dict(one_hot_encoding=True, bin_numeric=True),
        'ridge': dict(one_hot_encoding=True, bin_numeric=True),
        'nb': dict(one_hot_encoding=False, bin_numeric=True, n_bins=5, full_preprocessing=False)
    }
    rows = []
    for learner_name, (param, values) in grids.items():
        for value in values:
            learner = clone(base_learners[learner_name]).set_params(**{param: value})
            if (learner_name in ['lr', 'svc']):
                learner = balanced(learner)
            rows.append(dict(learner=learner_name, param=param, value=value, settings=dict(learner=learner, k=3, nbr_loops=3, **prep[learner_name])))

    results = Parallel(n_jobs=10)(delayed(run)(row['settings']) for row in rows)
    reg_df = pd.DataFrame([{**{k: v for k, v in row.items() if k != 'settings'}, **res} for row, res in zip(rows, results)])
    save(reg_df, 'reg')
    print(reg_df[['learner', 'param', 'value', 'cv_test_acc', 'cv_test_bal_acc', 'cv_test_auc', 'cv_fnr', 'cv_fpr']].round(4).to_string())


#### Tasks 2-3: predictor selection (ranking-based and greedy forward) ####
if (stage == 'select'):

    config = load('config')[name]
    settings = config['settings']
    ranks = load('rank')
    n_jobs = 10

    # i) Top-m predictors from the entropy and chi2 rankings.
    rows = []
    for ranking in ['ce', 'chi2']:
        ranked_predictors = ranks[ranking].index.tolist()
        for m in np.arange(1, len(ranked_predictors) + 1):
            rows.append(dict(ranking=ranking, m=m, settings={**settings, 'selected_predictors': ranked_predictors[:m]}))
    results = Parallel(n_jobs=n_jobs)(delayed(run)(row['settings']) for row in rows)
    ranked_df = pd.DataFrame([{'ranking': row['ranking'], 'nbr': row['m'], **res} for row, res in zip(rows, results)])
    save(ranked_df, 'ranked_' + name)

    # ii) Greedy forward selection (add the predictor that best improves cv balanced accuracy).
    remaining = ranks['ce'].index.tolist()
    predictor_selection = []
    best_models = []
    while (remaining != []):
        combinations = [predictor_selection + [predictor] for predictor in remaining]
        results = Parallel(n_jobs=n_jobs)(delayed(run)({**settings, 'selected_predictors': combination}) for combination in combinations)
        step_df = pd.DataFrame(results).assign(added=remaining)
        top = step_df.sort_values('cv_test_bal_acc', ascending=False).iloc[0]
        best_models.append(top)
        predictor_selection = predictor_selection + [top['added']]
        remaining.remove(top['added'])
        print(len(predictor_selection), top['added'], round(top['cv_test_bal_acc'], 4), flush=True)

    greedy_df = pd.DataFrame(best_models).reset_index(drop=True).assign(nbr=lambda x: x.index + 1)
    save(greedy_df, 'greedy_' + name)


#### Task 4: stacking with PCA ####
if (stage == 'pca'):

    config = load('config')['stack']
    settings = {**config['settings'], 'use_pca': True}

    X = bank()
    y = X['class']
    X = X.drop(columns=['class'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.33, random_state=12345, stratify=y)

    # PCA of the full preprocessed data.
    X_train_pc, X_test_pc, y_train_pc, y_test_pc, predictors, pc_names = data_preprocessing(
        X_train, X_test, y_train, y_test,
        one_hot_encoding=settings['one_hot_encoding'], bin_numeric=settings['bin_numeric'],
        full_preprocessing=True, use_pca=True, dataframe_format=True)
    nbr_pcs = X_train_pc.shape[1]

    # Ranking the pcs with conditional entropy (pcs binned into 5 ordinal bins).
    binned_pc = pd.DataFrame(KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='kmeans').fit_transform(X_train_pc), columns=pc_names)
    binned_pc['class'] = y_train_pc.to_numpy()
    pc_ce_df = ce_based_ranked_predictors(binned_pc)
    pc_chi2_df = chi2_based_ranked_predictors(binned_pc)
    pc_var = X_train_pc.var(ddof=1)

    rows = []
    for ranking, order in [('variance', list(range(nbr_pcs))), ('ce', pc_ce_df.index.tolist()), ('chi2', pc_chi2_df.index.tolist())]:
        for m in np.arange(1, nbr_pcs + 1):
            rows.append(dict(ranking=ranking, m=m, settings={**settings, 'pcs': sorted(order[:m]) if ranking == 'variance' else order[:m]}))
    results = Parallel(n_jobs=10)(delayed(run)(row['settings']) for row in rows)
    pc_ranked_df = pd.DataFrame([{'ranking': row['ranking'], 'nbr': row['m'], 'pcs': row['settings']['pcs'], **res} for row, res in zip(rows, results)])

    # Greedy forward selection of pcs (limited to 15 pcs).
    remaining = list(range(nbr_pcs))
    pc_selection = []
    best_models = []
    while (len(pc_selection) < 15):
        results = Parallel(n_jobs=10)(delayed(run)({**settings, 'pcs': pc_selection + [pc]}) for pc in remaining)
        step_df = pd.DataFrame(results).assign(added=remaining)
        top = step_df.sort_values('cv_test_bal_acc', ascending=False).iloc[0]
        best_models.append(top)
        pc_selection = pc_selection + [int(top['added'])]
        remaining.remove(int(top['added']))
        print(len(pc_selection), top['added'], round(top['cv_test_bal_acc'], 4), flush=True)
    pc_greedy_df = pd.DataFrame(best_models).reset_index(drop=True).assign(nbr=lambda x: x.index + 1, pcs=[pc_selection[:i + 1] for i in range(len(best_models))])

    save({'pc_var': pc_var, 'pc_ce': pc_ce_df, 'pc_chi2': pc_chi2_df, 'ranked': pc_ranked_df, 'greedy': pc_greedy_df}, 'pca')


#### Task 3: preprocessing study for stacking + chosen settings ####
if (stage == 'config'):

    rows = []
    for one_hot_encoding in [True, False]:
        for rebalancing in ['none', 'smote', 'class_weight']:
            learner = balanced(stacking()) if (rebalancing == 'class_weight') else stacking()
            settings = dict(learner=learner, k=3, nbr_loops=1, one_hot_encoding=one_hot_encoding, bin_numeric=True,
                            use_smote=(rebalancing == 'smote'))
            rows.append(dict(one_hot=one_hot_encoding, rebalancing=rebalancing, settings=settings))
    results = Parallel(n_jobs=6)(delayed(run)(row['settings']) for row in rows)
    stack_prep_df = pd.DataFrame([{**{k: v for k, v in row.items() if k != 'settings'}, **res} for row, res in zip(rows, results)])
    save(stack_prep_df, 'stack_prep')
    print(stack_prep_df[['one_hot', 'rebalancing', 'cv_test_acc', 'cv_test_bal_acc', 'cv_test_auc', 'cv_fnr', 'cv_fpr']].round(4).to_string())

    best = stack_prep_df.sort_values('cv_test_bal_acc', ascending=False).iloc[0]
    stack_settings = rows[stack_prep_df['cv_test_bal_acc'].idxmax()]['settings']

    config = {
        'lr': {'settings': dict(learner=balanced(LogisticRegression(max_iter=10000)), k=3, nbr_loops=3, one_hot_encoding=True, bin_numeric=True)},
        'svc': {'settings': dict(learner=balanced(LinearSVC(max_iter=100000, random_state=123)), k=3, nbr_loops=3, one_hot_encoding=True, bin_numeric=True)},
        'ridge': {'settings': dict(learner=RidgeClassifier(fit_intercept=False), k=3, nbr_loops=3, one_hot_encoding=True, bin_numeric=True)},
        'nb': {'settings': dict(learner=CategoricalNB(min_categories=12), k=3, nbr_loops=3, one_hot_encoding=False, bin_numeric=True, n_bins=5, full_preprocessing=False)},
        'stack': {'settings': stack_settings}
    }
    save(config, 'config')
    print('stack choice:', best['one_hot'], best['rebalancing'])


#### Task 5: chosen models, figures and final validation ####
if (stage == 'final'):

    config = load('config')
    labels = {'lr': 'Logistic regression', 'svc': 'LinearSVC', 'ridge': 'Ridge (no intercept)', 'nb': 'CategoricalNB', 'stack': 'Stacking', 'stack_pca': 'Stacking + PCA'}

    # Selection curves: greedy forward vs entropy / chi2 rankings.
    fig, ax = plt.subplots(1, 5, figsize=[17, 3.4], sharey=True)
    chosen = {}
    for i, learner_name in enumerate(['lr', 'svc', 'ridge', 'nb', 'stack']):
        greedy_df = load('greedy_' + learner_name)
        ranked_df = load('ranked_' + learner_name)
        n_folds = config[learner_name]['settings']['k'] * config[learner_name]['settings']['nbr_loops']

        # One-standard-error rule: fewest predictors within 1 se of the best cv balanced accuracy.
        best = greedy_df.loc[greedy_df['cv_test_bal_acc'].idxmax()]
        cutoff = best['cv_test_bal_acc'] - best['cv_test_bal_acc_sd'] / np.sqrt(n_folds)
        chosen[learner_name] = greedy_df.loc[greedy_df['cv_test_bal_acc'] >= cutoff].iloc[0]

        sns.lineplot(data=greedy_df, x='nbr', y='cv_test_bal_acc', marker='o', ax=ax[i], label='greedy', color='#4285F4')
        sns.lineplot(data=ranked_df[ranked_df['ranking'] == 'ce'], x='nbr', y='cv_test_bal_acc', marker='s', ax=ax[i], label='entropy rank', color='#EA4335')
        sns.lineplot(data=ranked_df[ranked_df['ranking'] == 'chi2'], x='nbr', y='cv_test_bal_acc', marker='^', ax=ax[i], label='chi2 rank', color='orange')
        ax[i].axhline(cutoff, color='black', ls=':', lw=1)
        ax[i].axvline(chosen[learner_name]['nbr'], color='green', ls='--', lw=1)
        ax[i].set_title(labels[learner_name]); ax[i].set_xlabel('number of predictors'); ax[i].set_xticks(range(1, 20, 2))
        ax[i].legend(fontsize=7) if i == 0 else ax[i].get_legend().remove()
    ax[0].set_ylabel('cv balanced accuracy'); ax[0].set_ylim(.6, .76)
    fig.savefig('figures/selection.pdf')

    # PCA stacking: pcs added by variance / entropy / chi2 / greedy.
    pca_results = load('pca')
    pc_ranked_df = pca_results['ranked']
    pc_greedy_df = pca_results['greedy']
    best = pc_greedy_df.loc[pc_greedy_df['cv_test_bal_acc'].idxmax()]
    cutoff = best['cv_test_bal_acc'] - best['cv_test_bal_acc_sd'] / np.sqrt(3)
    chosen['stack_pca'] = pc_greedy_df.loc[pc_greedy_df['cv_test_bal_acc'] >= cutoff].iloc[0]

    fig, ax = plt.subplots(1, 2, figsize=[11, 3.4])
    sns.barplot(x=np.arange(len(pca_results['pc_var'])), y=pca_results['pc_var'].to_numpy(), ax=ax[0], color='#4285F4')
    ax[0].set_xticks(range(0, len(pca_results['pc_var']), 5)); ax[0].set_xlabel('principal component'); ax[0].set_ylabel('variance')
    for ranking, color, marker in [('variance', 'gray', 'o'), ('ce', '#EA4335', 's'), ('chi2', 'orange', '^')]:
        sns.lineplot(data=pc_ranked_df[pc_ranked_df['ranking'] == ranking], x='nbr', y='cv_test_bal_acc', ax=ax[1], label=ranking + ' order', color=color, marker=marker, markersize=4)
    sns.lineplot(data=pc_greedy_df, x='nbr', y='cv_test_bal_acc', ax=ax[1], label='greedy', color='#4285F4', marker='o')
    ax[1].axvline(chosen['stack_pca']['nbr'], color='green', ls='--', lw=1)
    ax[1].set_xlabel('number of pcs'); ax[1].set_ylabel('cv balanced accuracy'); ax[1].legend(fontsize=7)
    fig.savefig('figures/pca.pdf')

    # Final model validation (random_state=12345, test_size=.33, stratified).
    final = {}
    for learner_name in ['lr', 'svc', 'ridge', 'nb', 'stack', 'stack_pca']:
        settings = {**config['stack']['settings'], 'use_pca': True, 'pcs': chosen[learner_name]['pcs']} if (learner_name == 'stack_pca') \
            else {**config[learner_name]['settings'], 'selected_predictors': chosen[learner_name]['predictors']}
        settings.update(dict(k=3, nbr_loops=3, test_size=.33, split_seed=12345))
        scores, fig = model_validation(scores_only=False, **settings)
        fig.savefig('figures/final_' + learner_name + '.pdf')
        final[learner_name] = scores

    # ROC curves on the test dataset.
    fig, ax = plt.subplots(figsize=[5, 4.3])
    for learner_name, scores in final.items():
        fpr, tpr, thresholds = roc_curve(y_true=scores['y_test'], y_score=scores['y_test_score'], pos_label=1)
        ax.plot(fpr, tpr, label=f"{labels[learner_name]} (auc={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color='gray', ls=':')
    ax.set_xlabel('false positive rate'); ax.set_ylabel('true positive rate'); ax.legend(fontsize=7)
    fig.savefig('figures/roc.pdf')

    # Final confusion matrices (rates) side by side.
    fig, ax = plt.subplots(1, 6, figsize=[17, 3])
    for i, (learner_name, scores) in enumerate(final.items()):
        ConfusionMatrixDisplay(scores['test_rate_conf_mat'], display_labels=['no', 'yes']).plot(ax=ax[i], colorbar=False, values_format='.3f')
        ax[i].set_title(labels[learner_name], fontsize=10)
    fig.savefig('figures/final_conf.pdf')

    summary_df = pd.DataFrame({labels[n]: {
        'nbr predictors': len(s['predictors']) if n != 'stack_pca' else len(chosen[n]['pcs']),
        'cv acc': s['cv_test_acc'], 'cv bal acc': s['cv_test_bal_acc'], 'cv auc': s['cv_test_auc'],
        'test acc': s['test_acc'], 'test bal acc': s['test_bal_acc'], 'test auc': s['test_auc'],
        'test fnr': s['test_rate_conf_mat'][1, 0], 'test fpr': s['test_rate_conf_mat'][0, 1]} for n, s in final.items()}).T
    save({'chosen': chosen, 'final': final, 'summary': summary_df}, 'final')
    print(summary_df.round(4).to_string())
    for n in chosen:
        print(n, chosen[n]['nbr'], chosen[n]['pcs'] if n == 'stack_pca' else chosen[n]['predictors'])
