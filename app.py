import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import gradio as gr

from sklearn.datasets import load_breast_cancer, load_wine, load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
import os

# Disable all proxies
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["http_proxy"] = ""
os.environ["https_proxy"] = ""


# ---------- Simple GA for binary feature mask ----------
def random_population(pop_size, n_features):
    return np.random.randint(0, 2, size=(pop_size, n_features))

def ensure_nonzero_mask(mask):
    if mask.sum() == 0:
        mask[np.random.randint(0, len(mask))] = 1
    return mask

def fitness_mask(mask, X, y, rf_params, cv=3):
    mask = ensure_nonzero_mask(mask.copy())
    X_sel = X[:, mask.astype(bool)]
    if X_sel.ndim == 1:
        X_sel = X_sel.reshape(-1, 1)
    clf = RandomForestClassifier(**rf_params)
    scores = cross_val_score(clf, X_sel, y, cv=cv, scoring="accuracy", n_jobs=1)
    return scores.mean()

def tournament_selection(pop, fitnesses, k=3):
    pop_size = len(pop)
    selected = []
    for _ in range(pop_size):
        idx = np.random.choice(np.arange(pop_size), k, replace=False)
        winner = idx[np.argmax(fitnesses[idx])]
        selected.append(pop[winner])
    return np.array(selected)

def one_point_crossover(parent1, parent2):
    n = len(parent1)
    if n < 2:
        return parent1.copy(), parent2.copy()
    cx = np.random.randint(1, n)
    c1 = np.concatenate([parent1[:cx], parent2[cx:]])
    c2 = np.concatenate([parent2[:cx], parent1[cx:]])
    return c1, c2

def mutate(mask, mutation_rate=0.01):
    for i in range(len(mask)):
        if np.random.rand() < mutation_rate:
            mask[i] = 1 - mask[i]
    return mask

def run_simple_ga(X, y, rf_params, pop_size=20, gens=10, mutation_rate=0.02, cv=3):
    n_features = X.shape[1]
    pop = random_population(pop_size, n_features)
    for i in range(pop_size):
        pop[i] = ensure_nonzero_mask(pop[i])
    fitnesses = np.array([fitness_mask(ind, X, y, rf_params, cv=cv) for ind in pop])
    best_history = []
    for g in range(gens):
        selected = tournament_selection(pop, fitnesses, k=3)
        children = []
        for i in range(0, pop.shape[0], 2):
            p1 = selected[i]
            p2 = selected[(i + 1) % pop.shape[0]]
            c1, c2 = one_point_crossover(p1, p2)
            children.extend([c1, c2])
        children = np.array(children)[:pop.shape[0]]
        for i in range(pop.shape[0]):
            children[i] = mutate(children[i], mutation_rate)
            children[i] = ensure_nonzero_mask(children[i])
        fitnesses = np.array([fitness_mask(ind, X, y, rf_params, cv=cv) for ind in children])
        pop = children
        best_idx = np.argmax(fitnesses)
        best_history.append((fitnesses[best_idx], pop[best_idx].copy()))
    best_idx = np.argmax(fitnesses)
    return pop[best_idx].astype(bool), fitnesses[best_idx], best_history


# ---------- Helper plotting functions ----------
def plot_confusion(cm, labels):
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
           xticklabels=labels, yticklabels=labels,
           ylabel='True label', xlabel='Predicted label',
           title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return Image.fromarray(image)

def plot_roc(y_test, y_score, n_classes, labels):
    fig, ax = plt.subplots(figsize=(5, 4))
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y_test, y_score[:, 1])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
        ax.plot([0, 1], [0, 1], linestyle='--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC curve (binary)')
        ax.legend(loc="lower right")
    else:
        y_test_bin = label_binarize(y_test, classes=np.arange(n_classes))
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
            roc_auc_i = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=1, label=f'{labels[i]} (AUC {roc_auc_i:.2f})')
        ax.plot([0, 1], [0, 1], linestyle='--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC curve (multiclass)')
        ax.legend(loc="lower right", fontsize='small')
    fig.tight_layout()
    fig.canvas.draw()
    image = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
    image = image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)
    return Image.fromarray(image)


# ---------- Main pipeline ----------
def load_dataset(choice, uploaded_file, target_column):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file.name)
        if target_column is None or target_column.strip() == "":
            raise ValueError("Please provide target column name for CSV upload.")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found.")
        y = df[target_column].values
        X = df.drop(columns=[target_column]).values
        feature_names = list(df.drop(columns=[target_column]).columns)
        labels = np.unique(y).tolist()
        return X, y, feature_names, labels
    else:
        if choice == "Breast Cancer (sklearn)":
            data = load_breast_cancer()
        elif choice == "Wine (sklearn)":
            data = load_wine()
        elif choice == "Iris (sklearn)":
            data = load_iris()
        else:
            raise ValueError("Unknown dataset choice.")
        X = data.data
        y = data.target
        feature_names = list(data.feature_names) if hasattr(data, "feature_names") else [f"f{i}" for i in range(X.shape[1])]
        labels = [str(l) for l in np.unique(y)]
        return X, y, feature_names, labels

def run_pipeline(dataset_choice, uploaded_file, target_column,
                 test_size, n_estimators, random_state,
                 ga_pop, ga_gens, ga_mutation_rate):
    X, y, feature_names, labels = load_dataset(dataset_choice, uploaded_file, target_column)
    n_features = X.shape[1]
    n_classes = len(np.unique(y))
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=float(test_size), random_state=int(random_state))
    rf_params = {"n_estimators": int(n_estimators), "random_state": int(random_state), "n_jobs": -1}

    # Baseline
    t0 = time.time()
    clf_base = RandomForestClassifier(**rf_params)
    clf_base.fit(X_train, y_train)
    t_base = time.time() - t0
    y_pred_base = clf_base.predict(X_test)
    y_score_base = clf_base.predict_proba(X_test) if n_classes > 1 else np.zeros((X_test.shape[0], n_classes))
    cm_base = confusion_matrix(y_test, y_pred_base)
    auc_base = roc_auc_score(y_test, y_score_base[:, 1]) if n_classes == 2 else roc_auc_score(label_binarize(y_test, classes=np.arange(n_classes)), y_score_base, average="macro")

    # GA Feature Selection
    ga_start = time.time()
    selected_mask, best_score, _ = run_simple_ga(X_train, y_train, rf_params, pop_size=int(ga_pop), gens=int(ga_gens), mutation_rate=float(ga_mutation_rate))
    ga_time = time.time() - ga_start

    X_train_sel = X_train[:, selected_mask]
    X_test_sel = X_test[:, selected_mask]
    t1 = time.time()
    clf_ga = RandomForestClassifier(**rf_params)
    clf_ga.fit(X_train_sel, y_train)
    t_after = time.time() - t1
    y_pred_ga = clf_ga.predict(X_test_sel)
    y_score_ga = clf_ga.predict_proba(X_test_sel) if n_classes > 1 else np.zeros((X_test_sel.shape[0], n_classes))
    cm_ga = confusion_matrix(y_test, y_pred_ga)
    auc_ga = roc_auc_score(y_test, y_score_ga[:, 1]) if n_classes == 2 else roc_auc_score(label_binarize(y_test, classes=np.arange(n_classes)), y_score_ga, average="macro")

    # Plots
    fig_cm_base = plot_confusion(cm_base, labels)
    fig_roc_base = plot_roc(y_test, y_score_base, n_classes, labels)
    fig_cm_ga = plot_confusion(cm_ga, labels)
    fig_roc_ga = plot_roc(y_test, y_score_ga, n_classes, labels)

    selected_feature_names = [feature_names[i] for i in range(n_features) if selected_mask[i]]
    num_selected = int(selected_mask.sum())

    text_summary = (
        f"Baseline train time: {t_base:.4f}s\nBaseline AUC: {auc_base:.4f}\n\n"
        f"GA best CV score: {best_score:.4f}\nGA runtime: {ga_time:.4f}s\n\n"
        f"Selected features count: {num_selected}\nSelected features: {selected_feature_names}\n\n"
        f"Train time AFTER GA: {t_after:.4f}s\nPost-GA AUC: {auc_ga:.4f}"
    )

    return fig_cm_base, fig_roc_base, fig_cm_ga, fig_roc_ga, text_summary


# ---------- Gradio UI ----------
with gr.Blocks() as demo:
    gr.Markdown("## Feature Reduction Using Genetic Algorithm (GA)\nChoose a dataset or upload CSV and press **Run**")

    with gr.Row():
        with gr.Column(scale=2):
            dataset_choice = gr.Dropdown(
                choices=["Breast Cancer (sklearn)", "Wine (sklearn)", "Iris (sklearn)"],
                value="Breast Cancer (sklearn)",
                label="Select dataset"
            )
            uploaded_file = gr.File(label="Upload CSV (optional)", file_types=[".csv"])
            target_col = gr.Textbox(label="Target column for CSV", placeholder="e.g., target")
            test_size = gr.Slider(label="Test size fraction", minimum=0.1, maximum=0.5, step=0.05, value=0.2)
            n_estimators = gr.Slider(label="RandomForest n_estimators", minimum=10, maximum=500, step=10, value=100)
            random_state = gr.Number(label="Random seed", value=42)
        with gr.Column(scale=1):
            gr.Markdown("### GA Parameters")
            ga_pop = gr.Slider(label="GA population size", minimum=6, maximum=100, step=2, value=20)
            ga_gens = gr.Slider(label="GA generations", minimum=1, maximum=50, step=1, value=8)
            ga_mutation_rate = gr.Slider(label="GA mutation rate", minimum=0.0, maximum=0.5, step=0.01, value=0.02)
            run_btn = gr.Button("Run GA Feature Selection")

    with gr.Row():
        with gr.Column():
            cm_base_out = gr.Image(type="pil", label="Confusion Matrix (Baseline)")
            roc_base_out = gr.Image(type="pil", label="ROC Curve (Baseline)")
        with gr.Column():
            cm_ga_out = gr.Image(type="pil", label="Confusion Matrix (Post-GA)")
            roc_ga_out = gr.Image(type="pil", label="ROC Curve (Post-GA)")

    summary_out = gr.Textbox(label="Summary", lines=12)

    run_btn.click(
        run_pipeline,
        inputs=[dataset_choice, uploaded_file, target_col, test_size, n_estimators, random_state,
                ga_pop, ga_gens, ga_mutation_rate],
        outputs=[cm_base_out, roc_base_out, cm_ga_out, roc_ga_out, summary_out],
        show_progress=True
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
