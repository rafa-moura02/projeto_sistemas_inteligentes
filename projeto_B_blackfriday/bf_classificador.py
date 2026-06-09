import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from pprint import pprint
from pickle import dump

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, RandomizedSearchCV, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score, classification_report
from imblearn.over_sampling import SMOTE

def treinar_pipeline(target_nome, dados_atributos_enc, dados_classe):

    print(f"\n{'#'*60}")
    print(f"# TARGET: {target_nome}")
    print(f"{'#'*60}")
    print("\nDistribuição original das classes:")
    print(dados_classe.value_counts().sort_index())

    # PASSO 1 – NORMALIZAR: padroniza os atributos para média 0 e desvio 1
    print("\n### PASSO 1 – NORMALIZAR ###")
    scaler = StandardScaler()
    atributos_norm = pd.DataFrame(
        scaler.fit_transform(dados_atributos_enc),
        columns=dados_atributos_enc.columns
    )
    nome_scaler = f"bf_{target_nome.replace(' ', '_').lower()}_scaler.pkl"
    dump(scaler, open(nome_scaler, 'wb'))
    print(f"OK – {nome_scaler} salvo")

    # PASSO 2 – BALANCEAR: gera amostras sintéticas para equilibrar as classes
    print("\n### PASSO 2 – BALANCEAR (SMOTE) ###")
    resampler = SMOTE(random_state=42)
    atributos_b, classes_b = resampler.fit_resample(atributos_norm, dados_classe)
    print("Distribuição após SMOTE:")
    pprint(dict(sorted(Counter(classes_b).items())))

    atributos_train, atributos_teste, classe_train, classe_test = train_test_split(
        atributos_b, classes_b, test_size=0.3, random_state=42
    )

    # PASSO 3 – HIPERPARAMETRIZAR: busca os melhores parâmetros para cada algoritmo
    print("\n### PASSO 3 – HIPERPARAMETRIZAR (RandomizedSearchCV) ###")

    dt_grid = {
        'max_depth':         [None, 5, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'criterion':         ['gini', 'entropy']
    }
    knn_grid = {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights':     ['uniform', 'distance'],
        'metric':      ['euclidean', 'manhattan']
    }

    estimadores = {
        'DecisionTree': (DecisionTreeClassifier(random_state=42), dt_grid),
        'KNN':          (KNeighborsClassifier(),                  knn_grid),
        'NaiveBayes':   (GaussianNB(),                            None), # sem hiperparâmetros
    }

    melhores_modelos = {}
    for nome, (est, grid) in estimadores.items():
        print(f"\n  -- {nome} --")
        if grid:
            search = RandomizedSearchCV(
                estimator=est,
                param_distributions=grid,
                n_iter=10, cv=3, verbose=1, n_jobs=-1, random_state=42
            )
            search.fit(atributos_b, classes_b)
            print("  Melhores parâmetros:")
            pprint(search.best_params_)
            melhores_modelos[nome] = search.best_estimator_
        else:
            est.fit(atributos_b, classes_b)
            melhores_modelos[nome] = est

    # PASSO 4 – TREINAR: avalia os modelos com cross-val e seleciona o melhor
    print("\n### PASSO 4 – TREINAR ###")

    scoring = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
    resultados_cv = {}

    for nome, modelo in melhores_modelos.items():
        print(f"\n  -- {nome} (cross-val 10-fold) --")
        scores = cross_validate(modelo, atributos_b, classes_b, scoring=scoring, cv=10, n_jobs=-1, verbose=1)
        resultados_cv[nome] = scores
        print(f"  Acurácia  : {scores['test_accuracy'].mean():.4f}")
        print(f"  F1-Score  : {scores['test_f1_macro'].mean():.4f}")
        print(f"  Precision : {scores['test_precision_macro'].mean():.4f}")
        print(f"  Recall    : {scores['test_recall_macro'].mean():.4f}")

    # seleciona o modelo com maior acurácia média no cross-val
    melhor_nome   = max(resultados_cv, key=lambda n: resultados_cv[n]['test_accuracy'].mean())
    melhor_modelo = melhores_modelos[melhor_nome]
    print(f"\n>>> Melhor modelo para {target_nome}: {melhor_nome} <<<")

    melhor_modelo.fit(atributos_train, classe_train)
    nome_pkl = f"bf_{target_nome.replace(' ', '_').lower()}_model.pkl"
    dump(melhor_modelo, open(nome_pkl, 'wb'))
    print(f"OK – {nome_pkl} salvo")

    # PASSO 5 – ATUALIZAR ACURÁCIA: métricas finais do modelo selecionado
    print("\n### PASSO 5 – ATUALIZAR ACURÁCIA ###")

    pred = melhor_modelo.predict(atributos_teste)

    print(f"Acurácia global : {accuracy_score(classe_test, pred):.4f}")
    print(f"F1-Score (macro): {f1_score(classe_test, pred, average='macro', zero_division=0):.4f}")
    print("\nRelatório por classe:")
    print(classification_report(classe_test, pred, zero_division=0))

    cm = confusion_matrix(classe_test, pred)
    classes_unicas = np.unique(classe_test)
    print("Especificidade e Sensibilidade por classe:")
    for i, cls in enumerate(classes_unicas):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        print(f"  [{cls}]  Sensibilidade={tp/(tp+fn) if (tp+fn)>0 else 0:.4f}  Especificidade={tn/(tn+fp) if (tn+fp)>0 else 0:.4f}")

    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_estimator(
        melhor_modelo, atributos_teste, classe_test,
        ax=ax, cmap='Oranges', xticks_rotation='vertical'
    )
    ax.set_title(f'Matriz de Confusão – {target_nome} ({melhor_nome})')
    plt.tight_layout()
    nome_png = f"bf_confusion_{target_nome.replace(' ', '_').lower()}.png"
    plt.savefig(nome_png, dpi=150)
    plt.show()

    return melhor_modelo


print("=" * 60)
print("PROJETO B – Black Friday Sales Classifier")
print("=" * 60)

dados = pd.read_csv('black_friday_sales.csv')
print(f"\nShape original: {dados.shape}")
print("\nValores nulos por coluna:")
print(dados.isnull().sum())

colunas_alvo = ['product_category', 'payment_method', 'age_group']
colunas_drop = ['transaction_id', 'customer_id', 'purchase_date', 'product_id']
dados = dados.drop(columns=[c for c in colunas_drop if c in dados.columns])
dados = dados.dropna(subset=colunas_alvo + [c for c in dados.columns if c not in colunas_alvo]).reset_index(drop=True)
print(f"\nShape após remoção de nulos: {dados.shape}")

dados_enc = dados.copy()
le_dict = {}
for col in dados_enc.columns:
    if dados_enc[col].dtype == object or dados_enc[col].dtype.name == 'category':
        le = LabelEncoder()
        dados_enc[col] = le.fit_transform(dados_enc[col].astype(str))
        le_dict[col] = le
        print(f"  Encoded: {col}")

# separar targets antes de forçar numérico
target_product  = dados_enc['product_category'].copy()
target_payment  = dados_enc['payment_method'].copy()
target_age      = dados_enc['age_group'].copy()

# features sem as colunas alvo, todas numéricas
features = dados_enc.drop(columns=colunas_alvo)
features = features.apply(pd.to_numeric, errors='coerce').fillna(0)

treinar_pipeline('product_category', features, target_product)
treinar_pipeline('payment_method',   features, target_payment)
treinar_pipeline('age_group',        features, target_age)

print("\n" + "=" * 60)
print("Treinamento concluído.")
print("=" * 60)
