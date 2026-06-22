from __future__ import annotations

import json
import os
from pathlib import Path
from textwrap import dedent

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("OMP_NUM_THREADS", "3")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "diabetes.csv"
DOCS_DIR = ROOT / "docs"
RANDOM_STATE = 42

TARGET = "Outcome"
MISSING_ZERO_COLUMNS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Replace physiologically impossible zero values with missing values."""
    cleaned = df.copy()
    cleaned[MISSING_ZERO_COLUMNS] = cleaned[MISSING_ZERO_COLUMNS].replace(0, np.nan)
    return cleaned


def preprocessing_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def model_definitions() -> dict[str, object]:
    logistic = LogisticRegression(
        max_iter=2500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    decision_tree = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=12,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    random_forest = RandomForestClassifier(
        n_estimators=350,
        max_depth=5,
        min_samples_leaf=6,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    gradient_boosting = GradientBoostingClassifier(random_state=RANDOM_STATE)
    knn = KNeighborsClassifier(n_neighbors=17, weights="distance")

    ensemble = VotingClassifier(
        estimators=[
            ("logistica", logistic),
            ("random_forest", random_forest),
            ("gradient_boosting", gradient_boosting),
        ],
        voting="soft",
        weights=[1, 2, 2],
    )

    return {
        "Regressao logistica": logistic,
        "Arvore de decisao": decision_tree,
        "Random forest": random_forest,
        "Gradient boosting": gradient_boosting,
        "KNN": knn,
        "Ensemble soft voting": ensemble,
    }


def evaluate_models(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict[str, dict]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    fitted: dict[str, dict] = {}
    for name, estimator in model_definitions().items():
        pipeline = Pipeline(
            steps=[
                ("prep", preprocessing_pipeline()),
                ("model", estimator),
            ]
        )
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        row = {
            "Modelo": name,
            "Acuracia": accuracy_score(y_test, y_pred),
            "Precisao": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1": f1_score(y_test, y_pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, y_prob),
            "CV_ROC_AUC_media": cv_scores["test_roc_auc"].mean(),
            "CV_ROC_AUC_desvio": cv_scores["test_roc_auc"].std(),
        }
        rows.append(row)
        fitted[name] = {
            "pipeline": pipeline,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

    metrics = pd.DataFrame(rows).sort_values(
        by=["ROC_AUC", "F1", "Recall"], ascending=False
    )
    return metrics, fitted


def build_pca_and_clusters(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    X_scaled = scaler.fit_transform(X_imputed)

    silhouette_rows = []
    label_by_k = {}
    for k in range(2, 7):
        kmeans = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        labels = kmeans.fit_predict(X_scaled)
        silhouette_rows.append({"k": k, "silhouette": silhouette_score(X_scaled, labels)})
        label_by_k[k] = labels

    silhouette_df = pd.DataFrame(silhouette_rows)
    best_k = int(silhouette_df.sort_values("silhouette", ascending=False).iloc[0]["k"])
    labels = label_by_k[best_k]

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "Outcome": np.where(y.to_numpy() == 1, "Diabetes", "Sem diabetes"),
            "Outcome_bin": y.to_numpy(),
            "Cluster": [f"Cluster {value}" for value in labels],
        }
    )
    for column in X.columns:
        pca_df[column] = X_imputed[column]

    cluster_stats = (
        pca_df.groupby("Cluster")
        .agg(
            registros=("Outcome_bin", "size"),
            taxa_diabetes=("Outcome_bin", "mean"),
            glicose_media=("Glucose", "mean"),
            bmi_medio=("BMI", "mean"),
            idade_media=("Age", "mean"),
        )
        .reset_index()
        .sort_values("taxa_diabetes", ascending=False)
    )

    pca_info = {
        "best_k": best_k,
        "silhouette": float(
            silhouette_df.loc[silhouette_df["k"] == best_k, "silhouette"].iloc[0]
        ),
        "explained_variance_pc1": float(pca.explained_variance_ratio_[0]),
        "explained_variance_pc2": float(pca.explained_variance_ratio_[1]),
    }
    return pca_df, cluster_stats, pca_info


def inferential_analysis(df: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for column in X.columns:
        positive = df.loc[y == 1, column].dropna()
        negative = df.loc[y == 0, column].dropna()
        statistic, p_value = stats.ttest_ind(
            positive,
            negative,
            equal_var=False,
            nan_policy="omit",
        )
        rows.append(
            {
                "variavel": column,
                "media_sem_diabetes": negative.mean(),
                "media_diabetes": positive.mean(),
                "diferenca_media": positive.mean() - negative.mean(),
                "p_valor": p_value,
                "estatistica_t": statistic,
            }
        )
    tests = pd.DataFrame(rows).sort_values("p_valor")

    try:
        import statsmodels.api as sm

        imputed_X = pd.DataFrame(
            SimpleImputer(strategy="median").fit_transform(X),
            columns=X.columns,
        )
        X_with_const = sm.add_constant(imputed_X)
        logit = sm.Logit(y, X_with_const).fit(disp=False, maxiter=250)
        odds = pd.DataFrame(
            {
                "variavel": logit.params.index,
                "coeficiente": logit.params.values,
                "odds_ratio": np.exp(logit.params.values),
                "p_valor": logit.pvalues.values,
            }
        )
        odds = odds[odds["variavel"] != "const"].sort_values("p_valor")
    except Exception:
        odds = pd.DataFrame(columns=["variavel", "coeficiente", "odds_ratio", "p_valor"])

    return tests, odds


def random_forest_importance(fitted: dict[str, dict], feature_names: list[str]) -> pd.DataFrame:
    rf_pipeline = fitted["Random forest"]["pipeline"]
    importances = rf_pipeline.named_steps["model"].feature_importances_
    return (
        pd.DataFrame({"variavel": feature_names, "importancia": importances})
        .sort_values("importancia", ascending=False)
        .reset_index(drop=True)
    )


def format_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    selected = df[columns].copy()
    formatted = selected.astype(str)
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(formatted.iloc[i].tolist()) + " |"
        for i in range(len(formatted))
    ]
    return "\n".join([header, separator, *rows])


def create_figures(
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    fitted: dict[str, dict],
    best_model: str,
    pca_df: pd.DataFrame,
    cluster_stats: pd.DataFrame,
    importance: pd.DataFrame,
    tests: pd.DataFrame,
) -> list[tuple[str, go.Figure]]:
    palette = ["#006d77", "#e29578", "#355070", "#2a9d8f", "#9b5de5", "#f4a261"]

    metric_cols = ["Acuracia", "Precisao", "Recall", "F1", "ROC_AUC"]
    metrics_long = metrics.melt(
        id_vars="Modelo",
        value_vars=metric_cols,
        var_name="Metrica",
        value_name="Valor",
    )
    fig_metrics = px.bar(
        metrics_long,
        x="Modelo",
        y="Valor",
        color="Metrica",
        barmode="group",
        color_discrete_sequence=palette,
        title="Comparacao dos modelos no conjunto de teste",
        range_y=[0, 1],
    )
    fig_metrics.update_layout(xaxis_title="", yaxis_title="Pontuacao")

    fig_roc = go.Figure()
    for name, result in fitted.items():
        fpr, tpr, _ = roc_curve(result["y_test"], result["y_prob"])
        auc_value = roc_auc_score(result["y_test"], result["y_prob"])
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{name} ({auc_value:.3f})",
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"dash": "dash", "color": "#6c757d"},
            name="Aleatorio",
        )
    )
    fig_roc.update_layout(
        title="Curvas ROC",
        xaxis_title="Taxa de falso positivo",
        yaxis_title="Taxa de verdadeiro positivo",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
    )

    best = fitted[best_model]
    cm = confusion_matrix(best["y_test"], best["y_pred"], labels=[0, 1])
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        color_continuous_scale=["#f6f8fa", "#006d77"],
        x=["Previsto 0", "Previsto 1"],
        y=["Real 0", "Real 1"],
        title=f"Matriz de confusao - {best_model}",
    )
    fig_cm.update_layout(coloraxis_showscale=False)

    fig_pca = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Outcome",
        symbol="Cluster",
        hover_data=["Cluster", "Glucose", "BMI", "Age", "Insulin"],
        color_discrete_map={"Sem diabetes": "#006d77", "Diabetes": "#e76f51"},
        title="PCA em duas componentes com grupos do K-means",
    )
    fig_pca.update_layout(xaxis_title="PC1", yaxis_title="PC2")

    fig_clusters = px.bar(
        cluster_stats,
        x="Cluster",
        y="taxa_diabetes",
        color="taxa_diabetes",
        color_continuous_scale=["#94d2bd", "#ee9b00", "#ae2012"],
        text=cluster_stats["taxa_diabetes"].map(format_pct),
        hover_data=["registros", "glicose_media", "bmi_medio", "idade_media"],
        title="Taxa de diabetes por cluster",
        range_y=[0, max(0.75, cluster_stats["taxa_diabetes"].max() + 0.1)],
    )
    fig_clusters.update_layout(xaxis_title="", yaxis_title="Taxa de diabetes")

    fig_importance = px.bar(
        importance.head(8).sort_values("importancia"),
        x="importancia",
        y="variavel",
        orientation="h",
        color="importancia",
        color_continuous_scale=["#83c5be", "#006d77"],
        title="Variaveis mais importantes no Random Forest",
    )
    fig_importance.update_layout(xaxis_title="Importancia", yaxis_title="")

    top_features = ["Glucose", "BMI", "Age", "Insulin"]
    dist_df = df[top_features + [TARGET]].copy()
    dist_df[TARGET] = np.where(dist_df[TARGET] == 1, "Diabetes", "Sem diabetes")
    dist_long = dist_df.melt(id_vars=TARGET, var_name="Variavel", value_name="Valor")
    fig_dist = px.box(
        dist_long,
        x="Variavel",
        y="Valor",
        color=TARGET,
        points="outliers",
        color_discrete_map={"Sem diabetes": "#006d77", "Diabetes": "#e76f51"},
        title="Distribuicao das principais variaveis por desfecho",
    )
    fig_dist.update_layout(xaxis_title="", yaxis_title="Valor")

    tests_plot = tests.head(8).sort_values("diferenca_media")
    fig_tests = px.bar(
        tests_plot,
        x="diferenca_media",
        y="variavel",
        orientation="h",
        color="p_valor",
        color_continuous_scale=["#006d77", "#f4a261"],
        title="Diferenca media entre grupos e p-valor",
        hover_data=["media_sem_diabetes", "media_diabetes", "p_valor"],
    )
    fig_tests.update_layout(xaxis_title="Media diabetes - media sem diabetes", yaxis_title="")

    for fig in [
        fig_metrics,
        fig_roc,
        fig_cm,
        fig_pca,
        fig_clusters,
        fig_importance,
        fig_dist,
        fig_tests,
    ]:
        fig.update_layout(
            template="plotly_white",
            font={"family": "Arial, sans-serif"},
            title_font={"size": 18},
            margin={"l": 60, "r": 30, "t": 70, "b": 70},
        )

    return [
        ("Modelos", fig_metrics),
        ("Curvas ROC", fig_roc),
        ("Matriz de confusao", fig_cm),
        ("PCA e K-means", fig_pca),
        ("Clusters", fig_clusters),
        ("Importancia", fig_importance),
        ("Distribuicoes", fig_dist),
        ("Inferencia", fig_tests),
    ]


def write_dashboard(
    summary: dict,
    figures: list[tuple[str, go.Figure]],
    output_path: Path,
) -> None:
    cards = [
        ("Registros", f"{summary['registros']}"),
        ("Taxa de diabetes", format_pct(summary["taxa_diabetes"])),
        ("Melhor modelo", summary["melhor_modelo"]),
        ("ROC-AUC", f"{summary['roc_auc']:.3f}"),
        ("Recall", format_pct(summary["recall"])),
        ("K-means", f"k={summary['best_k']}"),
    ]
    cards_html = "\n".join(
        f"""
        <article class="metric-card">
          <span>{label}</span>
          <strong>{value}</strong>
        </article>
        """
        for label, value in cards
    )

    figure_html = []
    for index, (title, fig) in enumerate(figures):
        include_js = True if index == 0 else False
        figure_html.append(
            f"""
            <section class="viz-panel">
              <h2>{title}</h2>
              {pio.to_html(fig, full_html=False, include_plotlyjs=include_js, config={"displayModeBar": True, "responsive": True})}
            </section>
            """
        )

    html = f"""<!doctype html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Projeto Diabetes - Visualizacao de Resultados</title>
  <style>
    :root {{
      --ink: #172027;
      --muted: #5f6b76;
      --line: #d8dee4;
      --surface: #ffffff;
      --bg: #f5f7f8;
      --accent: #006d77;
      --warm: #e76f51;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      color: var(--ink);
      background: var(--bg);
    }}
    header {{
      background: #ffffff;
      border-bottom: 1px solid var(--line);
      padding: 28px min(5vw, 56px);
    }}
    header h1 {{
      margin: 0 0 8px;
      font-size: clamp(28px, 4vw, 44px);
      letter-spacing: 0;
    }}
    header p {{
      margin: 0;
      max-width: 900px;
      color: var(--muted);
      line-height: 1.6;
    }}
    main {{
      width: min(1180px, calc(100% - 32px));
      margin: 24px auto 48px;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .metric-card {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }}
    .metric-card span {{
      display: block;
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 8px;
    }}
    .metric-card strong {{
      display: block;
      color: var(--ink);
      font-size: clamp(20px, 2.4vw, 28px);
      line-height: 1.1;
      overflow-wrap: anywhere;
    }}
    .viz-panel {{
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px;
      margin: 16px 0;
    }}
    .viz-panel h2 {{
      margin: 0 0 8px;
      font-size: 18px;
      letter-spacing: 0;
    }}
    .note {{
      color: var(--muted);
      line-height: 1.6;
      margin: 0 0 18px;
    }}
    footer {{
      width: min(1180px, calc(100% - 32px));
      margin: 0 auto 40px;
      color: var(--muted);
      font-size: 13px;
    }}
  </style>
</head>
<body>
  <header>
    <h1>Projeto Diabetes</h1>
    <p>Visualizacao interativa dos resultados de limpeza, modelagem supervisionada, combinacao de modelos, PCA, K-means e inferencia estatistica.</p>
  </header>
  <main>
    <section class="metric-grid" aria-label="Resumo dos resultados">
      {cards_html}
    </section>
    <p class="note">O alvo e <strong>Outcome</strong>, em que 1 indica presenca de diabetes e 0 indica ausencia. Valores zero impossiveis em glicose, pressao, espessura da pele, insulina e BMI foram tratados como ausentes e imputados pela mediana.</p>
    {''.join(figure_html)}
  </main>
  <footer>
    Arquivo gerado por src/analisar_diabetes.py a partir de diabetes.csv.
  </footer>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def write_report(
    summary: dict,
    metrics: pd.DataFrame,
    importance: pd.DataFrame,
    cluster_stats: pd.DataFrame,
    tests: pd.DataFrame,
    odds: pd.DataFrame,
    output_path: Path,
) -> None:
    metrics_report = metrics.copy()
    for col in ["Acuracia", "Precisao", "Recall", "F1", "ROC_AUC", "CV_ROC_AUC_media", "CV_ROC_AUC_desvio"]:
        metrics_report[col] = metrics_report[col].map(lambda value: f"{value:.3f}")

    importance_report = importance.head(6).copy()
    importance_report["importancia"] = importance_report["importancia"].map(lambda value: f"{value:.3f}")

    cluster_report = cluster_stats.copy()
    cluster_report["taxa_diabetes"] = cluster_report["taxa_diabetes"].map(format_pct)
    for col in ["glicose_media", "bmi_medio", "idade_media"]:
        cluster_report[col] = cluster_report[col].map(lambda value: f"{value:.1f}")

    tests_report = tests.head(6).copy()
    for col in ["media_sem_diabetes", "media_diabetes", "diferenca_media"]:
        tests_report[col] = tests_report[col].map(lambda value: f"{value:.2f}")
    tests_report["p_valor"] = tests_report["p_valor"].map(lambda value: f"{value:.3g}")

    if not odds.empty:
        odds_report = odds.head(6).copy()
        odds_report["odds_ratio"] = odds_report["odds_ratio"].map(lambda value: f"{value:.3f}")
        odds_report["p_valor"] = odds_report["p_valor"].map(lambda value: f"{value:.3g}")
        odds_table = markdown_table(odds_report, ["variavel", "odds_ratio", "p_valor"])
    else:
        odds_table = "Nao foi possivel ajustar a regressao logistica inferencial."

    content = dedent(
        f"""
        # Projeto final - Diabetes

        Este projeto analisa o arquivo `diabetes.csv` e entrega uma visualizacao interativa em `docs/visualizacao_resultados.html`. O objetivo e identificar padroes associados ao desfecho de diabetes e comparar modelos estatisticos/de aprendizado de maquina.

        ## Coleta de dados

        A base possui {summary['registros']} registros e {summary['variaveis']} variaveis preditoras numericas. O alvo e `Outcome`, em que `1` representa caso positivo para diabetes e `0` representa caso negativo.

        A taxa observada de diabetes na amostra e {format_pct(summary['taxa_diabetes'])}. Durante a preparacao, valores zero em `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` e `BMI` foram tratados como ausentes por serem fisiologicamente improvaveis. Esses campos foram imputados pela mediana dentro do pipeline de modelagem.

        ## Modelagem

        O conjunto foi dividido em treino e teste com estratificacao, mantendo 20% dos dados para teste. Foram avaliados regressao logistica, arvore de decisao, random forest, gradient boosting, KNN e um ensemble por soft voting combinando regressao logistica, random forest e gradient boosting. A validacao cruzada usou 5 folds no conjunto de treino.

        {markdown_table(metrics_report, ["Modelo", "Acuracia", "Precisao", "Recall", "F1", "ROC_AUC", "CV_ROC_AUC_media", "CV_ROC_AUC_desvio"])}

        O melhor modelo pelo criterio principal de ROC-AUC foi **{summary['melhor_modelo']}**, com ROC-AUC de {summary['roc_auc']:.3f}, F1 de {summary['f1']:.3f} e recall de {format_pct(summary['recall'])} no conjunto de teste.

        Tambem foram aplicados PCA e K-means para visualizar a estrutura dos dados sem usar o rotulo como entrada. O melhor numero de clusters pelo indice de silhueta entre k=2 e k=6 foi k={summary['best_k']} (silhueta={summary['silhouette']:.3f}). As duas primeiras componentes principais explicaram {format_pct(summary['pca_explained'])} da variancia total.

        {markdown_table(cluster_report, ["Cluster", "registros", "taxa_diabetes", "glicose_media", "bmi_medio", "idade_media"])}

        Principais variaveis pelo Random Forest:

        {markdown_table(importance_report, ["variavel", "importancia"])}

        Para apoiar a inferencia, foram comparadas medias entre os grupos com e sem diabetes usando teste t de Welch:

        {markdown_table(tests_report, ["variavel", "media_sem_diabetes", "media_diabetes", "diferenca_media", "p_valor"])}

        A regressao logistica inferencial indicou os seguintes sinais em odds ratio:

        {odds_table}

        ## Conclusoes

        A glicose aparece como o fator mais forte de separacao entre os grupos, seguida por variaveis associadas a composicao corporal e historico familiar, como BMI e DiabetesPedigreeFunction. A diferenca media de glicose entre pessoas com e sem diabetes e estatisticamente relevante na amostra.

        O ensemble e os modelos baseados em arvores apresentaram bom desempenho geral, mas a escolha final deve considerar o objetivo operacional. Se a prioridade for triagem, recall alto e curva ROC sao mais importantes para reduzir falsos negativos. Se a prioridade for confirmacao, precisao passa a ter maior peso.

        A visualizacao por PCA mostra que existe sobreposicao entre classes, o que explica por que o problema nao e perfeitamente separavel. Mesmo assim, os clusters revelam grupos com taxas de diabetes distintas, reforcando que combinacoes de glicose, BMI, idade e insulina ajudam a segmentar risco.

        Como proximos passos, recomenda-se validar o modelo em uma base externa, revisar possiveis vieses da amostra e calibrar o limiar de decisao conforme o custo pratico de falsos positivos e falsos negativos.
        """
    ).strip()
    content = "\n".join(
        line[8:] if line.startswith("        ") else line
        for line in content.splitlines()
    )

    output_path.write_text(content + "\n", encoding="utf-8")


def main() -> None:
    DOCS_DIR.mkdir(exist_ok=True)

    raw_df = pd.read_csv(DATA_PATH)
    df = clean_data(raw_df)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    metrics, fitted = evaluate_models(X, y)
    best_model = metrics.iloc[0]["Modelo"]
    pca_df, cluster_stats, pca_info = build_pca_and_clusters(X, y)
    tests, odds = inferential_analysis(df, X, y)
    importance = random_forest_importance(fitted, list(X.columns))

    best_row = metrics.iloc[0]
    summary = {
        "registros": int(len(df)),
        "variaveis": int(X.shape[1]),
        "taxa_diabetes": float(y.mean()),
        "melhor_modelo": best_model,
        "roc_auc": float(best_row["ROC_AUC"]),
        "f1": float(best_row["F1"]),
        "recall": float(best_row["Recall"]),
        "best_k": int(pca_info["best_k"]),
        "silhouette": float(pca_info["silhouette"]),
        "pca_explained": float(
            pca_info["explained_variance_pc1"] + pca_info["explained_variance_pc2"]
        ),
    }

    metrics.to_csv(DOCS_DIR / "metricas_modelos.csv", index=False)
    importance.to_csv(DOCS_DIR / "importancia_variaveis.csv", index=False)
    cluster_stats.to_csv(DOCS_DIR / "clusters.csv", index=False)
    tests.to_csv(DOCS_DIR / "inferencia_testes.csv", index=False)
    odds.to_csv(DOCS_DIR / "regressao_logistica_odds.csv", index=False)
    pca_df.to_csv(DOCS_DIR / "pca_clusters.csv", index=False)
    (DOCS_DIR / "resumo_resultados.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    figures = create_figures(
        df=raw_df,
        metrics=metrics,
        fitted=fitted,
        best_model=best_model,
        pca_df=pca_df,
        cluster_stats=cluster_stats,
        importance=importance,
        tests=tests,
    )
    write_dashboard(summary, figures, DOCS_DIR / "visualizacao_resultados.html")
    write_report(
        summary=summary,
        metrics=metrics,
        importance=importance,
        cluster_stats=cluster_stats,
        tests=tests,
        odds=odds,
        output_path=DOCS_DIR / "relatorio_projeto.md",
    )

    print("Entrega gerada em docs/")
    print(f"Melhor modelo: {best_model}")
    print(f"ROC-AUC: {summary['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
