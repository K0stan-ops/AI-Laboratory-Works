from pathlib import Path

# Local execution instead of Google Colab upload.
ROOT = Path(__file__).resolve().parent

# ЗАВДАННЯ 2.1. Класифікація доходу лінійним SVM

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Завантаження даних
columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week",
    "native-country", "income"
]

data = pd.read_csv(
    ROOT / "income_data.txt",
    names=columns,
    skipinitialspace=True,
    na_values="?"
)

print("Початкова форма набору:", data.shape)
print("\nПерші 5 записів:")
print(data.head())

# 2. Видалення записів із пропусками
missing_rows = data.isna().any(axis=1).sum()
data = data.dropna().copy()

print("\nВидалено записів із пропусками:", missing_rows)
print("Залишилось записів:", len(data))
print("\nКількість записів кожного класу:")
print(data["income"].value_counts())

# 3. Відокремлення ознак від цільової змінної
X = data.drop(columns="income")
y = data["income"].map({"<=50K": 0, ">50K": 1})

numeric_columns = X.select_dtypes(include="number").columns.tolist()
categorical_columns = X.select_dtypes(exclude="number").columns.tolist()

print("\nЧислові ознаки:", numeric_columns)
print("\nКатегоріальні ознаки:", categorical_columns)

# 4. Розбиття: 80% для навчання, 20% для перевірки
# stratify зберігає приблизно однакові частки класів.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=5,
    stratify=y
)

print("\nНавчальна вибірка:", X_train.shape)
print("Тестова вибірка:", X_test.shape)

# 5. Підготовка ознак
# Числові значення зберігаємо.
# Категорії кодуємо цілими числами окремо для кожного стовпця.
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numeric_columns),
        (
            "categorical",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1
            ),
            categorical_columns
        )
    ]
)

# Pipeline навчає кодування та масштабування лише на навчальних даних.
classifier = Pipeline([
    ("preprocessing", preprocessor),
    ("scaling", StandardScaler()),
    (
        "svm",
        LinearSVC(
            random_state=0,
            dual=False,
            max_iter=20000
        )
    )
])

# 6. Навчання та прогноз для тестової вибірки
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

# 7. Показники якості
# Weighted враховує кількість прикладів у кожному класі.
metrics_table = pd.DataFrame({
    "Показник": [
        "Accuracy — частка правильних прогнозів",
        "Precision — точність (weighted)",
        "Recall — повнота (weighted)",
        "F1 — F-міра (weighted)"
    ],
    "Значення, %": [
        accuracy_score(y_test, y_pred) * 100,
        precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ) * 100,
        recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ) * 100,
        f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        ) * 100
    ]
})

print("\nПОКАЗНИКИ ЯКОСТІ НА ТЕСТОВІЙ ВИБІРЦІ:")
print(metrics_table.round(2))

print("\nЗВІТ ПРО КЛАСИФІКАЦІЮ:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["<=50K", ">50K"],
    digits=4,
    zero_division=0
))

# 8. Матриця помилок
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["<=50K", ">50K"],
    cmap="Blues",
    values_format="d"
)
plt.title("Лінійний SVM: матриця помилок")
plt.xlabel("Передбачений клас")
plt.ylabel("Справжній клас")
plt.tight_layout()
plt.show()

# 9. Трикратна крос-валідація лише на навчальній вибірці
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=5
)

cv_f1 = cross_val_score(
    classifier,
    X_train,
    y_train,
    cv=cv,
    scoring="f1_weighted"
)

print("\nF1 для кожного прогону крос-валідації:")
print(np.round(cv_f1 * 100, 2))
print(f"Середня F1 крос-валідації: {cv_f1.mean() * 100:.2f}%")

# 10. Прогноз для людини з методички
input_data = pd.DataFrame([[
    37, "Private", 215646, "HS-grad", 9, "Never-married",
    "Handlers-cleaners", "Not-in-family", "White", "Male",
    0, 0, 40, "United-States"
]], columns=X.columns)

predicted_class = int(classifier.predict(input_data)[0])
predicted_label = {0: "<=50K", 1: ">50K"}[predicted_class]

print("\nДАНІ ЛЮДИНИ ДЛЯ ПРОГНОЗУ:")
print(input_data)

print("Передбачений клас:", predicted_label)

if predicted_class == 0:
    print("Модель прогнозує річний дохід не більше 50 000 доларів.")
else:
    print("Модель прогнозує річний дохід понад 50 000 доларів.")
# ЗАВДАННЯ 2.2.1. SVM із поліноміальним ядром

from sklearn.base import clone
from sklearn.svm import SVC
from time import perf_counter

# Копіюємо pipeline із завдання 2.1 і замінюємо класифікатор.
# Кодування та масштабування навчатимуться заново на X_train.
poly_classifier = clone(classifier)

poly_classifier.set_params(
    svm=SVC(
        kernel="poly",
        degree=8,
        C=1.0,
        gamma="scale",
        coef0=0.0,
        cache_size=512
    )
)

print("Навчання SVM із поліноміальним ядром...", flush=True)

start = perf_counter()
poly_classifier.fit(X_train, y_train)
training_time = perf_counter() - start

poly_pred = poly_classifier.predict(X_test)

poly_results = pd.DataFrame({
    "Показник": [
        "Accuracy",
        "Precision (weighted)",
        "Recall (weighted)",
        "F1 (weighted)"
    ],
    "Значення, %": [
        accuracy_score(y_test, poly_pred) * 100,
        precision_score(
            y_test, poly_pred, average="weighted", zero_division=0
        ) * 100,
        recall_score(
            y_test, poly_pred, average="weighted", zero_division=0
        ) * 100,
        f1_score(
            y_test, poly_pred, average="weighted", zero_division=0
        ) * 100
    ]
})

print(f"\nЧас навчання: {training_time:.2f} с")
print("\nПОКАЗНИКИ ЯКОСТІ:")
print(poly_results.round(2))

print("\nЗВІТ ПРО КЛАСИФІКАЦІЮ:")
print(classification_report(
    y_test,
    poly_pred,
    labels=[0, 1],
    target_names=["<=50K", ">50K"],
    digits=4,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    poly_pred,
    labels=[0, 1],
    display_labels=["<=50K", ">50K"],
    cmap="Blues",
    values_format="d"
)

plt.title("SVM: поліноміальне ядро, degree=8")
plt.xlabel("Передбачений клас")
plt.ylabel("Справжній клас")
plt.tight_layout()
plt.show()

poly_class = int(poly_classifier.predict(input_data)[0])
print(
    "\nПрогноз для людини з методички:",
    {0: "<=50K", 1: ">50K"}[poly_class]
)
# ЗАВДАННЯ 2.2.2. SVM із гаусовим ядром RBF

from sklearn.base import clone
from sklearn.svm import SVC
from time import perf_counter

rbf_classifier = clone(classifier)

rbf_classifier.set_params(
    svm=SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        cache_size=512
    )
)

print("Навчання SVM із гаусовим ядром RBF...", flush=True)

start = perf_counter()
rbf_classifier.fit(X_train, y_train)
training_time = perf_counter() - start

rbf_pred = rbf_classifier.predict(X_test)

rbf_results = pd.DataFrame({
    "Показник": [
        "Accuracy",
        "Precision (weighted)",
        "Recall (weighted)",
        "F1 (weighted)"
    ],
    "Значення, %": [
        accuracy_score(y_test, rbf_pred) * 100,
        precision_score(
            y_test, rbf_pred, average="weighted", zero_division=0
        ) * 100,
        recall_score(
            y_test, rbf_pred, average="weighted", zero_division=0
        ) * 100,
        f1_score(
            y_test, rbf_pred, average="weighted", zero_division=0
        ) * 100
    ]
})

print(f"\nЧас навчання: {training_time:.2f} с")
print("\nПОКАЗНИКИ ЯКОСТІ:")
print(rbf_results.round(2))

print("\nЗВІТ ПРО КЛАСИФІКАЦІЮ:")
print(classification_report(
    y_test,
    rbf_pred,
    labels=[0, 1],
    target_names=["<=50K", ">50K"],
    digits=4,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    rbf_pred,
    labels=[0, 1],
    display_labels=["<=50K", ">50K"],
    cmap="Blues",
    values_format="d"
)

plt.title("SVM: гаусове ядро RBF")
plt.xlabel("Передбачений клас")
plt.ylabel("Справжній клас")
plt.tight_layout()
plt.show()

rbf_class = int(rbf_classifier.predict(input_data)[0])
print(
    "\nПрогноз для людини з методички:",
    {0: "<=50K", 1: ">50K"}[rbf_class]
)
# ЗАВДАННЯ 2.2.3. SVM із сигмоїдальним ядром

from sklearn.base import clone
from sklearn.svm import SVC
from time import perf_counter

sigmoid_classifier = clone(classifier)

sigmoid_classifier.set_params(
    svm=SVC(
        kernel="sigmoid",
        C=1.0,
        gamma="scale",
        coef0=0.0,
        cache_size=512
    )
)

print("Навчання SVM із сигмоїдальним ядром...", flush=True)

start = perf_counter()
sigmoid_classifier.fit(X_train, y_train)
training_time = perf_counter() - start

sigmoid_pred = sigmoid_classifier.predict(X_test)

sigmoid_results = pd.DataFrame({
    "Показник": [
        "Accuracy",
        "Precision (weighted)",
        "Recall (weighted)",
        "F1 (weighted)"
    ],
    "Значення, %": [
        accuracy_score(y_test, sigmoid_pred) * 100,
        precision_score(
            y_test, sigmoid_pred, average="weighted", zero_division=0
        ) * 100,
        recall_score(
            y_test, sigmoid_pred, average="weighted", zero_division=0
        ) * 100,
        f1_score(
            y_test, sigmoid_pred, average="weighted", zero_division=0
        ) * 100
    ]
})

print(f"\nЧас навчання: {training_time:.2f} с")
print("\nПОКАЗНИКИ ЯКОСТІ:")
print(sigmoid_results.round(2))

print("\nЗВІТ ПРО КЛАСИФІКАЦІЮ:")
print(classification_report(
    y_test,
    sigmoid_pred,
    labels=[0, 1],
    target_names=["<=50K", ">50K"],
    digits=4,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    sigmoid_pred,
    labels=[0, 1],
    display_labels=["<=50K", ">50K"],
    cmap="Blues",
    values_format="d"
)

plt.title("SVM: сигмоїдальне ядро")
plt.xlabel("Передбачений клас")
plt.ylabel("Справжній клас")
plt.tight_layout()
plt.show()

sigmoid_class = int(sigmoid_classifier.predict(input_data)[0])
print(
    "\nПрогноз для людини з методички:",
    {0: "<=50K", 1: ">50K"}[sigmoid_class]
)

# Підсумкове порівняння всіх чотирьох моделей
comparison_rows = []

for name, predictions in [
    ("Лінійний SVM", y_pred),
    ("Поліноміальний SVM", poly_pred),
    ("Гаусовий SVM (RBF)", rbf_pred),
    ("Сигмоїдальний SVM", sigmoid_pred)
]:
    comparison_rows.append({
        "Модель": name,
        "Accuracy, %": accuracy_score(y_test, predictions) * 100,
        "Precision, %": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100,
        "Recall, %": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100,
        "F1, %": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100
    })

svm_comparison = pd.DataFrame(comparison_rows)

print("\nПІДСУМКОВЕ ПОРІВНЯННЯ SVM:")
print(svm_comparison.round(2))
# ЗАВДАННЯ 2.3. Частина 1: дослідження набору Iris

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from pandas.plotting import scatter_matrix

# 1. Завантаження вбудованого набору даних
iris_dataset = load_iris()

print("Ключі набору:")
print(iris_dataset.keys())

print("\nПОВНИЙ ОПИС НАБОРУ:")
print(iris_dataset["DESCR"])

print("\nНазви класів:", iris_dataset.target_names)
print("Назви ознак:", iris_dataset.feature_names)

print("\nТип data:", type(iris_dataset.data))
print("Форма data:", iris_dataset.data.shape)
print("Тип target:", type(iris_dataset.target))
print("Форма target:", iris_dataset.target.shape)

print("\nПерші 5 прикладів:")
print(iris_dataset.data[:5])

print("\nМітки всіх прикладів:")
print(iris_dataset.target)

# Використовуємо окремі назви змінних,
# щоб зберегти дані про доходи з попередніх завдань.
iris_columns = [
    "sepal-length",
    "sepal-width",
    "petal-length",
    "petal-width"
]

iris_features = pd.DataFrame(
    iris_dataset.data,
    columns=iris_columns
)

iris_table = iris_features.copy()
iris_table["class"] = iris_dataset.target_names[
    iris_dataset.target
]

print("\nФорма таблиці:", iris_table.shape)

print("\nПЕРШІ 20 ЗАПИСІВ:")
print(iris_table.head(20))

print("\nОПИСОВА СТАТИСТИКА:")
print(iris_features.describe().round(3))

print("\nКІЛЬКІСТЬ КВІТОК КОЖНОГО ВИДУ:")
print(iris_table.groupby("class").size())

print("\nКІЛЬКІСТЬ ПРОПУСКІВ:")
print(iris_table.isna().sum())

# 2. Діаграми розмаху
iris_features.plot(
    kind="box",
    subplots=True,
    layout=(2, 2),
    sharex=False,
    sharey=False,
    figsize=(10, 7)
)
plt.suptitle("Iris: діаграми розмаху ознак")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# 3. Гістограми
iris_features.hist(
    bins=15,
    figsize=(10, 7),
    edgecolor="black"
)
plt.suptitle("Iris: розподіли значень ознак")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

# 4. Матриця діаграм розсіювання
# Кольори відповідають класам:
# 0 — setosa, 1 — versicolor, 2 — virginica.
scatter_matrix(
    iris_features,
    figsize=(11, 11),
    c=iris_dataset.target,
    cmap="viridis",
    diagonal="hist",
    alpha=0.7
)
plt.suptitle(
    "Iris: взаємозв'язки ознак\n"
    "Фіолетовий — setosa; зелений — versicolor; жовтий — virginica"
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()
# ЗАВДАННЯ 2.3. Частина 2: порівняння моделей і прогноз

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# 1. Ознаки та мітки Iris
iris_X = iris_dataset.data
iris_y = iris_dataset.target

# Окремі назви змінних зберігають дані попередніх завдань.
iris_X_train, iris_X_test, iris_y_train, iris_y_test = train_test_split(
    iris_X,
    iris_y,
    test_size=0.20,
    random_state=1,
    stratify=iris_y
)

print("Навчальна вибірка:", iris_X_train.shape)
print("Контрольна вибірка:", iris_X_test.shape)

# 2. Шість моделей
# OneVsRestClassifier реалізує багатокласовий LR із liblinear.
iris_models = {
    "LR": OneVsRestClassifier(
        LogisticRegression(
            solver="liblinear",
            max_iter=2000,
            random_state=1
        )
    ),
    "LDA": LinearDiscriminantAnalysis(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "CART": DecisionTreeClassifier(random_state=1),
    "NB": GaussianNB(),
    "SVM": SVC(kernel="rbf", gamma="auto")
}

# 3. Однакові розбиття для всіх моделей
iris_cv = StratifiedKFold(
    n_splits=10,
    shuffle=True,
    random_state=1
)

iris_cv_results = {}
iris_comparison_rows = []

for name, model in iris_models.items():
    scores = cross_val_score(
        model,
        iris_X_train,
        iris_y_train,
        cv=iris_cv,
        scoring="accuracy"
    )

    iris_cv_results[name] = scores
    iris_comparison_rows.append({
        "Модель": name,
        "Середня Accuracy, %": scores.mean() * 100,
        "Стандартне відхилення, в.п.": scores.std() * 100
    })

iris_comparison = pd.DataFrame(iris_comparison_rows)

print("\nПОРІВНЯННЯ ЗА КРОС-ВАЛІДАЦІЄЮ:")
print(iris_comparison.round(2))

# 4. Діаграма розмаху результатів 10 прогонів
names = list(iris_cv_results)

fig, ax = plt.subplots(figsize=(9, 5))
ax.boxplot([
    iris_cv_results[name] * 100
    for name in names
])
ax.set_xticks(range(1, len(names) + 1))
ax.set_xticklabels(names)
ax.set_title("Iris: порівняння шести класифікаторів")
ax.set_xlabel("Алгоритм")
ax.set_ylabel("Accuracy крос-валідації, %")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 5. Вибір моделі лише за результатами крос-валідації
best_iris_name = max(
    iris_cv_results,
    key=lambda name: iris_cv_results[name].mean()
)

best_iris_model = clone(iris_models[best_iris_name])
best_iris_model.fit(iris_X_train, iris_y_train)

print("\nОбрана модель:", best_iris_name)

# 6. Одноразова оцінка на контрольній вибірці
iris_predictions = best_iris_model.predict(iris_X_test)

iris_test_metrics = pd.DataFrame({
    "Показник": [
        "Accuracy",
        "Precision (weighted)",
        "Recall (weighted)",
        "F1 (weighted)"
    ],
    "Значення, %": [
        accuracy_score(iris_y_test, iris_predictions) * 100,
        precision_score(
            iris_y_test, iris_predictions,
            average="weighted", zero_division=0
        ) * 100,
        recall_score(
            iris_y_test, iris_predictions,
            average="weighted", zero_division=0
        ) * 100,
        f1_score(
            iris_y_test, iris_predictions,
            average="weighted", zero_division=0
        ) * 100
    ]
})

print("\nМЕТРИКИ ОБРАНОЇ МОДЕЛІ НА КОНТРОЛЬНІЙ ВИБІРЦІ:")
print(iris_test_metrics.round(2))

print("\nМАТРИЦЯ ПОМИЛОК:")
print(confusion_matrix(
    iris_y_test, iris_predictions, labels=[0, 1, 2]
))

print("\nЗВІТ ПРО КЛАСИФІКАЦІЮ:")
print(classification_report(
    iris_y_test,
    iris_predictions,
    labels=[0, 1, 2],
    target_names=iris_dataset.target_names,
    digits=4,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    iris_y_test,
    iris_predictions,
    labels=[0, 1, 2],
    display_labels=iris_dataset.target_names,
    cmap="Blues",
    values_format="d"
)
plt.title(f"Iris: матриця помилок моделі {best_iris_name}")
plt.xlabel("Передбачений клас")
plt.ylabel("Справжній клас")
plt.tight_layout()
plt.show()

# 7. Прогноз для нової квітки з методички
iris_new = np.array([[5.0, 2.9, 1.0, 0.2]])
iris_new_prediction = best_iris_model.predict(iris_new)
iris_new_name = iris_dataset.target_names[iris_new_prediction[0]]

print("\nНОВА КВІТКА:")
print("Ознаки:", iris_new)
print("Форма масиву:", iris_new.shape)
print("Передбачена мітка:", iris_new_prediction[0])
print("Передбачений вид:", iris_new_name)
# ЗАВДАННЯ 2.4. Порівняння класифікаторів на даних про доходи

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, ConfusionMatrixDisplay
)
from time import perf_counter

# X_train, X_test, y_train, y_test — дані доходів із завдання 2.1.
income_algorithms = {
    "LR": LogisticRegression(
        solver="liblinear", max_iter=2000, random_state=5
    ),
    "LDA": LinearDiscriminantAnalysis(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "CART": DecisionTreeClassifier(random_state=5),
    "NB": GaussianNB(),
    "SVM": SVC(kernel="rbf", gamma="scale", cache_size=512)
}

income_cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=5
)

income_pipelines = {}
income_cv_scores = {}
income_cv_rows = []

# 1. Порівняння на навчальній вибірці
for name, algorithm in income_algorithms.items():
    print(f"Крос-валідація {name}...", flush=True)

    # Зберігаємо обробку даних із завдання 2.1,
    # замінюючи лише алгоритм класифікації.
    pipeline = clone(classifier)
    pipeline.set_params(svm=clone(algorithm))

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=income_cv,
        scoring={
            "accuracy": "accuracy",
            "f1": "f1_weighted"
        },
        error_score="raise"
    )

    income_pipelines[name] = pipeline
    income_cv_scores[name] = scores["test_f1"]

    income_cv_rows.append({
        "Модель": name,
        "CV Accuracy, %": scores["test_accuracy"].mean() * 100,
        "CV F1 weighted, %": scores["test_f1"].mean() * 100,
        "Відхилення F1, в.п.": scores["test_f1"].std() * 100
    })

income_cv_table = pd.DataFrame(income_cv_rows)

print("\nРЕЗУЛЬТАТИ КРОС-ВАЛІДАЦІЇ:")
print(income_cv_table.round(2))

# Вибір до перегляду тестових результатів
best_income_name = max(
    income_cv_scores,
    key=lambda name: income_cv_scores[name].mean()
)
print("\nНайкраща модель за CV F1 weighted:", best_income_name)

# 2. Графік результатів крос-валідації
names = list(income_cv_scores)

fig, ax = plt.subplots(figsize=(9, 5))
ax.boxplot([
    income_cv_scores[name] * 100
    for name in names
])
ax.set_xticks(range(1, len(names) + 1))
ax.set_xticklabels(names)
ax.set_title("Доходи: порівняння класифікаторів")
ax.set_xlabel("Алгоритм")
ax.set_ylabel("F1 weighted крос-валідації, %")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

# 3. Навчання на всій навчальній вибірці
# та тестові метрики кожної моделі
income_test_rows = []
income_test_predictions = {}

for name, pipeline in income_pipelines.items():
    print(f"Навчання і тестування {name}...", flush=True)

    start = perf_counter()
    pipeline.fit(X_train, y_train)
    fit_time = perf_counter() - start

    predictions = pipeline.predict(X_test)
    income_test_predictions[name] = predictions

    income_test_rows.append({
        "Модель": name,
        "Accuracy, %": accuracy_score(y_test, predictions) * 100,
        "Precision weighted, %": precision_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100,
        "Recall weighted, %": recall_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100,
        "F1 weighted, %": f1_score(
            y_test, predictions, average="weighted", zero_division=0
        ) * 100,
        "Recall >50K, %": recall_score(
            y_test, predictions, pos_label=1, zero_division=0
        ) * 100,
        "Час навчання, с": fit_time
    })

income_test_table = pd.DataFrame(income_test_rows)

print("\nПОКАЗНИКИ НА ТЕСТОВІЙ ВИБІРЦІ:")
print(income_test_table.round(2))

# 4. Детальна оцінка моделі, обраної за крос-валідацією
best_income_model = income_pipelines[best_income_name]
best_income_predictions = income_test_predictions[best_income_name]

print("\nОБРАНА МОДЕЛЬ:", best_income_name)
print(classification_report(
    y_test,
    best_income_predictions,
    labels=[0, 1],
    target_names=["<=50K", ">50K"],
    digits=4,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_income_predictions,
    labels=[0, 1],
    display_labels=["<=50K", ">50K"],
    cmap="Blues",
    values_format="d"
)
plt.title(f"Доходи: матриця помилок моделі {best_income_name}")
plt.xlabel("Передбачений клас")
plt.ylabel("Справжній клас")
plt.tight_layout()
plt.show()

# 5. Прогноз для людини з методички
income_new_class = int(best_income_model.predict(input_data)[0])
print(
    "\nПрогноз для людини з методички:",
    {0: "<=50K", 1: ">50K"}[income_new_class]
)
# ЗАВДАННЯ 2.5. Класифікація Iris методом Ridge

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeClassifier
from sklearn import metrics

# 1. Завантаження даних
ridge_iris = load_iris()
ridge_X = ridge_iris.data
ridge_y = ridge_iris.target

# 2. Розбиття відповідно до прикладу методички: 70/30
ridge_X_train, ridge_X_test, ridge_y_train, ridge_y_test = (
    train_test_split(
        ridge_X,
        ridge_y,
        test_size=0.30,
        random_state=0
    )
)

print("Навчальна вибірка:", ridge_X_train.shape)
print("Тестова вибірка:", ridge_X_test.shape)

# 3. Масштабування допомагає ітераційному алгоритму sag.
# Воно навчається лише на навчальній вибірці.
ridge_model = Pipeline([
    ("scaling", StandardScaler()),
    ("ridge", RidgeClassifier(
        alpha=1.0,
        tol=1e-2,
        solver="sag",
        random_state=0,
        max_iter=10000
    ))
])

ridge_model.fit(ridge_X_train, ridge_y_train)
ridge_predictions = ridge_model.predict(ridge_X_test)

# 4. Основні показники якості
ridge_metrics = pd.DataFrame({
    "Показник": [
        "Accuracy",
        "Precision (weighted)",
        "Recall (weighted)",
        "F1 (weighted)"
    ],
    "Значення, %": [
        metrics.accuracy_score(
            ridge_y_test, ridge_predictions
        ) * 100,
        metrics.precision_score(
            ridge_y_test, ridge_predictions,
            average="weighted", zero_division=0
        ) * 100,
        metrics.recall_score(
            ridge_y_test, ridge_predictions,
            average="weighted", zero_division=0
        ) * 100,
        metrics.f1_score(
            ridge_y_test, ridge_predictions,
            average="weighted", zero_division=0
        ) * 100
    ]
})

print("\nПОКАЗНИКИ ЯКОСТІ:")
print(ridge_metrics.round(2))

# Ці коефіцієнти виводимо без переведення у відсотки.
ridge_kappa = metrics.cohen_kappa_score(
    ridge_y_test, ridge_predictions
)
ridge_mcc = metrics.matthews_corrcoef(
    ridge_y_test, ridge_predictions
)

print(f"\nCohen Kappa: {ridge_kappa:.4f}")
print(f"Matthews Corrcoef (MCC): {ridge_mcc:.4f}")

# 5. Звіт: спочатку справжні мітки, потім передбачені
print("\nЗВІТ ПРО КЛАСИФІКАЦІЮ:")
print(metrics.classification_report(
    ridge_y_test,
    ridge_predictions,
    labels=[0, 1, 2],
    target_names=ridge_iris.target_names,
    digits=4,
    zero_division=0
))

# 6. Матриця помилок
ridge_matrix = metrics.confusion_matrix(
    ridge_y_test,
    ridge_predictions,
    labels=[0, 1, 2]
)

print("\nМАТРИЦЯ ПОМИЛОК:")
print(ridge_matrix)

print(
    "Кількість правильних прогнозів:",
    np.trace(ridge_matrix)
)
print(
    "Кількість помилок:",
    ridge_matrix.sum() - np.trace(ridge_matrix)
)

fig, ax = plt.subplots(figsize=(7, 5))

sns.heatmap(
    ridge_matrix,
    annot=True,
    fmt="d",
    cmap="Blues",
    cbar=False,
    square=True,
    xticklabels=ridge_iris.target_names,
    yticklabels=ridge_iris.target_names,
    ax=ax
)

ax.set_title("Iris: матриця помилок RidgeClassifier")
ax.set_xlabel("Передбачений клас")
ax.set_ylabel("Справжній клас")

plt.tight_layout()
fig.savefig("Confusion.jpg", dpi=300, bbox_inches="tight")
plt.show()

print("\nЗображення збережено у файл Confusion.jpg")
