import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Carregar o dataset Iris
iris = load_iris()
X = iris.data
y = iris.target

# Dividir dados em treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

print("\n--- Classificação de Flores Iris (k-NN) ---")

# Criar e treinar o modelo k-NN
knn = KNeighborsClassifier(n_neighbors=5)  # k = 5
knn.fit(X_train, y_train)

# Fazer previsões
y_pred = knn.predict(X_test)

# Avaliar o modelo
print("\nRelatório de Classificação:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

print("\nMatriz de Confusão:")
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel('Previsto')
plt.ylabel('Real')
plt.title('Matriz de Confusão para Classificação Iris')
plt.show()

# Validação Cruzada
# Avalia o modelo dividindo os dados em k-folds
# e treinando/testando k vezes
scores = cross_val_score(knn, X, y, cv=5)

print(
    f"\nAcurácia da Validação Cruzada (5-fold): "
    f"{scores.mean():.2f} (+/- {scores.std() * 2:.2f})"
)