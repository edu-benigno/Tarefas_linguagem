import pandas as pd
from scipy.stats import chi2_contingency

# Gerar dados de exemplo (simulados)
dados_preferencia = pd.DataFrame({
    'Genero': [
        'Masculino', 'Feminino', 'Masculino', 'Feminino',
        'Masculino', 'Feminino', 'Masculino', 'Feminino',
        'Masculino', 'Feminino', 'Masculino', 'Feminino',
        'Masculino', 'Feminino', 'Masculino', 'Feminino',
        'Masculino', 'Feminino', 'Masculino', 'Feminino'
    ],
    'Produto_Preferido': [
        'A', 'B', 'A', 'A',
        'B', 'B', 'A', 'B',
        'A', 'A', 'B', 'A',
        'B', 'B', 'A', 'A',
        'B', 'A', 'B', 'B'
    ]
})

print("\n--- Teste Qui-Quadrado (Associação entre Variáveis Categóricas) ---")
print("Primeiras 5 linhas dos dados de preferência:")
print(dados_preferencia.head())

# Criar uma tabela de contingência
tabela_contingencia = pd.crosstab(
    dados_preferencia['Genero'],
    dados_preferencia['Produto_Preferido']
)

print("\nTabela de Contingência:")
print(tabela_contingencia)

# Realizar o teste Qui-Quadrado
chi2, p_value, dof, expected = chi2_contingency(
    tabela_contingencia
)

print("\nResultados do Teste Qui-Quadrado:")
print(f"Qui-Quadrado: {chi2:.4f}")
print(f"Valor-p: {p_value:.4f}")
print(f"Graus de liberdade: {dof}")

print("\nFrequências Esperadas:")
print(expected)

# Interpretação
alpha = 0.05

if p_value < alpha:
    print("\nConclusão:")
    print("Existe associação significativa entre Género e Produto Preferido.")
else:
    print("\nConclusão:")
    print("Não existe associação significativa entre Género e Produto Preferido.")