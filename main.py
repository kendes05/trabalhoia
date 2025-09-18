import pandas as pd
import numpy as np
np.set_printoptions(suppress=True, precision=4)

def transpor_matriz(matriz):
    linhas = len(matriz)
    colunas = len(matriz[0])
    nova_matriz = [[0 for _ in range(linhas)] for _ in range(colunas)]
    for i in range(linhas):
        for j in range(colunas):
            nova_matriz[j][i] = matriz[i][j]
    return nova_matriz

def multiplicar_matrizes(A, B):
    linhas_A = len(A)
    colunas_B = len(B[0])
    comum = len(A[0])
    resultado = [[0 for _ in range(colunas_B)] for _ in range(linhas_A)]
    for i in range(linhas_A):
        for j in range(colunas_B):
            for k in range(comum):
                resultado[i][j] += A[i][k] * B[k][j]
    return resultado


# y(concentração de arsênio nas unhas) = β0x0(idade) + β1x1(uso para beber) + β2x2(uso para cozinhar) + β3x3(arsênio na agua) + β4

#β^​=((X^t * X)^−1)X^t * y

#x: matriz das variáveis independentes (com uma coluna de 1s para o intercepto).
#Y: vetor dos valores da variável dependente.
#β^=vetor dos coeficientes estimados.


df = pd.read_csv(r"C:\Users\ptimb\OneDrive\Área de Trabalho\trabalhoia\Dataset Projeto IA.csv")

idades = df["Idade"].tolist()
uso_beber = df["Uso_Beber"].tolist()
uso_cozinhar = df["Uso_Cozinhar"].tolist()
arsenio_agua = df["Arsenio_Agua"].tolist()
arsenio_unhas = df["Arsenio_Unhas"].tolist()

matriz_x = []

#Matriz X
for i in range(len(idades)):
    linha = []
    linha.append(1)
    linha.append(idades[i])
    linha.append(uso_beber[i])
    linha.append(uso_cozinhar[i])
    linha.append(arsenio_agua[i])
    matriz_x.append(linha)


#Vetor y
vetor_y = [[valor] for valor in arsenio_unhas]

x_transposta = transpor_matriz(matriz_x)

#(X^T X)
xtx = multiplicar_matrizes(x_transposta,matriz_x)

#(X^T X)^-1
xtx_inversa = np.linalg.inv(np.array(xtx))

#X^t * y
xty = np.array(multiplicar_matrizes(x_transposta,vetor_y))

#β^​=((X^t * X)^−1)X^t * y
vetor_beta = np.matmul(xtx_inversa,xty)

print(vetor_beta)

#RESPOSTA DO ITEM A
#y^​=0.487508−0.000767⋅Idade−0.022739⋅Uso_Beber−0.041504⋅Uso_Cozinhar+13.240010⋅Arsenio_Agua

def prever_arsenio(idade, uso_beber, uso_cozinhar, arsenio_agua):
    beta = [0.487508, -0.000767, -0.022739, -0.041504, 13.240010]
    return beta[0] + beta[1]*idade + beta[2]*uso_beber + beta[3]*uso_cozinhar + beta[4]*arsenio_agua

#RESPOSTA ITEM B
item_b = prever_arsenio(30,5,5,0.135)
print(item_b)


# y real
y = np.array(vetor_y).reshape(-1,1)

# y previsto
y_previsto = np.array(matriz_x) @ vetor_beta

# soma dos quadrados dos residuos
ss_res = np.sum((y - y_previsto)**2)

# soma total dos quadrados
ss_tot = np.sum((y - np.mean(y))**2)

# R^2
r2 = 1 - ss_res / ss_tot

#Resposta item D
print("R^2 =", r2)


n = len(y) 
p = len(matriz_x[0]) - 1

r2_ajustado = 1 - (1 - r2) * (n - 1) / (n - p - 1)
print("R^2 ajustado =", r2_ajustado)
#O R^2 ajustado é mais realista pois ele leva em conta também quantas variávies são desnecessárias,
#nesse exemplo o R^2 ajustado deu menor que o R^2 normal, ou seja, o ajustado penalizou algumas variáveis por isso o valor do r ajustado foi menor. O R^2 normal não penaliza a inclusão de novas variáveis no modelo

#item F


x_novo = df["Arsenio_Agua"].to_numpy()
y_novo = df["Arsenio_Unhas"].to_numpy()

# Médias
x_media_novo = np.mean(x_novo)
y_media_novo = np.mean(y_novo)

coeficienteA = np.sum((x_novo - x_media_novo)*(y_novo - y_media_novo))/np.sum((x_novo - x_media_novo)**2)
intercepto = y_media_novo - coeficienteA * x_media_novo

print("Modelo novo: y = {:.4f} + {:.4f} * x".format(intercepto, coeficienteA))

y_previsto_novo = intercepto + coeficienteA*x_novo

ss_res = np.sum((y_novo - y_previsto_novo)**2)
ss_tot = np.sum((y_novo - y_media_novo)**2)
r2_novo = 1 - ss_res / ss_tot

print("R^2 do novo modelo:",r2_novo)

#Acredito que não tenha como dizer qual modelo é melhor, pois ambos tem suas vantagens e desvantagens, o modelo original tem um R^2 maior (provavelmente por causa que ele tem mais variáveis), o novo modelo tem um R^2 menor, ou seja: a formula do novo modelo "explica menos", entretanto, deixa claro a forte relação do arsênio na agua com o arsenio nas unhas. Acredito que se seu objetivo for a predição, o modelo com a regressão múltipla é melhor porque explica mais a variação
ys_ajustados = matriz_x @ vetor_beta

print(ys_ajustados)

residuos = y - ys_ajustados

print(residuos)

tabela = pd.DataFrame({
    "Observação": np.arange(1, len(y)+1),  # i = 1,2,3,...
    "Valor Observado (Y real)": y.flatten(),
    "Valor Ajustado (Y predito)": ys_ajustados.flatten(),
    "Resíduo (e)": residuos.flatten()
})

tabela.to_excel("tabela_residuos.xlsx", index=False)

print(tabela.to_string(index=False))



#MODELO COM INTERCEPTO ZERADO






