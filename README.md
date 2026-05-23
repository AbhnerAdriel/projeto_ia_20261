# Projeto IA - Detecção de SPAM em Mensagens

**Etapa do projeto:** Treinamento do modelo  
**Tema:** Classificação automática de mensagens SMS como `spam` ou `ham`  
**Dataset Inicial:** SMS Spam Collection - UCI Machine Learning Repository  
**Aluno:** Abhner Adriel Cristóvão Silva - Ciência da Computação

Este projeto implementa a etapa de **Treinamento do modelo** do Projeto Prático da disciplina de Inteligência Artificial. A proposta é treinar modelos de aprendizado de máquina capazes de classificar mensagens SMS como mensagens legítimas (`ham`) ou mensagens indesejadas/suspeitas (`spam`).

O foco desta versão é manter um fluxo completo, rastreável e fácil de analisar:

```text
Treinou um novo modelo
        ↓
Salva o melhor modelo em models/sms_spam_classifier.joblib
        ↓
Salva métricas e registros em CSV para estudo e análise
        ↓
Permite comparar os modelos treinados
        ↓
Gera reports/treinamento_modelo.pdf com análises e registros
```

---

## 1. O que este projeto faz

O projeto executa uma tarefa de **Processamento de Linguagem Natural (PLN)** com **aprendizado supervisionado**.

Na prática, ele realiza as seguintes atividades:

1. carrega o dataset `SMSSpamCollection`;
2. remove duplicatas exatas, quando configurado;
3. separa os dados em treino e teste de forma estratificada;
4. limpa e padroniza as mensagens SMS;
5. transforma os textos em vetores numéricos usando **TF-IDF**;
6. treina diferentes modelos de classificação;
7. compara os modelos por métricas como acurácia, precisão, recall e F1-score;
8. escolhe o melhor modelo priorizando o desempenho na classe `spam`;
9. salva o modelo final em `.joblib`;
10. atualiza arquivos `.csv` para análise e comparação histórica;
11. gera automaticamente o PDF `reports/treinamento_modelo.pdf` com os resultados do treinamento.

A etapa atual é executada por linha de comando. Ela ainda não é um site, endpoint ou frontend. Essas partes podem aparecer em etapas futuras do projeto.

---

## 2. Estrutura do projeto

```text
Projeto IA - Detecção de SPAM em Mensagens/
├── data/
│   └── raw/
│       ├── SMSSpamCollection
│       └── readme
├── models/
│   └── sms_spam_classifier.joblib
├── reports/
│   ├── treinamento_modelo.pdf
│   ├── metrics_summary.csv
│   ├── model_experiments_registry.csv
│   ├── model_runs_registry.csv
│   ├── confusion_matrix_best_model.csv
│   ├── classification_report_best_model.csv
│   ├── classification_report_best_model.json
│   ├── training_metadata.json
│   └── figures/
│       ├── metrics_comparison.png
│       └── confusion_matrix_best_model.png
├── src/
│   └── sms_spam_ai/
│       ├── __init__.py
│       ├── preprocessing.py
│       ├── train.py
│       ├── predict.py
│       └── compare.py
├── train_model.py
├── predict_message.py
├── compare_models.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 3. Função de cada parte do projeto

| Arquivo ou pasta | Função |
|---|---|
| `data/raw/SMSSpamCollection` | Dataset usado no treinamento. Cada linha contém o rótulo (`ham` ou `spam`) e a mensagem SMS. |
| `data/raw/readme` | Arquivo informativo original do dataset. |
| `models/sms_spam_classifier.joblib` | Arquivo do melhor modelo treinado. É o artefato usado para classificar novas mensagens. |
| `reports/treinamento_modelo.pdf` | Relatório gerado automaticamente após cada treinamento, contendo análises, métricas e registros da execução. |
| `reports/metrics_summary.csv` | Métricas dos modelos treinados na execução atual. É substituído a cada novo treinamento. |
| `reports/model_experiments_registry.csv` | Histórico acumulado de todos os modelos avaliados em todas as execuções. Permite comparar experimentos ao longo do tempo. |
| `reports/model_runs_registry.csv` | Histórico acumulado do melhor modelo de cada execução. Serve para comparar o desempenho geral entre treinamentos. |
| `reports/confusion_matrix_best_model.csv` | Matriz de confusão do melhor modelo da execução atual. |
| `reports/classification_report_best_model.csv` | Precisão, recall e F1-score por classe do melhor modelo em formato CSV. |
| `reports/classification_report_best_model.json` | Versão estruturada em JSON do relatório de classificação. |
| `reports/training_metadata.json` | Metadados técnicos da execução, incluindo configuração, dataset, melhor modelo e caminhos dos artefatos. |
| `reports/figures/metrics_comparison.png` | Gráfico comparando as métricas dos modelos da execução atual. |
| `reports/figures/confusion_matrix_best_model.png` | Imagem da matriz de confusão do melhor modelo. |
| `src/sms_spam_ai/preprocessing.py` | Código de limpeza e padronização das mensagens. |
| `src/sms_spam_ai/train.py` | Código principal de treinamento, avaliação, salvamento de artefatos, atualização dos CSVs e geração do PDF. |
| `src/sms_spam_ai/predict.py` | Código de predição de novas mensagens usando o modelo salvo. |
| `src/sms_spam_ai/compare.py` | Código que lê os CSVs históricos e permite comparar modelos já treinados. |
| `train_model.py` | Arquivo de entrada para iniciar o treinamento a partir da raiz do projeto. |
| `predict_message.py` | Arquivo de entrada para classificar uma mensagem pelo terminal. |
| `compare_models.py` | Arquivo de entrada para comparar modelos treinados usando os registros CSV. |
| `requirements.txt` | Bibliotecas necessárias para executar o projeto. |
| `pyproject.toml` | Configuração do pacote Python local. |
| `README.md` | Guia explicativo do projeto. |

---

## 4. Ambiente virtual obrigatório

Todos os comandos do projeto devem ser executados com o **ambiente virtual ativado**.

Quando o ambiente virtual está ativo, normalmente aparece `(.venv)` no início da linha do terminal, por exemplo:

```text
(.venv) PS C:\Users\abhne\OneDrive\Desktop\Projeto IA - Detecção de SPAM em Mensagens>
```

Isso é importante porque as bibliotecas do projeto ficam instaladas dentro desse ambiente, evitando conflitos com outras instalações do Python.

### Criar o ambiente virtual no Windows PowerShell

```powershell
python -m venv .venv
```

### Ativar o ambiente virtual no Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
```

Se o PowerShell bloquear a ativação, use na sessão atual:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Criar e ativar no Prompt de Comando do Windows

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### Criar e ativar no Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Instalar as dependências

Com o ambiente virtual ativado, rode:

```bash
python -m pip install -r requirements.txt
```

Opcionalmente, instale o projeto em modo editável:

```bash
python -m pip install -e .
```

---

## 5. Como treinar novamente

Com o ambiente virtual ativado, execute:

```bash
python train_model.py --data-path data/raw/SMSSpamCollection --output-dir .
```

Esse comando realiza o treinamento completo e atualiza os principais artefatos do projeto.

Ao final, o terminal deve mostrar uma mensagem parecida com:

```text
Treinamento concluído com sucesso.
ID da execução: 20260522_183000
Melhor modelo: LinearSVC_balanced

Resumo das métricas da execução atual:
...

Modelo salvo em: models/sms_spam_classifier.joblib
Relatório PDF gerado em: reports/treinamento_modelo.pdf
Registros CSV atualizados em: reports/model_experiments_registry.csv e reports/model_runs_registry.csv
```

---

## 6. O que é atualizado a cada treinamento

Ao executar o treinamento, o projeto atualiza ou gera os seguintes arquivos:

| Arquivo | Tipo | Atualização |
|---|---|---|
| `models/sms_spam_classifier.joblib` | Modelo executável | Substituído pelo melhor modelo da nova execução. |
| `reports/metrics_summary.csv` | CSV | Substituído com as métricas da execução atual. |
| `reports/model_experiments_registry.csv` | CSV | Recebe novas linhas com todos os modelos testados na execução. |
| `reports/model_runs_registry.csv` | CSV | Recebe uma nova linha com o melhor modelo da execução. |
| `reports/confusion_matrix_best_model.csv` | CSV | Substituído com a matriz de confusão do melhor modelo atual. |
| `reports/classification_report_best_model.csv` | CSV | Substituído com o relatório por classe do melhor modelo atual. |
| `reports/classification_report_best_model.json` | JSON | Substituído com os detalhes do relatório por classe. |
| `reports/training_metadata.json` | JSON | Substituído com os metadados da execução atual. |
| `reports/figures/metrics_comparison.png` | Imagem | Substituído com o gráfico da execução atual. |
| `reports/figures/confusion_matrix_best_model.png` | Imagem | Substituído com a matriz de confusão visual. |
| `reports/treinamento_modelo.pdf` | PDF | Substituído com o relatório analítico da execução atual. |

---

## 7. Diferença entre o modelo `.joblib` e os arquivos `.csv`

O arquivo `.joblib` salva o modelo treinado de verdade. Ele contém o pipeline usado para classificar mensagens novas:

```text
TextCleaner -> TfidfVectorizer -> Melhor classificador treinado
```

Os arquivos `.csv` não substituem o modelo. Eles servem para **registro, medição, análise e comparação**.

Em outras palavras:

```text
.joblib = modelo pronto para uso
.csv    = histórico, métricas e evidências para análise
.pdf    = relatório interpretativo da execução
```

---

## 8. Como comparar modelos treinados

Existem três níveis principais de comparação.

### Comparar modelos da execução atual

Abra:

```text
reports/metrics_summary.csv
```

Esse arquivo mostra o desempenho dos modelos treinados na execução mais recente, como:

```text
MultinomialNB
ComplementNB
LogisticRegression
LinearSVC_balanced
```

As principais colunas são:

| Coluna | Significado |
|---|---|
| `accuracy` | Percentual geral de acertos. |
| `precision_spam` | Entre as mensagens previstas como spam, quantas eram realmente spam. |
| `recall_spam` | Entre os spams reais, quantos o modelo encontrou. |
| `f1_spam` | Equilíbrio entre precisão e recall da classe spam. |
| `roc_auc` | Capacidade geral de separação entre ham e spam. |
| `average_precision` | Métrica útil para avaliar desempenho em classe positiva desbalanceada. |

### Comparar todos os modelos de todas as execuções

Abra:

```text
reports/model_experiments_registry.csv
```

Esse é o arquivo mais completo para análise histórica. Ele acumula uma linha para cada modelo treinado em cada execução.

Exemplo de uso:

- verificar se o `LinearSVC_balanced` continua sendo o melhor;
- comparar a evolução do `f1_spam` ao longo dos treinamentos;
- identificar se alguma alteração de configuração melhorou ou piorou o desempenho.

### Comparar o melhor modelo de cada execução

Abra:

```text
reports/model_runs_registry.csv
```

Esse arquivo é mais resumido. Ele guarda uma linha por execução, registrando apenas o melhor modelo daquela rodada.

### Comparar pelo terminal

Também é possível gerar uma comparação diretamente no terminal. Com o ambiente virtual ativado, rode:

```bash
python compare_models.py
```

Para mostrar menos ou mais registros, use:

```bash
python compare_models.py --top-n 5
```

Esse comando não treina novamente. Ele apenas lê os CSVs já salvos em `reports/` e mostra um resumo dos melhores resultados registrados.

---

## 9. Como testar uma mensagem com o modelo treinado

Com o ambiente virtual ativado, rode:

```bash
python predict_message.py --text "How can I help you?"
```

Exemplo com possível spam:

```bash
python predict_message.py --text "Congratulations! You won a free prize. Call now!"
```

Exemplo com mensagem comum:

```bash
python predict_message.py --text "Hey, man! Whats up!?"
```

A saída aparece em formato amigável, por exemplo:

```text
====================================================================
RESULTADO DA CLASSIFICAÇÃO
====================================================================
Mensagem analisada:
  "Hey, man! Whats up!?"

Classificação final: HAM (mensagem legítima)
Pontuação aproximada de spam: 21.81%
Margem interna do modelo: -1.2769

Como interpretar:
Margem negativa tende para HAM. Margem positiva tende para SPAM. Quanto
mais distante de zero, mais firme tende a ser a decisão do modelo.

Conclusão:
O modelo entendeu que a mensagem parece normal, sem fortes sinais de spam.
====================================================================
```

Para obter a saída técnica em formato de dicionário, use:

```bash
python predict_message.py --text "Congratulations! You won a free prize. Call now!" --json
```

---

## 10. Modelos avaliados

O projeto compara os seguintes modelos:

| Modelo | Propósito |
|---|---|
| `MultinomialNB` | Baseline probabilístico muito usado em classificação de texto. |
| `ComplementNB` | Variante do Naive Bayes útil em bases desbalanceadas. |
| `LogisticRegression` | Modelo linear interpretável e forte para dados vetorizados por TF-IDF. |
| `LinearSVC_balanced` | SVM linear com pesos balanceados para lidar melhor com a classe spam. |

O melhor modelo é escolhido priorizando o `f1_spam`, pois o dataset é desbalanceado e a classe `spam` é a mais importante para a aplicação.

---

## 11. Observação sobre idioma

O dataset SMS Spam Collection é composto por mensagens em inglês. Por isso, o modelo tende a funcionar melhor com mensagens nesse idioma.

Ele aceita mensagens em português, mas a classificação pode ser menos confiável, pois o vocabulário e os padrões aprendidos pelo modelo vêm majoritariamente de textos em inglês.

---

## 12. Comando para sair do ambiente virtual

Quando terminar de usar o projeto, você pode sair do ambiente virtual com:

```bash
deactivate
```
