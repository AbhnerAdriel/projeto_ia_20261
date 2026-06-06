# Projeto IA - Detecção de SPAM em Mensagens

**Tema:** classificação automática de mensagens SMS como `spam` ou `ham`  
**Área:** Processamento de Linguagem Natural (PLN)  
**Dataset:** SMS Spam Collection - UCI Machine Learning Repository  
**Aluno:** Abhner Adriel Cristóvão Silva - aacs2@cin.ufpe.br

Este projeto implementa uma solução prática de Inteligência Artificial para identificar mensagens SMS suspeitas. O modelo recebe uma mensagem de texto e retorna se ela parece ser uma mensagem comum (`ham`) ou uma mensagem indesejada/suspeita (`spam`).

A versão atual já contempla as etapas principais do projeto:

```text
Etapa 1 - Definição do problema e coleta de dados
Etapa 2 - Treinamento, avaliação, comparação e salvamento do modelo
Etapa 3 - Endpoint FastAPI para consumir o modelo treinado
Etapa 4 - Frontend Streamlit para interagir com o modelo
```

---

## 1. O que este projeto faz

O projeto executa uma tarefa de classificação de texto usando aprendizado supervisionado. Na prática, ele:

1. carrega o dataset `SMSSpamCollection`;
2. limpa e padroniza as mensagens SMS;
3. transforma os textos em vetores numéricos usando **TF-IDF**;
4. treina e compara modelos de classificação;
5. salva o melhor modelo em `models/sms_spam_classifier.joblib`;
6. salva métricas e registros em arquivos `.csv`, `.json` e `.pdf`;
7. disponibiliza um endpoint com **FastAPI** para classificar novas mensagens;
8. disponibiliza uma interface web simples com **Streamlit** para o usuário digitar uma mensagem e ver a previsão.

---

## 2. Fluxo geral da solução

```text
Usuário digita uma mensagem
        ↓
Frontend Streamlit envia a mensagem para o endpoint
        ↓
Endpoint FastAPI recebe a entrada em JSON
        ↓
Modelo treinado em .joblib processa a mensagem
        ↓
API retorna a previsão: ham ou spam
        ↓
Frontend mostra o resultado de forma simples
```

---

## 3. Estrutura do projeto

```text
projeto_ia_20261-main/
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
│       ├── api.py
│       ├── frontend.py
│       ├── preprocessing.py
│       ├── train.py
│       ├── predict.py
│       └── compare.py
├── train_model.py
├── predict_message.py
├── compare_models.py
├── run_api.py
├── run_frontend.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 4. Função de cada parte importante

| Arquivo ou pasta | Função |
|---|---|
| `data/raw/SMSSpamCollection` | Dataset usado no treinamento. Cada linha contém o rótulo e a mensagem SMS. |
| `models/sms_spam_classifier.joblib` | Modelo treinado usado para classificar novas mensagens. |
| `reports/treinamento_modelo.pdf` | Relatório gerado com análises e registros do treinamento. |
| `reports/metrics_summary.csv` | Métricas dos modelos treinados na execução atual. |
| `reports/model_experiments_registry.csv` | Histórico acumulado dos modelos avaliados. |
| `reports/model_runs_registry.csv` | Histórico do melhor modelo de cada execução. |
| `src/sms_spam_ai/preprocessing.py` | Limpeza e padronização das mensagens. |
| `src/sms_spam_ai/train.py` | Treinamento, avaliação e salvamento dos artefatos. |
| `src/sms_spam_ai/predict.py` | Funções de predição usando o modelo salvo. |
| `src/sms_spam_ai/api.py` | API FastAPI com os endpoints `/`, `/health` e `/predict`. |
| `src/sms_spam_ai/frontend.py` | Interface Streamlit para interagir com o modelo. |
| `run_api.py` | Atalho para iniciar a API. |
| `run_frontend.py` | Atalho para iniciar o frontend Streamlit. |

---

## 5. Preparar o ambiente

Crie um ambiente virtual na raiz do projeto.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Se o PowerShell bloquear a ativação, execute:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Prompt de Comando do Windows

```bat
python -m venv .venv
.venv\Scripts\activate.bat
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Depois, instale as dependências:

```bash
python -m pip install -r requirements.txt
```

Opcionalmente, instale o pacote local em modo editável:

```bash
python -m pip install -e .
```

---

## 6. Como treinar novamente o modelo

Com o ambiente virtual ativado, execute:

```bash
python train_model.py --data-path data/raw/SMSSpamCollection --output-dir .
```

Ao final do treinamento, o projeto atualiza o modelo e os relatórios:

```text
models/sms_spam_classifier.joblib
reports/treinamento_modelo.pdf
reports/metrics_summary.csv
reports/model_experiments_registry.csv
reports/model_runs_registry.csv
reports/training_metadata.json
```

---

## 7. Como testar uma mensagem pelo terminal

Também é possível testar o modelo sem abrir API ou frontend:

```bash
python predict_message.py --text "Congratulations! You won a free prize. Click here now."
```

Para saída mais técnica:

```bash
python predict_message.py --text "Congratulations! You won a free prize. Click here now." --json
```

---

# Etapa 3 - Endpoint FastAPI

A etapa 3 foi implementada com **FastAPI**. A API recebe uma mensagem em JSON, usa o modelo treinado e retorna a previsão.

## 8. Como iniciar a API

Na raiz do projeto, com o ambiente virtual ativado, rode:

```bash
python run_api.py
```

A API ficará disponível em:

```text
http://127.0.0.1:8000
```

A documentação automática do FastAPI fica em:

```text
http://127.0.0.1:8000/docs
```

## 9. Endpoints disponíveis

| Método | Rota | Função |
|---|---|---|
| `GET` | `/` | Mostra informações básicas da API. |
| `GET` | `/health` | Verifica se a API está ativa e se o modelo foi encontrado. |
| `POST` | `/predict` | Recebe uma mensagem e retorna a previsão do modelo. |

## 10. Exemplo de requisição para `/predict`

### JSON de entrada

```json
{
  "message": "Congratulations! You won a free prize. Click here now."
}
```

### JSON de saída esperado

```json
{
  "message": "Congratulations! You won a free prize. Click here now.",
  "prediction": "spam",
  "is_spam": true,
  "label_description": "Mensagem suspeita/indesejada",
  "spam_probability": null,
  "spam_score_margin": 0.23,
  "spam_score_sigmoid_approx": 0.55,
  "model_path": "models/sms_spam_classifier.joblib"
}
```

Observação: quando o melhor modelo usa `LinearSVC`, o valor `spam_score_sigmoid_approx` é uma pontuação aproximada gerada a partir da margem interna do modelo. Ele ajuda na interpretação, mas não deve ser tratado como uma probabilidade perfeita.

## 11. Testando a API pelo PowerShell

Com a API aberta em outro terminal, execute:

```powershell
Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"message":"Congratulations! You won a free prize. Click here now."}'
```

## 12. Testando a API com curl

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"message":"Congratulations! You won a free prize. Click here now."}'
```

---

# Etapa 4 - Frontend Streamlit

A etapa 4 foi implementada com **Streamlit**. A interface permite que o usuário digite uma mensagem SMS e visualize se o modelo classificou como `ham` ou `spam`.

## 13. Como iniciar o frontend

Em um terminal, inicie primeiro a API:

```bash
python run_api.py
```

Em outro terminal, com o ambiente virtual ativado, inicie o frontend:

```bash
streamlit run run_frontend.py
```

O Streamlit abrirá uma página no navegador. Normalmente, ela fica em:

```text
http://localhost:8501
```

## 14. Como usar a interface

1. Abra o frontend no navegador.
2. Digite uma mensagem SMS no campo de texto.
3. Clique em **Classificar mensagem**.
4. Veja o resultado exibido na tela.

A interface tenta consumir o endpoint FastAPI em:

```text
http://127.0.0.1:8000/predict
```

Caso a API não esteja aberta, o frontend possui uma opção de fallback para usar diretamente o modelo local salvo em `models/sms_spam_classifier.joblib`. Para a apresentação da etapa 4, o ideal é manter a API aberta e deixar o frontend consumindo o endpoint.

---

## 15. Dependências principais

As bibliotecas usadas no projeto estão em `requirements.txt`. As principais são:

| Biblioteca | Uso |
|---|---|
| `pandas` | Leitura e manipulação dos dados. |
| `scikit-learn` | Treinamento, vetorização TF-IDF e classificação. |
| `joblib` | Salvamento e carregamento do modelo. |
| `matplotlib` | Geração dos gráficos do relatório. |
| `reportlab` | Geração do PDF de treinamento. |
| `fastapi` | Criação do endpoint da etapa 3. |
| `uvicorn` | Servidor usado para rodar a API FastAPI. |
| `streamlit` | Interface web simples da etapa 4. |
| `requests` | Comunicação do frontend com o endpoint. |

---

## 16. Ordem recomendada para apresentar o projeto

Para demonstrar as etapas 3 e 4, siga esta ordem:

1. Explique rapidamente que o modelo já foi treinado e salvo em `models/sms_spam_classifier.joblib`.
2. Abra a API com `python run_api.py`.
3. Mostre a documentação em `http://127.0.0.1:8000/docs`.
4. Faça uma requisição de teste no endpoint `/predict`.
5. Abra o frontend com `streamlit run run_frontend.py`.
6. Digite uma mensagem normal e uma mensagem suspeita.
7. Mostre que o frontend recebe e exibe a previsão do modelo.

---

## 17. Observação importante

A API criada é propositalmente simples, como solicitado para a etapa do projeto. Ela não possui autenticação, banco de dados, painel administrativo ou cadastro de usuários. O foco é apenas disponibilizar um endpoint funcional para consumir o modelo treinado e uma interface simples para o usuário testar previsões.
